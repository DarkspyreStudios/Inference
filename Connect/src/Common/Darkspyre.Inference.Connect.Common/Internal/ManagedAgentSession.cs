using Darkspyre.Inference.Common;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Text.Json;
using System.Threading.Channels;
using Darkspyre.Inference.Common.LLM;
using Darkspyre.Inference.Common.Resources;
using Darkspyre.Inference.Connect.LLM.Providers;

namespace Darkspyre.Inference.Connect.LLM.Internal;

/// <summary>One live context owner. No database, host filesystem tools, or durable run recovery.</summary>
internal sealed class ManagedAgentSession : ILlmAgentSession
{
    private readonly object _sync = new();
    private readonly LlmOperationLifetime _resourceCallbacks = new();
    private readonly bool _supportsResources;
    private InferenceResourceSelectionVersion? _resourceScope;
    // The connection the last request boundary read from _live; redaction and tool-failure text use it outside a request.
    private LlmConnection _connection;
    // Resolves the connection as it now is. Each request boundary reads it once and passes that value to everything the request does.
    private readonly LiveConnection _live;
    private readonly LlmAgentSessionOptions _options;
    private readonly LlmAgentExecutionOptions _execution;
    private readonly ILlmContextEstimator _estimator;
    // The client's continuation codec, read from the estimator, which is the client; null keeps the shared rules.
    private readonly ILlmContinuationCodec? _codec;
    private readonly Func<LlmConnection, string, LlmProviderCapabilities> _capabilities;
    private readonly Func<LlmChatRequest, CancellationToken, IAsyncEnumerable<LlmStreamEvent>> _stream;
    private readonly Dictionary<string, LlmAgentToolDefinition> _tools;
    private LlmAgentToolHandler? _toolHandler;
    private LlmAgentCallerServices? _callerServices;
    private readonly LearnedModelContext _learned;
    // What the session learns is kept under this connection id (DSA-942 B6).
    private readonly string _connectionId;
    private readonly ConversationCompactor _compactor;
    // The model service's own compaction, used for the models it reports; null when the client has none.
    private readonly ILlmProviderCompaction? _providerCompaction;
    private readonly ILlmStepRetryPolicy _retryPolicy;
    private readonly IReadOnlyList<LlmHostedTool> _sessionHostedTools;
    // Entries an opening left empty by omitting their native compaction state; summarized at the first decision point.
    private HashSet<string> _emptiedByOmission;
    private IReadOnlyList<LlmHostedTool> _hostedTools;
    // The one completion every DisposeAsync and TerminateAsync caller shares. A termination completes it; otherwise the
    // retirement does.
    private TaskCompletionSource? _completion;
    private Task? _termination;
    // The retirement completed _completion on its own; a later termination returns it and runs nothing.
    private bool _retirementSettled;
    private LlmAgentContext _context;
    // Messages whose continuation state was left out at start; reported once, on the first turn.
    private int _startOmittedContinuationStates;
    private LiveRun? _run;
    private bool _segmentActive;
    // The turn context last attached to history and the entry that carries it; a block attaches only when it
    // differs or that entry is no longer in history. Guarded by _sync.
    private string? _lastAttachedContext;
    private string? _lastAttachedEntryId;
    private bool _disposed;
    private Task _producer = Task.CompletedTask;
    private LlmAgentContextStatus? _latestStatus;

    // Managed runs host-executed tools; their processes belong to the host, not this runtime.
    private readonly NoAgentResources _resources = new(LlmAgentResourceStopStatus.Unsupported);

    internal static async Task<ManagedAgentSession> CreateAsync(string connectionId, LlmConnection connection,
        LlmAgentSessionOptions options,
        ILlmContextEstimator estimator,
        Func<LlmChatRequest, CancellationToken, IAsyncEnumerable<LlmStreamEvent>> stream,
        Func<LlmConnection, string, LlmProviderCapabilities> capabilities, LiveConnection live, LearnedModelContext learned, Action? openingFence = null,
        ILlmProviderCompaction? providerCompaction = null, ILlmStepRetryPolicy? retryPolicy = null,
        ILlmSessionHostedTools? sessionHostedTools = null, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        openingFence?.Invoke();
        options = ClientTools.Snapshot(options);
        bool supportsResources = estimator is ILlmResourcePreparationClient { CanPrepareResources: true }
            && (capabilities(connection, options.ModelId).SupportsPromptDocuments != InferenceSupport.Unsupported);
        cancellationToken.ThrowIfCancellationRequested();
        openingFence?.Invoke();
        var session = new ManagedAgentSession(connectionId, connection, options, estimator, stream, capabilities, live,
            supportsResources, learned, providerCompaction, retryPolicy, sessionHostedTools);
        try
        {
            using var operation = session._resourceCallbacks.Enter(cancellationToken);
            // Validates the opening's projected request.
            _ = await session.EstimateAsync(connection, session.Request(connection, session._context, session.BaseTurn()),
                ResourceSizes.None, operation.Token).ConfigureAwait(false);
            void Fence() { session.FenceResourceCallback(operation.Token); openingFence?.Invoke(); }
            if (options.CallerServices?.Resources is { } access)
            {
                InferenceResourceSelection selection = await LlmResourcePreparation.ReadSelectionAsync(access, Fence, operation.Token).ConfigureAwait(false);
                LlmAgentContext context = LlmResourcePreparation.Adopt(session._context, selection);
                await LlmResourcePreparation.ValidateContextAsync(context, selection, access, Fence, operation.Token).ConfigureAwait(false);
                Fence();
                session._resourceScope = new(selection.WorkspaceId, selection.SessionId, selection.Revision);
                session._context = context;
            }
            Fence();
            return session;
        }
        catch (Exception original)
        {
            try { await session.DisposeAsync().ConfigureAwait(false); }
            catch (Exception cleanup) { throw new AggregateException(original, cleanup); }
            ExceptionDispatchInfo.Capture(original).Throw();
            throw;
        }
    }

    private ManagedAgentSession(string connectionId, LlmConnection connection, LlmAgentSessionOptions options,
        ILlmContextEstimator estimator,
        Func<LlmChatRequest, CancellationToken, IAsyncEnumerable<LlmStreamEvent>> stream,
        Func<LlmConnection, string, LlmProviderCapabilities> capabilities, LiveConnection live, bool supportsResources,
        LearnedModelContext learned,
        ILlmProviderCompaction? providerCompaction, ILlmStepRetryPolicy? retryPolicy, ILlmSessionHostedTools? sessionHostedTools)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(options.ModelId);
        _supportsResources = supportsResources;
        _connectionId = connectionId;
        _learned = learned;
        _compactor = new(MeasureForCompactionAsync, SideRequestAsync, EstimateTextAsync, options.CallerServices?.Transcript);
        _providerCompaction = providerCompaction;
        _retryPolicy = retryPolicy ?? DefaultStepRetryPolicy.Instance;
        _sessionHostedTools = sessionHostedTools?.SessionHostedTools ?? [];
        _connection = connection;
        _estimator = estimator;
        _codec = (estimator as ILlmContinuationCodecSource)?.ContinuationCodec;
        _stream = stream;
        _capabilities = capabilities;
        _live = live;
        IReadOnlyList<LlmHostedTool> offered = HostedTools.WithoutUnoffered(options.HostedTools,
            capabilities(connection, options.ModelId).HostedTools);
        HostedTools.Validate(offered, options.MaxHostedTurns, capabilities(connection, options.ModelId).HostedTools);
        ClientTools.ValidateManagedOpening(options, capabilities(connection, options.ModelId), supportsResources);
        // A generated image is saved as a session resource, so without resource access the image tool is dropped (B4).
        _hostedTools = options.CallerServices?.Resources is null
            ? [.. options.HostedTools.Where(tool => tool is not LlmImageGenerationTool)] : options.HostedTools;
        _execution = ManagedAgentPolicy.Normalize(options.ExecutionOptions ?? new(), null);
        _toolHandler = options.ToolHandler;
        _callerServices = options.CallerServices;
        _options = options with
        {
            ToolHandler = null,
            CallerServices = null,
            HostedTools = [],
            Context = null
        };
        // The first definition of a duplicated name is the one used.
        _tools = _options.Tools.OfType<LlmAgentToolDefinition>().DistinctBy(tool => tool.Name, StringComparer.Ordinal)
            .ToDictionary(tool => tool.Name, StringComparer.Ordinal);
        (_context, _startOmittedContinuationStates) = ManagedAgentContext.Import(
            options.Context ?? new(), connection, options.ModelId, _codec, supportsResources);
        if (_callerServices?.Resources is null) { _context = LlmResourcePreparation.Adopt(_context, null); }
        _emptiedByOmission = EmptiedByOmission(options.Context, _context);
        ThreadId = options.ThreadId ?? Guid.NewGuid().ToString();
        SessionId = options.SessionId ?? ThreadId;
        ArgumentException.ThrowIfNullOrWhiteSpace(ThreadId);
        ArgumentException.ThrowIfNullOrWhiteSpace(SessionId);
    }

    public string ThreadId { get; }
    public string SessionId { get; }

    public LlmCompactionResponsibility CompactionResponsibility => LlmCompactionResponsibility.Provider;

    public async Task<LlmAgentCompactedEvent?> CompactNowAsync(CancellationToken cancellationToken = default)
    {
        using var operation = _resourceCallbacks.Enter(cancellationToken);
        cancellationToken = operation.Token;
        LlmConnection current = await RefreshAsync(cancellationToken).ConfigureAwait(false);
        LlmAgentContext source;
        CompactionLimits? limits;
        LlmAgentTurnRequest turn;
        lock (_sync)
        {
            ThrowIfDisposed();
            RequireCapability(CapabilitiesFor(current).SupportsCompactNow);
            RequireIdle();
            source = _context;
            limits = Limits(current, _options.ModelId);
            if (source.Entries.Count == 0 || limits is null) return null;
            turn = BaseTurn();
            _segmentActive = true;
        }
        try
        {
            string lastTurnId = source.Entries[^1].TurnId;
            CompactionResult result = await CompactAsync(current, source, turn, lastTurnId,
                new HashSet<string>(StringComparer.Ordinal), limits, static (_, _) => ValueTask.CompletedTask,
                cancellationToken).ConfigureAwait(false);
            if (!result.Changed) return null;
            long revision;
            lock (_sync)
            {
                FenceResourceCallback(cancellationToken);
                _context = result.Context with { Revision = revision = checked(_context.Revision + 1) };
                _latestStatus = null;
            }
            return Compacted(lastTurnId, NewId(), revision, result);
        }
        finally
        {
            lock (_sync) { _segmentActive = false; }
        }
    }

    public Task<LlmAgentCapabilities> GetCapabilitiesAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        lock (_sync)
        {
            ThrowIfDisposed();
            return Task.FromResult(CapabilitiesFor(_connection));
        }
    }

    public async Task<LlmAgentContextStatus> GetContextStatusAsync(LlmAgentTurnRequest? prospectiveTurn = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        LlmConnection current = await RefreshAsync(cancellationToken).ConfigureAwait(false);
        IInferenceResourceAccess? access;
        InferenceResourceReference[] references;
        LlmAgentTurnRequest? prospective = null;
        lock (_sync)
        {
            ThrowIfDisposed();
            RequireCapability(CapabilitiesFor(current).SupportsContextStatus);
            if (prospectiveTurn is not null)
            {
                RequireIdle();
                prospective = FreezeTurn(current, prospectiveTurn);
            }
            access = _callerServices?.Resources;
            references = [.. ResourceReferences(_context, prospective ?? _run?.Turn ?? BaseTurn())];
        }
        var resources = await ResolveResourcesAsync(access, references, cancellationToken).ConfigureAwait(false);
        LlmAgentContext measured;
        LlmAgentTurnRequest measuredTurn;
        LlmChatRequest request;
        lock (_sync)
        {
            ThrowIfDisposed();
            if (prospective is { } turn)
            {
                RequireIdle();
                measured = Append(_context, new("preview", "preview", SentMessage(turn)), increment: false);
                measuredTurn = turn;
            }
            else
            {
                if (_segmentActive && _latestStatus is not null) return _latestStatus;
                measured = _run is null ? _context : WithQueuedSteering(_context, _run);
                measuredTurn = _run?.Turn ?? BaseTurn();
            }
            request = Request(current, measured, measuredTurn);
        }
        return Status(current, measured, measuredTurn,
            await MeasureAsync(current, request, resources, cancellationToken).ConfigureAwait(false));
    }

    public async Task<LlmRequestAccounting> MeasureContextAsync(LlmAgentContext proposedContext,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        LlmConnection current = await RefreshAsync(cancellationToken).ConfigureAwait(false);
        LlmAgentTurnRequest turn;
        LlmChatRequest request;
        long revision;
        lock (_sync)
        {
            ThrowIfDisposed();
            RequireCapability(CapabilitiesFor(current).SupportsContextStatus);
            if (_segmentActive) { throw new InvalidOperationException("Proposal accounting requires idle or paused execution."); }
            turn = _run?.Turn ?? BaseTurn();
            var proposal = ManagedAgentContext.Import(proposedContext, current, turn.ModelId!, _codec, _supportsResources).Context;
            if (_run is not null) { proposal = WithQueuedSteering(proposal, _run); }
            request = Request(current, proposal, turn);
            revision = _context.Revision;
        }
        ContextEstimate? used = Corrected(
            await MeasureAsync(current, request, ResourceSizes.None, cancellationToken).ConfigureAwait(false), turn.ModelId!);
        cancellationToken.ThrowIfCancellationRequested();
        return ManagedAgentPolicy.Account(turn.ModelId!, used,
            _execution.ContextPolicy, Model(current, turn.ModelId!), LearnedLimit(current, turn.ModelId!)) with
        {
            ContextRevision = revision,
            OutputLimitEnforcement = _capabilities(current, turn.ModelId!).OutputLimitEnforcement
        };
    }

    public async Task<LlmAgentContext> CaptureContextAsync(LlmAgentContextCaptureOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        using var operation = _resourceCallbacks.Enter(cancellationToken);
        cancellationToken = operation.Token;
        LlmAgentContext capture;
        IInferenceResourceAccess? access;
        lock (_sync)
        {
            ThrowIfDisposed();
            RequireCapability(CapabilitiesFor(_connection).SupportsContextCapture);
            if (_segmentActive) { throw new InvalidOperationException("Capture requires settled execution."); }
            capture = ManagedAgentContext.Copy(_context, options?.IncludeAttachmentData == true);
            access = _callerServices?.Resources;
        }
        if (access is not null)
        {
            InferenceResourceSelection selection = await ReadAdmittedSelectionAsync(access, cancellationToken).ConfigureAwait(false);
            capture = LlmResourcePreparation.Adopt(capture, selection);
            await LlmResourcePreparation.ValidateContextAsync(capture, selection, access,
                () => FenceResourceCallback(cancellationToken), cancellationToken).ConfigureAwait(false);
        }
        lock (_sync)
        {
            FenceResourceCallback(cancellationToken);
            if (_segmentActive || _context.Revision != capture.Revision)
                throw new InvalidOperationException("Execution changed while the context capture was admitted.");
            return capture;
        }
    }

    public async Task ReplaceContextAsync(LlmAgentContext context, long expectedRevision, CancellationToken cancellationToken = default)
    {
        using var operation = _resourceCallbacks.Enter(cancellationToken);
        cancellationToken = operation.Token;
        LlmConnection current = await RefreshAsync(cancellationToken).ConfigureAwait(false);
        LlmAgentContext replacement;
        IInferenceResourceAccess? access;
        lock (_sync)
        {
            ThrowIfDisposed();
            RequireCapability(CapabilitiesFor(current).SupportsContextReplacement);
            RequireIdle();
            RequireRevision(expectedRevision);
            replacement = ManagedAgentContext.Import(context, current, _options.ModelId, _codec, _supportsResources).Context;
            access = _callerServices?.Resources;
        }
        if (access is not null)
        {
            InferenceResourceSelection selection = await ReadAdmittedSelectionAsync(access, cancellationToken).ConfigureAwait(false);
            await LlmResourcePreparation.ValidateContextAsync(replacement, selection, access,
                () => FenceResourceCallback(cancellationToken), cancellationToken).ConfigureAwait(false);
        }
        // Validates the replacement's projected request.
        _ = await EstimateAsync(current, Request(current, replacement, BaseTurn()), ResourceSizes.None, cancellationToken)
            .ConfigureAwait(false);
        lock (_sync)
        {
            FenceResourceCallback(cancellationToken);
            RequireIdle();
            RequireRevision(expectedRevision);
            _context = replacement with { Revision = checked(_context.Revision + 1) };
            _latestStatus = null;
        }
    }

    public async IAsyncEnumerable<LlmAgentEvent> RunTurnAsync(LlmAgentTurnRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        using var admission = _resourceCallbacks.Enter(cancellationToken);
        IInferenceResourceAccess? access;
        InferenceResourceSelectionVersion? scope;
        lock (_sync) { ThrowIfDisposed(); access = _callerServices?.Resources; scope = _resourceScope; }
        if (access is not null && scope is not null)
            LlmResourcePreparation.ValidateScope(access, scope, () => FenceResourceCallback(admission.Token), admission.Token);
        LlmConnection current = await RefreshAsync(admission.Token).ConfigureAwait(false);
        LiveRun run;
        Segment segment;
        LlmAgentTurnRequest turn;
        string turnId;
        LlmAgentContext projected;
        LlmAgentContextEntry? user = null;
        bool attach = false, clearedEmpty = false;
        string contextText = string.Empty;
        lock (_sync)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ThrowIfDisposed();
            RequireIdle();
            turn = FreezeTurn(current, request);
            // Validate the entire projected request before mutating context or emitting start.
            _ = ManagedAgentContext.Import(_context, current, turn.ModelId!, _codec, _supportsResources);
            turnId = NewId();
            // The turn context attaches only when it differs from the last copy still in history, so history is
            // never rewritten to add or remove it. Empty input appends no user entry unless the context attaches.
            // The remembered fields update only where the projected context is installed, so a failed or
            // cancelled measurement keeps them as they were.
            contextText = TextContent(turn.TurnContext);
            attach = turn.TurnContext.Count > 0 && ShouldAttachContext(contextText);
            clearedEmpty = !attach && _lastAttachedContext is not null && turn.TurnContext.Count == 0;
            if (attach) user = new LlmAgentContextEntry(NewId(), turnId, SentMessage(turn));
            else if (clearedEmpty)
            {
                // The block became empty after a non-empty one: say the earlier context no longer applies.
                string inputText = TextContent(turn.Input);
                user = new LlmAgentContextEntry(NewId(), turnId, new("user", inputText.Length == 0
                    ? "The earlier turn context no longer applies."
                    : inputText + "\n\nThe earlier turn context no longer applies.") { Attachments = turn.Attachments });
            }
            else user = turn.Input.Count == 0 && turn.Attachments.Count == 0
                ? null : new LlmAgentContextEntry(NewId(), turnId, UserMessage(turn));
            projected = user is null ? _context : Append(_context, user);
            // The turn holds the session while its request is measured, so the context cannot change meanwhile.
            _segmentActive = true;
            _latestStatus = null;
        }
        bool started = false;
        try
        {
            LlmAgentContextStatus status = Status(current, projected, turn,
                await EstimateAsync(current, Request(current, projected, turn), ResourceSizes.None, cancellationToken).ConfigureAwait(false));
            lock (_sync)
            {
                cancellationToken.ThrowIfCancellationRequested();
                ThrowIfDisposed();
                _latestStatus = status;
                run = new(turn, turnId)
                {
                    Telemetry = turn.Telemetry is { } carrier ? new(_callerServices?.Telemetry, carrier) : null
                };
                _context = projected;
                if (attach && user is not null) { _lastAttachedContext = contextText; _lastAttachedEntryId = user.Id; }
                else if (clearedEmpty) { _lastAttachedContext = null; _lastAttachedEntryId = null; }
                _run = run;
                segment = StartSegment(run, cancellationToken);
                started = true;
            }
        }
        finally
        {
            if (!started) lock (_sync) { _segmentActive = false; }
        }
        admission.Dispose();
        await foreach (var item in ReadSegmentAsync(run, segment, cancellationToken)) { yield return item; }
    }

    public async IAsyncEnumerable<LlmAgentEvent> ContinueTurnAsync(LlmAgentTurnContinuation continuation,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        RequireCapability(CapabilitiesFor(_connection).SupportsCompactionHandoff);
        yield break;
    }

    public Task SteerAsync(string turnId, string steerId, IReadOnlyList<LlmAgentContent> input,
        IReadOnlyList<LlmAgentContent> turnContext, IReadOnlyList<LlmMessageAttachment> attachments,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ArgumentException.ThrowIfNullOrWhiteSpace(steerId);
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(turnContext);
        ArgumentNullException.ThrowIfNull(attachments);
        LlmAgentTurnRequest steer = ClientTools.Snapshot(new LlmAgentTurnRequest { Input = input, TurnContext = turnContext, Attachments = attachments });
        lock (_sync)
        {
            ThrowIfDisposed();
            LiveRun run = _run is { Terminal: false } active && active.Id == turnId ? active
                : throw new LlmSteerNotAdmittedException("The turn ID is stale or terminal.");
            if (CapabilitiesFor(_connection).SupportsSteering != InferenceSupport.Supported)
                throw new NotSupportedException("The selected model does not support steering.");
            LlmProviderCapabilities capabilities = _capabilities(_connection, run.Turn.ModelId ?? _options.ModelId);
            foreach (LlmMessageAttachment attachment in attachments)
                if (LlmRequestNormalizer.Omission(attachment, capabilities, _callerServices?.Resources is not null) is { } reason)
                    throw new NotSupportedException(reason);
            // As with a turn, the steer carries the turn context only when it differs from the newest queued
            // steer that carries a block, or, when no queued steer carries one, from the last copy in history.
            string contextText = TextContent(steer.TurnContext);
            (string SteerId, LlmChatMessage Message, bool Attached, string? ContextText) newestCarrying =
                run.Steering.Reverse().FirstOrDefault(queued => queued.Attached);
            bool attach = steer.TurnContext.Count > 0 && (newestCarrying is { Attached: true } carrying
                ? carrying.ContextText != contextText : ShouldAttachContext(contextText));
            LlmChatMessage queued = attach ? SentMessage(steer) : UserMessage(steer);
            if (queued.Content.Length == 0 && attachments.Count == 0) throw new ArgumentException("Steering requires input.");
            run.Steering.Enqueue((steerId, queued, attach, attach ? contextText : null));
            return Task.CompletedTask;
        }
    }

    public async Task InterruptAsync(string turnId, CancellationToken cancellationToken = default)
    {
        Task producer;
        Task cancellation;
        LiveRun run;
        lock (_sync)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ThrowIfDisposed();
            run = RequireRun(turnId);
            RequireCapability(CapabilitiesFor(_connection).SupportsInterrupt);
            run.Steering.Clear();
            producer = _producer;
            if (!_segmentActive) { _run = null; run.Dispose(); return; }
            cancellation = run.Cancellation.CancelAsync();
        }
        Task interruption = Task.WhenAll(cancellation, producer.WaitAsync(cancellationToken));
        try { await interruption.ConfigureAwait(false); }
        catch
        {
            if (interruption.Exception is { InnerExceptions.Count: > 1 } failures) throw failures;
            throw;
        }
    }

    public async IAsyncEnumerable<LlmAgentEvent> ObserveAsync(
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        await foreach (LlmAgentEvent item in _resources.ObserveAsync(cancellationToken))
        {
            yield return item;
        }
    }

    public Task<IReadOnlyList<LlmAgentResource>> GetResourcesAsync(CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancellationToken.ThrowIfCancellationRequested();
        return NoAgentResources.GetAsync();
    }

    public Task<LlmAgentResourceOutput> ReadResourceOutputAsync(string resourceId, string? cursor,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(resourceId);
        cancellationToken.ThrowIfCancellationRequested();
        return NoAgentResources.ReadAsync();
    }

    public Task<LlmAgentResourceStopStatus> StopResourceAsync(string resourceId, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(resourceId);
        cancellationToken.ThrowIfCancellationRequested();
        return _resources.StopAsync();
    }

    public ValueTask DisposeAsync()
    {
        lock (_sync)
        {
            if (_completion is null)
            {
                _completion = new(TaskCreationOptions.RunContinuationsAsynchronously);
                if (_termination is null) _ = ForwardRetirementAsync(RetireAsync(), _completion);
            }
            return new(_completion.Task);
        }
    }

    // Cancels the running request and the resource callbacks, and releases without waiting for the producer or for a
    // retirement already under way.
    public Task TerminateAsync(CancellationToken cancellationToken = default)
    {
        lock (_sync)
        {
            if (_termination is not null) return _termination;
            if (_retirementSettled) return _completion!.Task;
            if (!_disposed) _resources.Dispose();
            _disposed = true;
            _completion ??= new(TaskCreationOptions.RunContinuationsAsynchronously);
            Task cancellation = _run?.Cancellation.CancelAsync() ?? Task.CompletedTask;
            Task callbacks = _resourceCallbacks.TerminateAsync(() => Task.CompletedTask);
            _termination = _completion.Task;
            _ = ForwardTerminationAsync(Task.WhenAll(cancellation, callbacks), _completion);
            return _termination;
        }
    }

    // A retirement's outcome reaches the callers only while no termination exists.
    [SuppressMessage("Design", "CA1031", Justification = "The shared completion preserves the retirement's failure for every disposal caller.")]
    private async Task ForwardRetirementAsync(Task retirement, TaskCompletionSource completion)
    {
        Exception? failure = null;
        try { await retirement.ConfigureAwait(false); }
        catch (Exception error) { failure = error; }
        lock (_sync)
        {
            if (_termination is not null) return;
            _retirementSettled = true;
        }
        if (failure is null) completion.TrySetResult();
        else completion.TrySetException(failure);
    }

    [SuppressMessage("Design", "CA1031", Justification = "The shared completion preserves the termination's failures for every caller.")]
    private static async Task ForwardTerminationAsync(Task termination, TaskCompletionSource completion)
    {
        try
        {
            await termination.ConfigureAwait(false);
            completion.TrySetResult();
        }
        catch (Exception error)
        {
            completion.TrySetException(termination.Exception is { InnerExceptions.Count: > 1 } failures ? failures : error);
        }
    }

    private async Task RetireAsync()
    {
        LiveRun? run;
        Task producer;
        Task cancellation;
        Task callbacks;
        lock (_sync)
        {
            _disposed = true;
            _resources.Dispose();
            run = _run;
            producer = _producer;
            cancellation = run?.Cancellation.CancelAsync() ?? Task.CompletedTask;
            callbacks = _resourceCallbacks.RetireAsync();
        }
        Task retirement = Task.WhenAll(cancellation, producer, callbacks);
        try { await retirement.ConfigureAwait(false); }
        catch
        {
            if (retirement.Exception is { InnerExceptions.Count: > 1 } failures) throw failures;
            throw;
        }
        finally
        {
            lock (_sync)
            {
                _hostedTools = [];
                _toolHandler = null;
                _callerServices = null;
                _run = null;
                if (!_segmentActive) { run?.Dispose(); }
            }
        }
    }

    // Called while admission owns _sync, before interrupt/disposal can observe the run.
    private Segment StartSegment(LiveRun run, CancellationToken cancellationToken)
    {
        var cancellation = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, run.Cancellation.Token);
        var channel = Channel.CreateBounded<LlmAgentEvent>(new BoundedChannelOptions(32)
        {
            SingleReader = true,
            SingleWriter = false,
            FullMode = BoundedChannelFullMode.Wait
        });
        var completion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _producer = completion.Task;
        _ = Task.Run(async () =>
        {
            try
            {
                await ProduceAsync(run, channel.Writer, cancellation.Token).ConfigureAwait(false);
                completion.TrySetResult();
            }
            catch (Exception error) { completion.TrySetException(error); }
        }, CancellationToken.None);
        return new(channel.Reader, cancellation, _producer);
    }

    private async IAsyncEnumerable<LlmAgentEvent> ReadSegmentAsync(LiveRun run, Segment segment,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        try
        {
            await foreach (var item in segment.Reader.ReadAllAsync(cancellationToken)) { yield return item; }
        }
        finally { await DrainSegmentAsync(run, segment).ConfigureAwait(false); }
    }

    private async Task DrainSegmentAsync(LiveRun run, Segment segment)
    {
        Task retirement = Task.WhenAll(segment.Cancellation.CancelAsync(), segment.Producer);
        try { await retirement.ConfigureAwait(false); }
        catch
        {
            if (retirement.Exception is { InnerExceptions.Count: > 1 } failures) throw failures;
            throw;
        }
        finally
        {
            lock (_sync)
            {
                _segmentActive = false;
                _run = null;
                run.Dispose();
            }
            segment.Cancellation.Dispose();
        }
    }

    private async Task ProduceAsync(LiveRun run, ChannelWriter<LlmAgentEvent> writer, CancellationToken token)
    {
        bool executingMixedTools = false;
        try
        {
            await writer.WriteAsync(new LlmAgentTurnStartedEvent(ThreadId, run.Id), token);
            if (_context.Entries.Count == 0)
            {
                // Empty input on an empty context leaves nothing to send.
                await CompleteAsync(run, writer, LlmAgentCompletionReason.Completed, token);
                return;
            }
            if (_context.Entries.Any(entry => entry.Message.OmittedAttachments.Count > 0))
            {
                await writer.WriteAsync(new LlmAgentWarningEvent(ThreadId, run.Id,
                    "Some restored attachments are unavailable; omission descriptors are not sent to the model."), token);
            }
            if (Interlocked.Exchange(ref _startOmittedContinuationStates, 0) is int omitted and > 0)
            {
                await writer.WriteAsync(new LlmAgentWarningEvent(ThreadId, run.Id,
                    $"Response state from {omitted} earlier messages was not carried to this model."), token);
            }
            bool preserve = _execution.ContextPolicy.PreserveSuppliedContext;
            HashSet<string> emptied;
            lock (_sync) { (emptied, _emptiedByOmission) = (_emptiedByOmission, []); }
            if (emptied.Count > 0 && !preserve && !await SummarizeOmittedAsync(run, emptied, writer, token).ConfigureAwait(false)) return;
            while (run.Iterations < _execution.MaxModelIterations)
            {
                LlmConnection current;
                LlmChatRequest request;
                LlmAgentContextStatus status;
                ContextEstimate? estimate;
                IInferenceResourceAccess? access;
                InferenceResourceReference[] references;
                List<string> taken;
                lock (_sync)
                {
                    taken = AdmitSteering(run);
                    access = _callerServices?.Resources;
                    references = [.. ResourceReferences(_context, run.Turn)];
                }
                foreach (string steerId in taken)
                    await writer.WriteAsync(new LlmAgentSteerTakenEvent(ThreadId, run.Id, steerId), token);
                var resources = await ResolveResourcesAsync(access, references, token).ConfigureAwait(false);
                (current, request, estimate, status) = await MeasureStepAsync(run, resources, token).ConfigureAwait(false);
                await writer.WriteAsync(new LlmAgentContextStatusEvent(ThreadId, run.Id, status), token);
                if (status.NeedsCompaction is true && !preserve)
                {
                    if (!await CompactRunAsync(run, writer, token).ConfigureAwait(false)) return;
                    (current, request, estimate, status) = await MeasureStepAsync(run, resources, token).ConfigureAwait(false);
                    await writer.WriteAsync(new LlmAgentContextStatusEvent(ThreadId, run.Id, status), token);
                }
                string stepId = NewId();
                var retries = new Dictionary<LlmStepRetryKind, int>();
                request = request with { Telemetry = run.Telemetry };
                LlmChatRequest originalRequest = request;
                LlmChatResult? result = null;
                int providerAttempt = 0;
                try
                {
                    for (int attempt = 1; ; attempt++)
                    {
                        bool replacementStarted = false;
                        bool hostedStarted = false;
                        try
                        {
                            await foreach (var item in StreamModelAsync(run, originalRequest, request, stepId, retries, writer,
                                () => ++providerAttempt, token))
                            {
                                if (request.Resources is not null)
                                {
                                    try { FenceResourceCallback(token); }
                                    catch (Exception error) { ExceptionDispatchInfo.Capture(LlmResourcePreparation.AsResourceFailure(error, token)).Throw(); throw; }
                                }
                                if (result is not null) { throw new InvalidOperationException("Model emitted an event after completion."); }
                                if (attempt > 1 && !replacementStarted)
                                {
                                    await writer.WriteAsync(new LlmAgentActivityEvent(ThreadId, run.Id, stepId, string.Empty), token);
                                    replacementStarted = true;
                                }
                                switch (item)
                                {
                                    case LlmUsageDeltaEvent usage:
                                        LlmUsage? runningTotal = run.UsageUnknown ? null
                                            : UsageTotals.Add(run.Usage, usage.Cumulative, run.UsageCalls == 0);
                                        await writer.WriteAsync(new LlmAgentUsageEvent(ThreadId, run.Id, stepId,
                                            usage.Cumulative, runningTotal)
                                        { ModelId = request.ModelId }, token);
                                        break;
                                    case LlmTextDeltaEvent text:
                                        await writer.WriteAsync(new LlmAgentTextDeltaEvent(ThreadId, run.Id, stepId, text.Delta)
                                        { Telemetry = run.Telemetry?.Current }, token);
                                        break;
                                    case LlmStructuredOutputSnapshotEvent snapshot:
                                        await writer.WriteAsync(new LlmAgentStructuredOutputSnapshotEvent(
                                            ThreadId, run.Id, stepId, snapshot.Content.Clone()) { Telemetry = run.Telemetry?.Current }, token);
                                        break;
                                    case LlmReasoningDeltaEvent reasoning:
                                        await writer.WriteAsync(new LlmAgentReasoningDeltaEvent(ThreadId, run.Id, stepId,
                                            reasoning.Delta, reasoning.IsSummary) { Telemetry = run.Telemetry?.Current }, token);
                                        break;
                                    case LlmHostedToolCallStartedEvent hosted:
                                        hostedStarted = true;
                                        await writer.WriteAsync(new LlmAgentHostedToolCallStartedEvent(
                                            ThreadId, run.Id, stepId, hosted.CallId, hosted.Kind, hosted.Name) { Telemetry = run.Telemetry?.Current }, token);
                                        break;
                                    case LlmHostedToolCallProgressEvent hosted:
                                        await writer.WriteAsync(new LlmAgentHostedToolCallProgressEvent(
                                            ThreadId, run.Id, stepId, hosted.CallId, hosted.Phase), token);
                                        break;
                                    case LlmHostedToolCallCompletedEvent { Call.Output: LlmHostedImageOutput image } hosted:
                                        await WriteImageOutputAsync(run, stepId, hosted.Call, image, writer, token);
                                        break;
                                    case LlmHostedToolCallCompletedEvent hosted:
                                        await writer.WriteAsync(new LlmAgentHostedToolCallCompletedEvent(
                                            ThreadId, run.Id, stepId, HostedTools.Snapshot(hosted.Call)), token);
                                        break;
                                    case LlmCitationEvent citation:
                                        await writer.WriteAsync(new LlmAgentCitationEvent(
                                            ThreadId, run.Id, stepId, citation.Citation), token);
                                        break;
                                    case LlmChatCompletionEvent completion:
                                        result = completion.Result;
                                        await writer.WriteAsync(new LlmAgentCitationsSnapshotEvent(
                                            ThreadId, run.Id, stepId, result.Citations), token);
                                        break;
                                }
                            }
                            break;
                        }
                        catch (ModelRequestRefusedException refusal)
                        {
                            await CompleteAsync(run, writer, LlmAgentCompletionReason.Refusal, token, refusal.Reason);
                            return;
                        }
                        catch (StepResend resend) when (result is null && !token.IsCancellationRequested)
                        {
                            bool hostedTools = hostedStarted || request.HostedTools.Any(tool => tool is not LlmImageGenerationTool);
                            int? nextAttempt = hostedTools ? null : retries.Values.Sum() + 2;
                            run.UsageUnknown = true;
                            await writer.WriteAsync(new LlmAgentResponseRecoveryEvent(ThreadId, run.Id, stepId, nextAttempt)
                            {
                                Delay = hostedTools ? null : resend.Retry.Delay,
                                Error = resend.Message
                            }, token);
                            if (hostedTools)
                            {
                                await CompleteAsync(run, writer, LlmAgentCompletionReason.ProviderFailure, token, HostedReplayMessage,
                                    failure: ManagedFailure.Of(resend.Retry.Kind == LlmStepRetryKind.StreamInterrupted
                                        ? LlmAgentFailureKind.StreamInterrupted : LlmAgentFailureKind.ProviderError, resend.InnerException));
                                return;
                            }
                            CountRetry(retries, resend.Retry);
                            if (resend.Retry.Kind == LlmStepRetryKind.StreamInterrupted) retries[LlmStepRetryKind.Transient] = 0;
                            await Task.Delay(resend.Retry.Delay, token);
                            request = WithReminder(originalRequest, resend.Retry.Reminder);
                            stepId = NewId();
                        }
                        catch (LlmProviderException error) when (result is null && !token.IsCancellationRequested
                            && error.IsResponseStreamInterrupted)
                        {
                            bool hostedTools = hostedStarted || request.HostedTools.Any(tool => tool is not LlmImageGenerationTool);
                            run.UsageUnknown = true;
                            await writer.WriteAsync(new LlmAgentResponseRecoveryEvent(ThreadId, run.Id, stepId, null)
                            {
                                Error = error.Message
                            }, token);
                            string message = hostedTools ? HostedReplayMessage
                                : $"The model response stream was interrupted. Recovery failed after {retries.Values.Sum() + 1} attempts. Completed tool results are retained. Resume to continue.";
                            // A reported error says why; a stream that just ended does not.
                            if (!hostedTools && !message.Contains(error.Message, StringComparison.Ordinal))
                                message += $" Last error: {error.Message}";
                            await CompleteAsync(run, writer, LlmAgentCompletionReason.ProviderFailure, token, message,
                                failure: ManagedFailure.Of(LlmAgentFailureKind.StreamInterrupted, error));
                            return;
                        }
                    }
                }
                catch (LlmProviderException error) when (error.IsContextOverflow)
                {
                    if (preserve || run.OverflowResent)
                    {
                        await CompleteAsync(run, writer, LlmAgentCompletionReason.ProviderFailure, token, error.Message,
                            failure: ManagedFailure.Of(LlmAgentFailureKind.ProviderError, error));
                        return;
                    }
                    // The first too-long refusal teaches the model's size, compacts whatever the measure says and
                    // sends the same step again; a second refusal in the turn ends it.
                    run.OverflowResent = true;
                    if (estimate is { } refused)
                        await _learned.ObserveRefusalAsync(_connectionId, request.ModelId, refused.Tokens, error.ReportedInputTokens,
                            error.ReportedContextLimit, Model(current, request.ModelId)?.MaxContextTokens, token).ConfigureAwait(false);
                    if (Limits(current, request.ModelId) is null)
                    {
                        await CompleteAsync(run, writer, LlmAgentCompletionReason.ProviderFailure, token, error.Message,
                            failure: ManagedFailure.Of(LlmAgentFailureKind.ProviderError, error));
                        return;
                    }
                    if (!await CompactRunAsync(run, writer, token).ConfigureAwait(false)) return;
                    continue;
                }
                catch (LlmProviderException error) when ((error.RefusedSettings
                    & ~_learned.RefusedSettings(_connectionId, request.ModelId)) != LlmRefusedSettings.None)
                {
                    // The service refused a value as unsupported: remember it for this connection and model, and send the
                    // step once more without it. Each resend adds a flag, so a step is sent at most three times (B4).
                    _learned.ObserveRefusedSettings(_connectionId, request.ModelId, error.RefusedSettings);
                    continue;
                }
                if (request.Resources is not null)
                {
                    try { FenceResourceCallback(token); }
                    catch (Exception error) { ExceptionDispatchInfo.Capture(LlmResourcePreparation.AsResourceFailure(error, token)).Throw(); throw; }
                }
                if (result is null)
                {
                    run.LocalFailure = LlmAgentFailureKind.StreamEndedWithoutAnswer;
                    throw new InvalidOperationException("Model stream ended without completion.");
                }
                if (estimate is { IncludesProviderReport: false } observed && result.Usage?.InputTokens is int reported
                    && result.Usage.HostedToolCallCount is null or 0
                    && Limits(current, request.ModelId) is { } window)
                    _learned.ObserveReport(_connectionId, request.ModelId, observed.Tokens, reported, window.UsableWindow);
                run.Iterations++;
                AddUsage(run, result.Usage);
                await writer.WriteAsync(new LlmAgentUsageEvent(ThreadId, run.Id, stepId, result.Usage, run.Usage)
                {
                    ModelId = result.ModelId ?? request.ModelId
                }, token);
                if (result.Status is not (LlmCompletionStatus.Completed or LlmCompletionStatus.RequiresAction or LlmCompletionStatus.Unknown))
                {
                    if (result.Status == LlmCompletionStatus.Incomplete
                        && result.ContinuationState is not null && result.ToolCalls.Count == 0)
                    {
                        AppendAssistant(current, stepId, run, result);
                        await writer.WriteAsync(new LlmAgentMessageCompletedEvent(ThreadId, run.Id, stepId, result.Text)
                        { Telemetry = result.Text.Length > 0 ? run.Telemetry?.Current : null }, token);
                    }
                    LlmAgentCompletionReason ended = result.Status switch
                    {
                        LlmCompletionStatus.Refused => LlmAgentCompletionReason.Refusal,
                        LlmCompletionStatus.Incomplete => LlmAgentCompletionReason.Truncation,
                        _ => LlmAgentCompletionReason.ProviderFailure
                    };
                    // The person is told what the provider said, not only which kind of ending this was.
                    // A provider can report an empty explanation, so the first value that says something is used.
                    string? detail = new[] { result.Refusal, result.ErrorMessage, result.IncompleteReason, result.RefusalCategory,
                        result.FinishReason }.FirstOrDefault(value => !string.IsNullOrWhiteSpace(value));
                    string? requestId = ManagedFailure.Label(result.Diagnostics?.RequestId);
                    string description = ended.ToString()
                        + (detail is null ? "" : $": {SecretRedactor.Sanitize(detail, LlmCredential.Parse(_connection.Credential))}")
                        + (requestId is null ? "" : $" (request {requestId})");
                    await CompleteAsync(run, writer, ended, token, description, AnswerCheck(run, result, ended),
                        ended == LlmAgentCompletionReason.ProviderFailure
                            ? new(LlmAgentFailureKind.ProviderError, result.Diagnostics?.HttpStatusCode,
                                ManagedFailure.Label(result.ErrorCode), requestId) : null);
                    return;
                }
                if (result.Status == LlmCompletionStatus.Unknown && result.ToolCalls.Count > 0)
                {
                    AppendAssistant(current, stepId, run, result);
                    await writer.WriteAsync(new LlmAgentMessageCompletedEvent(ThreadId, run.Id, stepId, result.Text)
                        { Telemetry = result.Text.Length > 0 ? run.Telemetry?.Current : null }, token);
                    await CompleteAsync(run, writer, LlmAgentCompletionReason.Unknown, token);
                    return;
                }
                if (result.ToolCalls.Count > 0 && _options.ToolHandling == LlmAgentToolHandling.ReturnRequests)
                {
                    await ReturnRequestsAsync(current, run, stepId, result, writer, token);
                    return;
                }
                AppendAssistant(current, stepId, run, result);
                // Mixed calls retain actual completed results; interruption leaves the remaining tail unresolved.
                if (result.ToolCalls.Count > 0)
                {
                    executingMixedTools = result.ToolCalls.Any(call => call is LlmShellCall);
                    try { await writer.WriteAsync(new LlmAgentMessageCompletedEvent(ThreadId, run.Id, stepId, result.Text)
                        { Telemetry = result.Text.Length > 0 ? run.Telemetry?.Current : null }, token); }
                    finally { await ExecuteToolsAsync(run, result.ToolCalls, writer, token); }
                    executingMixedTools = false;
                    token.ThrowIfCancellationRequested();
                    continue;
                }
                await writer.WriteAsync(new LlmAgentMessageCompletedEvent(ThreadId, run.Id, stepId, result.Text)
                        { Telemetry = result.Text.Length > 0 ? run.Telemetry?.Current : null }, token);
                if (result.ToolCalls.Count == 0)
                {
                    if (result.Status == LlmCompletionStatus.RequiresAction)
                    {
                        run.LocalFailure = LlmAgentFailureKind.ToolRequestWithoutCalls;
                        throw new InvalidOperationException("Model requested tools without returning calls.");
                    }
                    lock (_sync)
                    {
                        if (run.Steering.Count > 0) { continue; }
                        EndRun(run);
                    }
                    LlmAgentCompletionReason reason = result.Status == LlmCompletionStatus.Unknown
                        ? LlmAgentCompletionReason.Unknown : LlmAgentCompletionReason.Completed;
                    await CompleteAsync(run, writer, reason, token, structuredOutput: AnswerCheck(run, result, reason));
                    return;
                }
            }
            await CompleteAsync(run, writer, LlmAgentCompletionReason.IterationLimit, token);
        }
        catch (OperationCanceledException error) when (token.IsCancellationRequested && !LlmResourcePreparation.IsResourceFailure(error))
        {
            // Best effort only: a cancelled/abandoned reader must never block tool settlement.
            writer.TryWrite(new LlmAgentTurnCompletedEvent(ThreadId, run.Id, LlmAgentCompletionReason.Interruption, null));
            if (executingMixedTools) writer.TryComplete(error);
        }
        catch (Exception error)
        {
            // An unclassified failure reports its type and its message with credentials removed.
            try
            {
                if (error is not LlmProviderException)
                {
                    // Runtime type and managed frames contain no exception messages or provider payloads.
                    await writer.WriteAsync(new LlmAgentWarningEvent(ThreadId, run.Id,
                        $"Managed execution exception: {error.GetType().FullName}\n{new System.Diagnostics.StackTrace(error, fNeedFileInfo: false)}"), token);
                }
                await writer.WriteAsync(new LlmAgentTurnCompletedEvent(ThreadId, run.Id, LlmAgentCompletionReason.ProviderFailure,
                    error is LlmProviderException provider ? provider.Message
                        : $"{error.GetType().Name}: {SecretRedactor.Sanitize(error.Message, LlmCredential.Parse(_connection.Credential))}")
                { Failure = ManagedFailure.OfUnclassified(error, run.LocalFailure) }, token);
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested) { }
            if (executingMixedTools || LlmResourcePreparation.IsResourceFailure(error)) writer.TryComplete(error);
            if (LlmResourcePreparation.IsCleanupFailure(error)) throw;
        }
        finally
        {
            lock (_sync) { EndRun(run); }
            writer.TryComplete();
        }
    }

    private LlmAgentContextEntry AppendAssistant(LlmConnection current, string stepId, LiveRun run, LlmChatResult result)
    {
        var assistant = new LlmAgentContextEntry(stepId, run.Id, ManagedAgentContext.CopyMessage(new("assistant", result.Text)
        {
            // History is replayed to the provider; the calls run, and are shown, from the result.
            ToolCalls = [.. result.ToolCalls.Select(call => call is LlmToolCall function
                ? function with { ArgumentsJson = ClientTools.ReplayArguments(function.ArgumentsJson) } : call)],
            ContinuationState = result.ContinuationState
        }));
        ValidateCalls(current, result.ToolCalls);
        lock (_sync) { _context = Append(_context, assistant); }
        return assistant;
    }

    private async Task ExecuteToolsAsync(LiveRun run, IReadOnlyList<LlmClientToolCall> returnedCalls,
        ChannelWriter<LlmAgentEvent> writer, CancellationToken token)
    {
        if (returnedCalls.Any(call => call is LlmShellCall))
        {
            string? entryId = null;
            foreach (LlmClientToolCall call in returnedCalls)
            {
                FenceResourceCallback(token);
                LlmClientToolResult result = call switch
                {
                    LlmToolCall function => await InvokeFunctionAsync(run, function, writer,
                        message => throw new InvalidOperationException(message), () => { }, () =>
                        {
                            lock (_sync)
                            {
                                if (_disposed || !ReferenceEquals(_run, run)) throw new OperationCanceledException(token);
                            }
                        }, token),
                    LlmShellCall shell => await InvokeShellAsync(run, shell, token),
                    _ => throw new NotSupportedException("Unknown client tool call.")
                };
                lock (_sync)
                {
                    if (_disposed || !ReferenceEquals(_run, run)) throw new OperationCanceledException(token);
                    if (entryId is null)
                    {
                        entryId = NewId();
                        _context = Append(_context, new(entryId, run.Id, new("user", "") { ToolResults = [result] }));
                    }
                    else
                    {
                        _context = _context with
                        {
                            Revision = _context.Revision + 1,
                            Entries = _context.Entries.Select(entry => entry.Id == entryId
                                ? entry with { Message = entry.Message with { ToolResults = [.. entry.Message.ToolResults, result] } }
                                : entry).ToArray()
                        };
                    }
                }
            }
            return;
        }
        IReadOnlyList<LlmToolCall> calls = ClientTools.Functions(returnedCalls);
        bool parallel = _execution.ToolExecutionMode == LlmAgentToolExecutionMode.Parallel
            && !calls.Any(call => _tools.TryGetValue(call.Name, out var tool) && tool.RequiresSequentialExecution);
        using var concurrency = new SemaphoreSlim(parallel ? _execution.MaxConcurrentTools : 1);
        async Task<LlmToolResult> InvokeAsync(LlmToolCall call)
        {
            bool entered = false;
            bool started = false;
            async Task<LlmToolResult> FailedAsync(string message)
            {
                if (!token.IsCancellationRequested)
                {
                    try
                    {
                        await writer.WriteAsync(new LlmAgentToolEvent(ThreadId, run.Id, call.Id, null,
                        call.Name, RecordedArguments(call.ArgumentsJson), false, "failed",
                        LlmToolOutput.FromText(message, isError: true)) { Telemetry = run.Telemetry?.Current }, token);
                    }
                    catch (OperationCanceledException) when (token.IsCancellationRequested) { }
                }
                return new(call.Id, LlmToolOutput.FromText(message, isError: true));
            }
            try
            {
                await concurrency.WaitAsync(token);
                entered = true;
                return await InvokeFunctionAsync(run, call, writer, FailedAsync, () => started = true, () => { }, token);
            }
            catch (Exception error) when (LlmResourcePreparation.IsResourceFailure(error)) { throw; }
            catch (OperationCanceledException) when (token.IsCancellationRequested)
            {
                return new(call.Id, LlmToolOutput.FromText(started ? "Tool interrupted; external outcome is unknown. Do not automatically replay."
                    : "Tool was not executed because the run was cancelled.", isError: true));
            }
            catch (Exception error)
            {
                return await FailedAsync(ClientTools.HandlerFailure(error, _connection));
            }
            finally { if (entered) { concurrency.Release(); } }
        }
        LlmToolResult[] results;
        if (parallel)
        {
            Task<LlmToolResult[]> completion = Task.WhenAll(calls.Select(InvokeAsync));
            try { results = await completion; }
            catch
            {
                if (completion.Exception is { InnerExceptions.Count: > 1 } failures) throw failures;
                throw;
            }
        }
        else
        {
            var ordered = new List<LlmToolResult>();
            foreach (var call in calls) { ordered.Add(await InvokeAsync(call)); }
            results = [.. ordered];
        }
        lock (_sync)
        {
            var entry = new LlmAgentContextEntry(NewId(), run.Id, new("user", "") { ToolResults = results });
            _context = Append(_context, entry);
        }
    }

    private async Task<LlmToolResult> InvokeFunctionAsync(LiveRun run, LlmToolCall call,
        ChannelWriter<LlmAgentEvent> writer, Func<string, Task<LlmToolResult>> failed,
        Action started, Action observeCompleted, CancellationToken token)
    {
        if (!_tools.TryGetValue(call.Name, out var definition)) return await failed(UnknownToolResult);
        if (ArgumentRejection(definition, call.ArgumentsJson, out JsonElement arguments) is { } rejection)
            return await failed(rejection);
        if (_toolHandler is not { } handler) return await failed(ClientTools.NoHandler(call.Name));
        JsonElement recorded = RecordedArguments(call.ArgumentsJson);
        await writer.WriteAsync(new LlmAgentToolEvent(ThreadId, run.Id, call.Id, null, call.Name,
            recorded, null, "started") { Telemetry = run.Telemetry?.Current }, token);
        FenceResourceCallback(token);
        started();
        var returned = await handler(new(ThreadId, run.Id, call.Id, null, call.Name, arguments), token);
        observeCompleted();
        var output = ManagedAgentContext.CopyOutput(returned);
        if (output.Parts.OfType<LlmToolOutputSessionResource>().Any())
        {
            try
            {
                using var callback = _resourceCallbacks.Enter(token);
                IInferenceResourceAccess access;
                lock (_sync)
                {
                    FenceResourceCallback(callback.Token);
                    access = _callerServices?.Resources ?? throw new NotSupportedException("Tool resources require caller-owned access.");
                }
                if (_resourceScope is { } scope)
                    LlmResourcePreparation.ValidateScope(access, scope, () => FenceResourceCallback(callback.Token), callback.Token);
                await LlmResourcePreparation.AuthorizeToolOutputAsync(output, access,
                    () => FenceResourceCallback(callback.Token), callback.Token).ConfigureAwait(false);
                FenceResourceCallback(callback.Token);
            }
            catch (Exception error) { ExceptionDispatchInfo.Capture(LlmResourcePreparation.AsResourceFailure(error, token)).Throw(); throw; }
        }
        var mapped = new LlmToolResult(call.Id, output);
        if (!token.IsCancellationRequested)
        {
            try
            {
                await writer.WriteAsync(new LlmAgentToolEvent(ThreadId, run.Id, call.Id, null, call.Name,
                    recorded, !output.IsError, "completed", mapped.Output), token);
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested) { }
        }
        return mapped;
    }

    /// <summary>
    /// Saves an image the model produced as a session resource, then reports the completed call without its bytes and
    /// the image as a resource attachment. A failed save ends the turn as other resource failures do.
    /// </summary>
    private async Task WriteImageOutputAsync(LiveRun run, string stepId, LlmHostedToolCall call, LlmHostedImageOutput image,
        ChannelWriter<LlmAgentEvent> writer, CancellationToken token)
    {
        string mediaType = image.MediaType;
        InferenceResourceCommitResult committed;
        try
        {
            using var callback = _resourceCallbacks.Enter(token);
            IInferenceResourceAccess access;
            lock (_sync)
            {
                FenceResourceCallback(callback.Token);
                access = _callerServices?.Resources ?? throw new NotSupportedException("Generated images require caller-owned access.");
            }
            string extension = mediaType[(mediaType.IndexOf('/', StringComparison.Ordinal) + 1)..];
            committed = await ImageResourceOperations.CommitAsync(access, $"image-{call.CallId}.{extension}", mediaType,
                image.Data, token: token).ConfigureAwait(false);
        }
        catch (Exception error) { ExceptionDispatchInfo.Capture(LlmResourcePreparation.AsResourceFailure(error, token)).Throw(); throw; }
        await writer.WriteAsync(new LlmAgentHostedToolCallCompletedEvent(ThreadId, run.Id, stepId,
            HostedTools.Snapshot(call with { Output = null })), token);
        await writer.WriteAsync(new LlmAgentImageOutputEvent(ThreadId, run.Id, stepId,
            new LlmResourceAttachment(committed.Resource.Reference), mediaType), token);
    }

    private async Task<LlmShellCallResult> InvokeShellAsync(LiveRun run, LlmShellCall call, CancellationToken token)
    {
        using var callback = _resourceCallbacks.Enter(token);
        ILlmAgentShellExecutor executor;
        lock (_sync)
        {
            FenceResourceCallback(callback.Token);
            executor = _callerServices?.ShellExecutor ?? throw new NotSupportedException("Shell calls require a borrowed caller executor.");
        }
        LlmShellCallResult returned = await executor.ExecuteAsync(new(new(ThreadId, SessionId, run.Id, null, null),
            (LlmShellCall)ClientTools.Snapshot(call)), callback.Token).ConfigureAwait(false);
        lock (_sync)
        {
            if (_disposed || !ReferenceEquals(_run, run)) throw new OperationCanceledException(callback.Token);
        }
        ArgumentNullException.ThrowIfNull(returned);
        LlmShellCallResult result = ClientTools.Snapshot(returned);
        if (result.ToolCallId != call.Id || result.Output.Any(output => output.Outcome is not (LlmShellExitedOutcome or LlmShellTimedOutOutcome)))
            throw new InvalidOperationException("Shell executor returned an invalid result identity or outcome.");
        return result;
    }

    private async Task CompleteAsync(LiveRun run, ChannelWriter<LlmAgentEvent> writer, LlmAgentCompletionReason reason,
        CancellationToken token, string? error = null, LlmStructuredOutputValidation? structuredOutput = null,
        LlmAgentFailureDiagnostic? failure = null)
    {
        lock (_sync) { EndRun(run); }
        await writer.WriteAsync(new LlmAgentTurnCompletedEvent(ThreadId, run.Id, reason,
            reason is LlmAgentCompletionReason.Completed or LlmAgentCompletionReason.ToolRequests ? null : error ?? reason.ToString())
        {
            StructuredOutput = structuredOutput,
            Failure = reason == LlmAgentCompletionReason.ProviderFailure ? failure : null
        }, token);
    }

    /// <summary>The final answer's check against the turn's schema, or null when the turn requested none.</summary>
    private static LlmStructuredOutputValidation? AnswerCheck(LiveRun run, LlmChatResult result,
        LlmAgentCompletionReason reason) =>
        run.Turn.OutputSchema is { } schema
            ? ClientTools.AnswerCheck(schema, result.Text, reason,
                result.StructuredOutput?.Enforcement ?? LlmStructuredOutputEnforcement.LocalValidationOnly)
            : null;

    /// <summary>
    /// Ends the turn with the step's calls unrun (B7). The context keeps the assistant text only, so it stays at a
    /// settled boundary; each call is reported with its validation result.
    /// </summary>
    private async Task ReturnRequestsAsync(LlmConnection current, LiveRun run, string stepId, LlmChatResult result,
        ChannelWriter<LlmAgentEvent> writer, CancellationToken token)
    {
        ValidateCalls(current, result.ToolCalls);
        lock (_sync)
        {
            _context = Append(_context, new LlmAgentContextEntry(stepId, run.Id,
                ManagedAgentContext.CopyMessage(new("assistant", result.Text))));
        }
        await writer.WriteAsync(new LlmAgentMessageCompletedEvent(ThreadId, run.Id, stepId, result.Text)
                        { Telemetry = result.Text.Length > 0 ? run.Telemetry?.Current : null }, token);
        foreach (LlmToolCall call in result.ToolCalls.OfType<LlmToolCall>())
        {
            string? rejection = _tools.TryGetValue(call.Name, out var definition)
                ? ArgumentRejection(definition, call.ArgumentsJson, out _) : UnknownToolResult;
            await writer.WriteAsync(rejection is null
                ? new LlmAgentToolEvent(ThreadId, run.Id, call.Id, null, call.Name, RecordedArguments(call.ArgumentsJson),
                    null, "returned") { Telemetry = run.Telemetry?.Current }
                : new LlmAgentToolEvent(ThreadId, run.Id, call.Id, null, call.Name, RecordedArguments(call.ArgumentsJson),
                    false, "failed", LlmToolOutput.FromText(rejection, isError: true)) { Telemetry = run.Telemetry?.Current }, token);
        }
        await CompleteAsync(run, writer, LlmAgentCompletionReason.ToolRequests, token);
    }

    private const string UnknownToolResult = "Unknown tool.";

    /// <summary>
    /// The 6.3 rejection text when the arguments fail the tool's schema, otherwise null. <paramref name="instance"/>
    /// receives the arguments as the model sent them, with a wrapped schema's <c>value</c> unwrapped; a schema that cannot
    /// be checked lets the call run.
    /// </summary>
    private static string? ArgumentRejection(LlmAgentToolDefinition definition, string arguments, out JsonElement instance)
    {
        StructuredOutput.Evaluation evaluation = ToolSchemas.EvaluateArguments(definition.InputSchema, arguments);
        instance = evaluation.Instance;
        return ClientTools.ArgumentRejection(definition.Name, evaluation);
    }

    /// <summary>The model's arguments as JSON when they parse, otherwise a JSON string holding the raw text.</summary>
    private static JsonElement RecordedArguments(string arguments)
    {
        try { return JsonElement.Parse(arguments); }
        catch (JsonException) { return JsonSerializer.SerializeToElement(arguments, ConnectLlmJsonContext.Default.String); }
    }

    /// <summary>
    /// The request one model step sends, normalized as the provider receives it. <paramref name="firstStep"/> applies
    /// the turn's tool choice; later steps use Auto, so a Required or Specific choice does not force every step.
    /// </summary>
    private LlmChatRequest Request(LlmConnection current, LlmAgentContext context, LlmAgentTurnRequest turn, bool firstStep = true) =>
        WithoutRefused(LlmRequestNormalizer.Normalize(current, new()
        {
            ModelId = turn.ModelId!,
            UnboundContinuationState = LlmUnboundContinuationState.Omit,
            Instructions = turn.Instructions ?? _options.Instructions,
            Messages = ManagedAgentContext.Outgoing(context.Entries),
            ConversationKey = ThreadId,
            PromptCache = new LlmPromptCacheHint { Scope = LlmPromptCacheScope.Conversation },
            ReasoningLevel = turn.ReasoningLevel,
            ServiceTier = turn.ServiceTier,
            SecurityAccess = turn.SecurityAccess,
            AgentCount = turn.AgentCount,
            Temperature = turn.Temperature,
            MaxOutputTokens = turn.MaxOutputTokens,
            ToolChoice = turn.ToolChoice is null || firstStep ? turn.ToolChoice : new LlmToolChoice { Mode = LlmToolChoiceMode.Auto },
            StructuredOutput = turn.OutputSchema is { } schema ? new() { Name = "agent_output", Schema = schema } : null,
            Tools = _options.Tools.Select(tool => tool switch
            {
                LlmAgentToolDefinition function => (LlmClientToolDefinition)new LlmToolDefinition
                {
                    Name = function.Name,
                    Description = function.Description,
                    InputSchema = ToolSchemas.Sent(function.InputSchema)
                },
                LlmAgentShellTool shell => shell.Tool,
                _ => throw new NotSupportedException("Unknown agent tool definition.")
            }).ToArray(),
            HostedTools = StepHostedTools(current, turn.ModelId!),
            MaxHostedTurns = _options.MaxHostedTurns,
            Resources = _callerServices?.Resources
        }, _capabilities(current, turn.ModelId!)));

    /// <summary>The caller's tools, with unoffered images dropped, followed by offered session tools of other kinds.</summary>
    private IReadOnlyList<LlmHostedTool> StepHostedTools(LlmConnection current, string modelId)
    {
        IReadOnlySet<LlmHostedToolKind> offered = _capabilities(current, modelId).HostedTools;
        IReadOnlyList<LlmHostedTool> caller = HostedTools.WithoutUnoffered(_hostedTools, offered);
        return [.. caller, .. _sessionHostedTools.Where(tool => offered.Contains(tool.Kind)
            && !_hostedTools.Any(existing => existing.Kind == tool.Kind))];
    }

    /// <summary>The request without the values a refusal taught this connection and model to leave out (5.10).</summary>
    private LlmChatRequest WithoutRefused(LlmChatRequest request)
    {
        LlmRefusedSettings refused = _learned.RefusedSettings(_connectionId, request.ModelId);
        return refused == LlmRefusedSettings.None ? request : request with
        {
            Temperature = refused.HasFlag(LlmRefusedSettings.Temperature) ? null : request.Temperature,
            ReasoningLevel = refused.HasFlag(LlmRefusedSettings.Reasoning) ? null : request.ReasoningLevel
        };
    }

    /// <summary>
    /// The running turn's next step request, the local estimate of its context and the status it gives, recorded as the
    /// latest status. Only the producer changes the context during a run, so the context does not change meanwhile.
    /// </summary>
    private async Task<(LlmConnection Current, LlmChatRequest Request, ContextEstimate? Estimate, LlmAgentContextStatus Status)> MeasureStepAsync(
        LiveRun run, IReadOnlyDictionary<InferenceResourceReference, InferenceResourceDescriptor?> resources,
        CancellationToken token)
    {
        LlmConnection current = await RefreshAsync(token).ConfigureAwait(false);
        LlmAgentContext context;
        LlmChatRequest request, measured;
        lock (_sync)
        {
            context = _context;
            request = Request(current, context, run.Turn, firstStep: run.Iterations == 0) with { TurnId = Guid.Parse(run.Id) };
            measured = Request(current, context, run.Turn);
        }
        ContextEstimate? estimate = await EstimateAsync(current, measured, resources, token).ConfigureAwait(false);
        LlmAgentContextStatus status = Status(current, context, run.Turn, estimate);
        lock (_sync) { _latestStatus = status; }
        return (current, request, estimate, status);
    }

    /// <summary>The status of a request whose local estimate is <paramref name="estimate"/>, corrected with what the model taught.</summary>
    private LlmAgentContextStatus Status(LlmConnection current, LlmAgentContext context, LlmAgentTurnRequest turn, ContextEstimate? estimate)
    {
        LlmAgentContextPolicy policy = ManagedAgentPolicy.Normalize(_execution, Model(current, turn.ModelId!)).ContextPolicy;
        return ManagedAgentPolicy.Status(turn.ModelId!, context.Revision, Corrected(estimate, turn.ModelId!), policy,
            Model(current, turn.ModelId!), LearnedLimit(current, turn.ModelId!));
    }

    /// <summary>An estimate anchored on a provider report is already the provider's count; any other is corrected.</summary>
    private ContextEstimate? Corrected(ContextEstimate? estimate, string modelId) =>
        estimate is { IncludesProviderReport: false } local
            ? local with { Tokens = _learned.Correct(_connectionId, modelId, local.Tokens) }
            : estimate;

    /// <summary>The model's limits under the one limit rule; null when no window is known.</summary>
    private CompactionLimits? Limits(LlmConnection current, string modelId)
    {
        LlmModel? model = Model(current, modelId);
        return CompactionLimits.For(model?.MaxContextTokens, LearnedLimit(current, modelId),
            model?.MaxOutputTokens, ManagedAgentPolicy.Normalize(_execution, model).ContextPolicy);
    }

    /// <summary>The learned limit under the one rule of <see cref="LearnedModelContext.ApplicableLimit"/>.</summary>
    private long? LearnedLimit(LlmConnection current, string modelId) =>
        _learned.ApplicableLimit(_connectionId, current, modelId, Model(current, modelId)?.MaxContextTokens);

    /// <summary>
    /// Compacts the running turn's context, installs it as the next revision and reports it. Returns false when the turn
    /// ended because compaction failed; the context is then unchanged.
    /// </summary>
    private async Task<bool> CompactRunAsync(LiveRun run, ChannelWriter<LlmAgentEvent> writer, CancellationToken token)
    {
        LlmConnection current = await RefreshAsync(token).ConfigureAwait(false);
        LlmAgentContext source;
        CompactionLimits? limits;
        HashSet<string> protectedIds;
        lock (_sync)
        {
            source = _context;
            limits = Limits(current, run.Turn.ModelId!);
            protectedIds = ConversationCompactor.ProtectedEntries(source, run.Id, _tools);
        }
        if (limits is null) return true;
        ILlmAgentHooks? hooks = _callerServices?.Hooks;
        if (hooks is not null)
        {
            (bool proceed, string? reason) = await hooks.BeforeCompactionAsync(run.Id, token).ConfigureAwait(false);
            if (!proceed)
            {
                await CompleteAsync(run, writer, LlmAgentCompletionReason.Refusal, token, reason);
                return false;
            }
        }
        bool compacted = false;
        try
        {
            string itemId = NewId();
            return await ReportCompactionAsync(run, itemId, writer, () => CompactAsync(current, source,
                run.Turn, run.Id, protectedIds, limits, Stage(run, itemId, writer), token), installUnchanged: false, token,
                () => compacted = true).ConfigureAwait(false);
        }
        finally
        {
            if (hooks is not null) await hooks.AfterCompactionAsync(run.Id, compacted, token).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Compacts <paramref name="source"/> for <paramref name="turn"/>'s model. A model whose service compacts is compacted
    /// there, and its compacted entries replace every entry; a failed provider call compacts with the library compactor
    /// instead, as every other model does.
    /// </summary>
    private async Task<CompactionResult> CompactAsync(LlmConnection current, LlmAgentContext source, LlmAgentTurnRequest turn, string currentTurnId,
        IReadOnlySet<string> protectedIds, CompactionLimits limits, Func<string, CancellationToken, ValueTask> stage,
        CancellationToken token)
    {
        if (ProviderCompaction(current, turn.ModelId!) is { } provider)
        {
            try
            {
                LlmAgentContext compacted = await provider.CompactAsync(current, Request(current, source, turn), token)
                    .ConfigureAwait(false);
                return new(source with { Entries = compacted.Entries }, DroppedMessageCount: source.Entries.Count, Usage: null,
                    ShortenedToolOutputCount: 0, RemovedImageCount: 0);
            }
            catch (Exception) when (!token.IsCancellationRequested) { }
        }
        return await _compactor.CompactAsync(source, turn.ModelId!, currentTurnId, protectedIds, limits, stage, token)
            .ConfigureAwait(false);
    }

    /// <summary>The client's own compaction when its service compacts this model, otherwise null.</summary>
    private ILlmProviderCompaction? ProviderCompaction(LlmConnection current, string modelId) =>
        _providerCompaction is { } provider && provider.CompactsProviderSide(current, modelId) ? provider : null;

    /// <summary>
    /// Replaces the entries an opening left empty by omitting native compaction state with a summary of the transcript
    /// turns the context no longer holds. Without a transcript the entries are dropped; with a transcript and no known
    /// limits they stay. Returns false when the turn ended because the summary failed.
    /// </summary>
    private async Task<bool> SummarizeOmittedAsync(LiveRun run, HashSet<string> emptied, ChannelWriter<LlmAgentEvent> writer,
        CancellationToken token)
    {
        LlmConnection current = await RefreshAsync(token).ConfigureAwait(false);
        LlmAgentContext source;
        CompactionLimits? limits;
        bool hasTranscript;
        lock (_sync)
        {
            source = _context;
            limits = Limits(current, run.Turn.ModelId!);
            hasTranscript = _callerServices?.Transcript is not null;
        }
        if (limits is null)
        {
            if (hasTranscript) return true;
            lock (_sync)
            {
                _context = source with
                {
                    Entries = [.. source.Entries.Where(entry => !emptied.Contains(entry.Id))],
                    Revision = checked(source.Revision + 1)
                };
            }
            return true;
        }
        string itemId = NewId();
        return await ReportCompactionAsync(run, itemId, writer, () => _compactor.SummarizeOmittedAsync(source,
            run.Turn.ModelId!, emptied, limits, Stage(run, itemId, writer), token), installUnchanged: true, token)
            .ConfigureAwait(false);
    }

    /// <summary>
    /// Runs one compaction for the running turn, installs a changed result as the next revision, and reports it with
    /// its side requests' usage. A failure ends the turn with its message and the usage it reported.
    /// </summary>
    private async Task<bool> ReportCompactionAsync(LiveRun run, string itemId, ChannelWriter<LlmAgentEvent> writer,
        Func<Task<CompactionResult>> compact, bool installUnchanged, CancellationToken token, Action? onChanged = null)
    {
        CompactionResult result;
        try { result = await compact().ConfigureAwait(false); }
        catch (Exception error) when (!token.IsCancellationRequested
            && error is CompactionFailedException or LlmProviderException)
        {
            LlmUsage? failedUsage = error is CompactionFailedException failed ? failed.Usage : ((LlmProviderException)error).Usage;
            if (failedUsage is not null)
            {
                AddUsage(run, failedUsage);
                await writer.WriteAsync(new LlmAgentUsageEvent(ThreadId, run.Id, NewId(), failedUsage, run.Usage), token);
            }
            await CompleteAsync(run, writer, LlmAgentCompletionReason.ProviderFailure, token, error.Message,
                failure: ManagedFailure.Of(error is CompactionFailedException ? LlmAgentFailureKind.CompactionFailed : LlmAgentFailureKind.ProviderError, error));
            return false;
        }
        bool unchanged = !result.Changed;
        long revision = 0;
        if (!unchanged || installUnchanged)
        {
            await writer.WriteAsync(new LlmAgentActivityEvent(ThreadId, run.Id, itemId, "Applying the compacted context"), token);
            lock (_sync)
            {
                _context = result.Context with { Revision = revision = checked(_context.Revision + 1) };
                if (result.Usage is not null) AddUsage(run, result.Usage);
                // A compaction that dropped the entry carrying the turn context re-attaches it once, as a steer
                // is appended, so the running turn keeps the current block.
                if (_lastAttachedContext is { } carried && _lastAttachedEntryId is not null
                    && !_context.Entries.Any(entry => entry.Id == _lastAttachedEntryId))
                {
                    string entryId = NewId();
                    _context = _context with
                    {
                        Entries = [.. _context.Entries, new LlmAgentContextEntry(entryId, run.Id, new("user", carried))],
                        Revision = checked(_context.Revision + 1)
                    };
                    _lastAttachedEntryId = entryId;
                }
            }
            if (!unchanged) onChanged?.Invoke();
        }
        await writer.WriteAsync(new LlmAgentActivityEvent(ThreadId, run.Id, itemId, string.Empty), token);
        if (unchanged) return true;
        string requestId = NewId();
        await writer.WriteAsync(Compacted(run.Id, requestId, revision, result), token);
        if (result.Usage is not null)
            await writer.WriteAsync(new LlmAgentUsageEvent(ThreadId, run.Id, requestId, result.Usage, run.Usage), token);
        return true;
    }

    /// <summary>The working-indicator stage of one automatic compaction, as an activity event.</summary>
    private Func<string, CancellationToken, ValueTask> Stage(LiveRun run, string itemId, ChannelWriter<LlmAgentEvent> writer) =>
        (text, token) => writer.WriteAsync(new LlmAgentActivityEvent(ThreadId, run.Id, itemId, text), token);

    private LlmAgentCompactedEvent Compacted(string turnId, string requestId, long revision, CompactionResult result) =>
        result.ToEvent(ThreadId, turnId, requestId, revision, carriesContext: false);

    /// <summary>
    /// The entries whose only content was continuation state the import omitted, such as a native compaction from
    /// another connection or model.
    /// </summary>
    private static HashSet<string> EmptiedByOmission(LlmAgentContext? original, LlmAgentContext imported)
    {
        var emptied = new HashSet<string>(StringComparer.Ordinal);
        if (original is null) return emptied;
        for (int index = 0; index < imported.Entries.Count && index < original.Entries.Count; index++)
        {
            LlmChatMessage before = original.Entries[index].Message, after = imported.Entries[index].Message;
            if (before.ContinuationState is not null && after is
                {
                    ContinuationState: null, Content.Length: 0, ToolCalls.Count: 0, ToolResults.Count: 0,
                    Attachments.Count: 0, OmittedAttachments.Count: 0
                })
                emptied.Add(imported.Entries[index].Id);
        }
        return emptied;
    }

    /// <summary>
    /// The corrected size of the request the current turn would send with <paramref name="context"/>, with the estimate
    /// margin.
    /// </summary>
    private async ValueTask<long> MeasureForCompactionAsync(LlmAgentContext context, CancellationToken token)
    {
        LlmConnection current = await RefreshAsync(token).ConfigureAwait(false);
        IInferenceResourceAccess? access;
        LlmAgentTurnRequest turn;
        InferenceResourceReference[] references;
        lock (_sync)
        {
            access = _callerServices?.Resources;
            turn = _run?.Turn ?? BaseTurn();
            references = [.. ResourceReferences(context, turn)];
        }
        var resources = await ResolveResourcesAsync(access, references, token).ConfigureAwait(false);
        ContextEstimate? estimate = Corrected(
            await EstimateAsync(current, Request(current, context, turn), resources, token).ConfigureAwait(false), turn.ModelId!);
        return estimate is { } known ? ManagedAgentPolicy.WithMargin(known).Tokens
            : throw new InvalidOperationException("The request size is unknown.");
    }

    /// <summary>
    /// Sends one summary request on this conversation's connection and returns its result. A refusal a model step would
    /// repeat, or an interrupted stream, follows the client's retry policy; the caller sees only the last failure.
    /// Nothing of a summary reaches the caller before it completes, so a
    /// repeat replays nothing.
    /// </summary>
    private async Task<LlmChatResult> SideRequestAsync(LlmChatRequest request, CancellationToken token)
    {
        var retries = new Dictionary<LlmStepRetryKind, int>();
        LlmChatRequest originalRequest = request;
        while (true)
        {
            try
            {
                return await SummaryRequest.ReadAsync(_stream(request, token), token).ConfigureAwait(false);
            }
            catch (Exception caught) when (!token.IsCancellationRequested)
            {
                Exception error = Unwrapped(caught);
                LlmStepRetry? retry = _retryPolicy.Decide(error, new(retries, false, true));
                if (retry is null) { ExceptionDispatchInfo.Throw(error); }
                CountRetry(retries, retry);
                await Task.Delay(retry.Delay, token).ConfigureAwait(false);
                request = WithReminder(originalRequest, retry.Reminder);
            }
        }
    }

    /// <summary>The corrected size of a text sent as one user message.</summary>
    private async ValueTask<long?> EstimateTextAsync(string text, CancellationToken token)
    {
        LlmConnection current = await RefreshAsync(token).ConfigureAwait(false);
        string modelId;
        lock (_sync) { modelId = _run?.Turn.ModelId ?? _options.ModelId; }
        // A text is part of a request, so it carries the rate but not the framing the whole request carries once.
        return await EstimateAsync(current, new LlmChatRequest { ModelId = modelId, Messages = [new("user", text)] },
            ResourceSizes.None, token).ConfigureAwait(false) is { } estimate
            ? estimate.IncludesProviderReport ? estimate.Tokens : _learned.CorrectText(_connectionId, modelId, estimate.Tokens)
            : null;
    }

    private static void AddUsage(LiveRun run, LlmUsage? usage)
    {
        run.Usage = run.UsageUnknown ? null : UsageTotals.Add(run.Usage, usage, run.UsageCalls == 0);
        run.UsageCalls++;
    }

    /// <summary>
    /// An idle measure of <paramref name="request"/>: the provider's count of the whole request when the client counts
    /// input tokens and can count this request, so no margin is added; otherwise the adapter's estimate. A count failure
    /// fails the measure. The per-step loop and the compactor keep the estimate, so a model step sends no count.
    /// </summary>
    private async ValueTask<ContextEstimate?> MeasureAsync(LlmConnection current, LlmChatRequest request,
        IReadOnlyDictionary<InferenceResourceReference, InferenceResourceDescriptor?> resources, CancellationToken token)
    {
        if (_estimator is ILlmInputTokenCounter counter
            && await counter.CountInputTokensAsync(current, request, token).ConfigureAwait(false) is long tokens)
            return new ContextEstimate(tokens, IncludesProviderReport: true, EntirelyReported: true);
        return await EstimateAsync(current, request, resources, token).ConfigureAwait(false);
    }

    /// <summary>The adapter's estimate of <paramref name="request"/>; it may ask the model service to count text.</summary>
    private ValueTask<ContextEstimate?> EstimateAsync(LlmConnection current, LlmChatRequest request,
        IReadOnlyDictionary<InferenceResourceReference, InferenceResourceDescriptor?> resources, CancellationToken token) =>
        _estimator.EstimateAsync(current, request, resources, token);

    /// <summary>
    /// Reads the live connection for one request and records it as the last one read. The request passes the returned value
    /// to every helper it calls, so no part of it reads <see cref="_connection"/>; the last request to finish its read wins.
    /// </summary>
    private async ValueTask<LlmConnection> RefreshAsync(CancellationToken token)
    {
        LlmConnection current = await _live(token).ConfigureAwait(false);
        _connection = current;
        return current;
    }

    /// <summary>The caller-owned resources a request built from the context and turn sends.</summary>
    private static IEnumerable<InferenceResourceReference> ResourceReferences(LlmAgentContext context, LlmAgentTurnRequest turn) =>
        context.Entries.SelectMany(entry => ResourceSizes.References(entry.Message)).Concat(context.SelectedResources)
            .Concat(turn.Attachments.OfType<LlmResourceAttachment>().Select(attachment => attachment.Resource));

    /// <summary>Resolves descriptors outside the session lock, fenced like every resource callback.</summary>
    private async Task<IReadOnlyDictionary<InferenceResourceReference, InferenceResourceDescriptor?>> ResolveResourcesAsync(
        IInferenceResourceAccess? access, InferenceResourceReference[] references, CancellationToken token)
    {
        if (access is null || references.Length == 0) return ResourceSizes.None;
        using var callback = _resourceCallbacks.Enter(token);
        var resolved = await ResourceSizes.ResolveAsync(access, references, callback.Token).ConfigureAwait(false);
        FenceResourceCallback(callback.Token);
        return resolved;
    }

    private LlmAgentTurnRequest FreezeTurn(LlmConnection current, LlmAgentTurnRequest turn)
    {
        ArgumentNullException.ThrowIfNull(turn);
        ArgumentNullException.ThrowIfNull(turn.Input);
        ArgumentNullException.ThrowIfNull(turn.TurnContext);
        ArgumentNullException.ThrowIfNull(turn.Attachments);
        var capabilities = _capabilities(current, turn.ModelId ?? _options.ModelId);
        HostedTools.Validate(HostedTools.WithoutUnoffered(_hostedTools, capabilities.HostedTools),
            _options.MaxHostedTurns, capabilities.HostedTools);
        ClientTools.ValidateManagedOpening(_options with { ToolHandler = _toolHandler, CallerServices = _callerServices }, capabilities, _supportsResources);
        if (capabilities.SupportsAgentSessions == InferenceSupport.Unsupported)
            throw new NotSupportedException(NativeAgentContract.AgentSessionsUnsupported);
        if (_options.Tools.Count > 0 && (capabilities.SupportsAgentToolUse == InferenceSupport.Unsupported))
            throw new NotSupportedException(NativeAgentContract.AgentToolUseUnsupported);
        return ClientTools.Snapshot(turn) with
        {
            ModelId = turn.ModelId ?? _options.ModelId,
            OutputSchema = turn.OutputSchema?.Clone()
        };
    }

    private LlmAgentTurnRequest BaseTurn() => new() { Input = [], ModelId = _options.ModelId };
    /// <summary>The agent capabilities of the running turn's model (or the session's) on <paramref name="connection"/>.</summary>
    private LlmAgentCapabilities CapabilitiesFor(LlmConnection connection)
    {
        string modelId = _run?.Turn.ModelId ?? _options.ModelId;
        var capabilities = _capabilities(connection, modelId);
        return ClientTools.ManagedCapabilities(capabilities) with
        {
            HostedTools = capabilities.HostedTools,
            SupportsSteeringAttachments = capabilities.Agent.SupportsSteering == InferenceSupport.Supported
                && (capabilities.SupportsPromptImages != InferenceSupport.Unsupported
                    || capabilities.SupportsPromptDocuments != InferenceSupport.Unsupported)
                ? InferenceSupport.Supported : InferenceSupport.Unsupported,
            CompactionSide = ProviderCompaction(connection, modelId) is null ? LlmCompactionSide.Host : LlmCompactionSide.Provider
        };
    }
    private static void RequireCapability(InferenceSupport supported)
    {
        if (supported == InferenceSupport.Unsupported) { throw new NotSupportedException("The selected connection disables this agent operation."); }
    }
    private static LlmModel? Model(LlmConnection current, string id) =>
        (current.Catalog ?? []).FirstOrDefault(model => model.Id == id);
    /// <summary>A turn's input as one user message: the text the context and the transcript record.</summary>
    internal static LlmChatMessage UserMessage(LlmAgentTurnRequest turn) => new("user", TextContent(turn.Input)) { Attachments = turn.Attachments };
    /// <summary>A turn's user message as sent: its input, then its turn context after a blank line.</summary>
    internal static LlmChatMessage SentMessage(LlmAgentTurnRequest turn) => turn.TurnContext.Count == 0 ? UserMessage(turn)
        : UserMessage(turn) with
        {
            Content = string.Join("\n\n", new[] { TextContent(turn.Input), TextContent(turn.TurnContext) }.Where(part => part.Length > 0))
        };
    /// <summary>Whether the block attaches: it differs from the last attached copy, or that copy's entry is gone.</summary>
    private bool ShouldAttachContext(string contextText) =>
        _lastAttachedContext != contextText || _lastAttachedEntryId is null
        || !_context.Entries.Any(entry => entry.Id == _lastAttachedEntryId);
    /// <summary>
    /// The content an adapter sends to a provider that keeps its own thread: the input, then the turn context as one text
    /// block after a blank line, the same text <see cref="SentMessage"/> sends.
    /// </summary>
    internal static IReadOnlyList<LlmAgentContent> SentInput(IReadOnlyList<LlmAgentContent> input, IReadOnlyList<LlmAgentContent> turnContext) =>
        turnContext.Count == 0 ? input : [.. input, new LlmAgentTextContent((input.Count == 0 ? "" : "\n\n") + TextContent(turnContext))];
    /// <summary>Marks the run terminal. History keeps exactly what was sent; nothing is rewritten.</summary>
    private static void EndRun(LiveRun run) => run.Terminal = true;
    /// <summary>The input as message text; an image URL becomes the text <c>[Image: {url}]</c>.</summary>
    private static string TextContent(IReadOnlyList<LlmAgentContent> input) => string.Join("\n", input.Select(item => item switch
    {
        LlmAgentTextContent text => text.Text,
        LlmAgentImageContent image => $"[Image: {image.ImageUrl}]",
        null => throw new ArgumentNullException(nameof(input)),
        _ => throw new NotSupportedException("Unknown agent content.")
    }));
    private List<string> AdmitSteering(LiveRun run)
    {
        List<string> taken = [];
        while (run.Steering.TryDequeue(out var steer))
        {
            string entryId = NewId();
            _context = Append(_context, new LlmAgentContextEntry(entryId, run.Id, steer.Message));
            if (steer.Attached) { _lastAttachedContext = steer.ContextText; _lastAttachedEntryId = entryId; }
            taken.Add(steer.SteerId);
        }
        return taken;
    }
    private static LlmAgentContext WithQueuedSteering(LlmAgentContext context, LiveRun run) => context with
    {
        Entries = [.. context.Entries, .. run.Steering.Select(steer => new LlmAgentContextEntry(NewId(), run.Id, steer.Message))]
    };
    private static LlmAgentContext Append(LlmAgentContext context, LlmAgentContextEntry entry, bool increment = true) =>
        context with { Entries = [.. context.Entries, entry], Revision = increment ? checked(context.Revision + 1) : context.Revision };
    private static string NewId() => Guid.NewGuid().ToString("N");
    private void FenceResourceCallback(CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        lock (_sync) { if (_disposed) throw new OperationCanceledException(token); }
        token.ThrowIfCancellationRequested();
    }
    private async Task<InferenceResourceSelection> ReadAdmittedSelectionAsync(IInferenceResourceAccess access, CancellationToken token)
    {
        if (_resourceScope is { } expected)
            LlmResourcePreparation.ValidateScope(access, expected, () => FenceResourceCallback(token), token);
        InferenceResourceSelection selection = await LlmResourcePreparation.ReadSelectionAsync(access,
            () => FenceResourceCallback(token), token).ConfigureAwait(false);
        if (_resourceScope is not { } scope || selection.WorkspaceId != scope.WorkspaceId || selection.SessionId != scope.SessionId)
            throw new ArgumentException("The caller-owned resource scope changed after session admission.");
        return selection;
    }
    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, this);
    private void RequireIdle()
    {
        if (_run is not null || _segmentActive) { throw new InvalidOperationException("The session is running or paused."); }
    }
    private LiveRun RequireRun(string id) => _run is { Terminal: false } run && run.Id == id
        ? run : throw new InvalidOperationException("The turn ID is stale or terminal.");
    private void RequireRevision(long revision)
    {
        if (_context.Revision != revision) { throw new InvalidOperationException("The context revision is stale."); }
    }
    private void ValidateCalls(LlmConnection current, IReadOnlyList<LlmClientToolCall> returnedCalls)
    {
        var ids = _context.Entries.SelectMany(entry => entry.Message.ToolCalls)
            .Select(call => call.Id).ToHashSet(StringComparer.Ordinal);
        foreach (var call in returnedCalls)
        {
            if (string.IsNullOrWhiteSpace(call.Id) || !ids.Add(call.Id))
            {
                throw new InvalidOperationException("Model returned invalid or duplicate tool-call identities.");
            }
            if (call is LlmShellCall)
            {
                if (!_options.Tools.Any(tool => tool is LlmAgentShellTool) || (CapabilitiesFor(current).SupportsShellTools == InferenceSupport.Unsupported))
                    throw new NotSupportedException("The session does not declare shell tools.");
            }
            else if (call is LlmToolCall function)
            {
                // Arguments may be any string; the tool's schema check returns a bad one to the model.
                if (string.IsNullOrWhiteSpace(function.Name)) throw new InvalidOperationException("Model returned an invalid tool name.");
            }
            else throw new NotSupportedException("Unknown client tool call.");
        }
    }

    private async IAsyncEnumerable<LlmStreamEvent> StreamModelAsync(LiveRun run, LlmChatRequest originalRequest,
        LlmChatRequest request, string stepId, Dictionary<LlmStepRetryKind, int> retries,
        ChannelWriter<LlmAgentEvent> writer, Func<int> nextAttempt, [EnumeratorCancellation] CancellationToken token)
    {
        while (true)
        {
            int attempt = nextAttempt();
            ILlmAgentHooks? hooks = _callerServices?.Hooks;
            if (hooks is not null)
            {
                (bool proceed, string? reason) = await hooks.BeforeModelRequestAsync(run.Id, attempt, token).ConfigureAwait(false);
                if (!proceed) throw new ModelRequestRefusedException(reason);
            }
            bool succeeded = false;
            bool completed = false;
            bool exposed = false;
            LlmStepRetry? retry = null;
            Exception? failure = null;
            try
            {
                bool ended = false;
                await using (var stream = _stream(request, token).GetAsyncEnumerator(token))
                {
                    while (true)
                    {
                        bool next;
                        try { next = await stream.MoveNextAsync(); }
                        catch (Exception caught)
                        {
                            Exception error = Unwrapped(caught);
                            retry = token.IsCancellationRequested ? null : _retryPolicy.Decide(error, new(retries, exposed, false));
                            if (retry is null)
                            {
                                if (ReferenceEquals(error, caught)) throw;
                                ExceptionDispatchInfo.Throw(error);
                            }
                            if (exposed || retry.NewStep) throw new StepResend(retry, error);
                            failure = error;
                            run.UsageUnknown = true;
                            break;
                        }
                        if (!next)
                        {
                            ended = true;
                            break;
                        }
                        if (stream.Current is LlmChatCompletionEvent) completed = true;
                        exposed = true;
                        yield return stream.Current;
                    }
                }
                if (ended)
                {
                    succeeded = completed;
                    yield break;
                }
            }
            finally
            {
                if (hooks is not null) await hooks.AfterModelRequestAsync(run.Id, attempt, succeeded, token).ConfigureAwait(false);
            }
            int retryAttempt = retries.Values.Sum() + 2;
            CountRetry(retries, retry!);
            await writer.WriteAsync(new LlmAgentResponseRecoveryEvent(ThreadId, run.Id, stepId, NextAttempt: retryAttempt)
            {
                Delay = retry!.Delay,
                Error = failure!.Message
            }, token);
            await Task.Delay(retry.Delay, token);
            request = WithReminder(originalRequest, retry.Reminder);
        }
    }

    /// <summary>The provider's own error when resource preparation wrapped it before any resource effect: a
    /// Materialize/NotAttempted InferenceResourceOperationException whose InnerException is an LlmProviderException.
    /// Any other error is returned unchanged.</summary>
    internal static Exception Unwrapped(Exception error) => error is InferenceResourceOperationException
    {
        Failure: { Phase: InferenceResourceOperationPhase.Materialize, CommitOutcome: InferenceResourceCommitOutcome.NotAttempted },
        InnerException: LlmProviderException provider
    } ? provider : error;

    private const string HostedReplayMessage = "The model response stream was interrupted. Provider-side work may already have run. This request was not replayed because provider-hosted tools are enabled. Completed application-tool results are retained.";

    private sealed class ModelRequestRefusedException(string? reason) : Exception(reason)
    {
        internal string? Reason { get; } = reason;
    }

    private sealed class StepResend(LlmStepRetry retry, Exception failure) : Exception(failure.Message, failure)
    {
        internal LlmStepRetry Retry { get; } = retry;
    }

    private static void CountRetry(Dictionary<LlmStepRetryKind, int> retries, LlmStepRetry retry)
    {
        retries[retry.Kind] = retries.GetValueOrDefault(retry.Kind) + 1;
    }

    private static LlmChatRequest WithReminder(LlmChatRequest request, string? text) => text is null ? request
        : request with { Messages = [.. request.Messages, new LlmChatMessage("user", text)] };

    private sealed record Segment(ChannelReader<LlmAgentEvent> Reader, CancellationTokenSource Cancellation, Task Producer);

    private sealed class LiveRun(LlmAgentTurnRequest turn, string id) : IDisposable
    {
        public string Id { get; } = id;
        public LlmAgentTurnRequest Turn { get; } = turn;
        public TurnTelemetry? Telemetry { get; init; }
        public CancellationTokenSource Cancellation { get; } = new();
        public Queue<(string SteerId, LlmChatMessage Message, bool Attached, string? ContextText)> Steering { get; } = new();
        public int Iterations { get; set; }
        public int UsageCalls { get; set; }
        public LlmAgentFailureKind? LocalFailure { get; set; }
        /// <summary>The turn's first too-long refusal was compacted and the step sent again.</summary>
        public bool OverflowResent { get; set; }
        public LlmUsage? Usage { get; set; }
        public bool UsageUnknown { get; set; }
        public bool Terminal { get; set; }
        public void Dispose() => Cancellation.Dispose();
    }
}
