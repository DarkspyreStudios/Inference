using System.Diagnostics.CodeAnalysis;
using System.Runtime.ExceptionServices;
using Darkspyre.Inference.Common.Setup;
using Darkspyre.Inference.Connect.LLM.Internal;

namespace Darkspyre.Inference.Connect.LLM;

/// <summary>Resolves a session's current connection with its catalog and account-usage binding.</summary>
internal delegate Task<LlmConnection> LiveConnection(CancellationToken cancellationToken);

/// <summary>Resolves configured connections for session-oriented agent transports.</summary>
public sealed class LlmAgentProviderService : IDisposable, IAsyncDisposable
{
    private ILlmConnectionSource? _connections;
    private ILlmConnectionSource Connections => _connections ?? throw new ObjectDisposedException(nameof(LlmAgentProviderService));
    private readonly Dictionary<LlmTransport, ILlmAgentClient> _clients;
    // Attaches the connection's discovered model list, so an agent session reads each model's limits from it.
    private readonly LlmProviderService _catalogs;
    private readonly LlmAccountUsageObservations _observations;
    private readonly bool _ownsObservations;
    private readonly LlmOperationLifetime _lifetime = new();
    private readonly Lock _gate = new();
    private readonly HashSet<OwnedLlmAgentSession> _sessions = [];
    private bool _retiring;
    private TaskCompletionSource? _retirement;

    internal LlmAgentProviderService(
        ILlmConnectionSource connections,
        IEnumerable<ILlmAgentClient> clients,
        LlmProviderService catalogs,
        LlmAccountUsageObservations? observations = null)
    {
        ArgumentNullException.ThrowIfNull(connections);
        ArgumentNullException.ThrowIfNull(clients);
        ArgumentNullException.ThrowIfNull(catalogs);
        _connections = connections;
        _catalogs = catalogs;
        _observations = observations ?? new();
        _ownsObservations = observations is null;
        ILlmAgentClient[] clientArray = [.. clients];
        IGrouping<LlmTransport, ILlmAgentClient>? duplicate = clientArray
            .GroupBy(client => client.Transport)
            .FirstOrDefault(group => group.Skip(1).Any());
        if (duplicate is not null)
        {
            throw new InvalidOperationException(
                $"Multiple LLM agent clients are registered for transport {duplicate.Key}.");
        }

        _clients = clientArray.ToDictionary(client => client.Transport);
        SupportedTransports = [.. _clients.Keys.OrderBy(transport => transport)];
    }

    /// <summary>The transports that have a registered agent client, in ascending order.</summary>
    public IReadOnlyList<LlmTransport> SupportedTransports { get; }

    /// <summary>Runtime login is unavailable until an adapter implements its complete owned lifecycle.</summary>
    public ILlmAgentRuntimeAuthentication BindRuntimeAuthentication(string connectionId)
    {
        using var operation = Enter(CancellationToken.None);
        ArgumentException.ThrowIfNullOrWhiteSpace(connectionId);
        throw new NotSupportedException("No runtime authentication adapter is available.");
    }

    /// <summary>Validates an explicit draft without resolving, refreshing, launching or signing in.</summary>
    public ILlmAgentRuntimeAuthentication BindRuntimeAuthentication(LlmConnection draft, SetupConfigurationIdentity identity)
    {
        using var operation = Enter(CancellationToken.None);
        ArgumentNullException.ThrowIfNull(draft);
        ArgumentNullException.ThrowIfNull(identity);
        identity.Validate();
        _ = RuntimeAuthData.Transport(draft.Transport);
        ArgumentException.ThrowIfNullOrWhiteSpace(draft.Version);
        _ = CallerData.Path(draft.Endpoint);
        throw new NotSupportedException("No runtime authentication adapter is available.");
    }

    internal void ValidateSource(ILlmConnectionSource connections)
    {
        using var operation = Enter(CancellationToken.None);
        if (!ReferenceEquals(Connections, connections))
            throw new ArgumentException("The agent facade must borrow the same connection source.", nameof(connections));
    }

    /// <summary>Resolves the connection, starts a new agent session on the client for its transport, and returns the session owned by this service.</summary>
    public async Task<ILlmAgentSession> StartSessionAsync(
        string connectionId,
        LlmAgentSessionOptions options,
        CancellationToken cancellationToken = default)
    {
        using LlmOperationLifetime.Lease operation = Enter(cancellationToken);
        cancellationToken = operation.Token;
        options = ClientTools.Snapshot(options);
        LiveConnection live = LiveFor(connectionId);
        LlmConnection connection = await live(cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        ThrowIfOpeningCanceled(cancellationToken);
        RuntimeInputAdmission.Validate(connection);
        ILlmAgentSession session = await ClientFor(connection.Transport).StartSessionAsync(
            connectionId,
            connection,
            options,
            live,
            cancellationToken);
        return await OwnAsync(session, cancellationToken);
    }

    /// <summary>Describes the request settings of the agent client that runs <paramref name="connectionId"/>'s turns,
    /// for each named model.</summary>
    /// <param name="connectionId">The connection whose agent client describes the settings.</param>
    /// <param name="modelIds">The models to describe.</param>
    /// <param name="cancellationToken">Stops the wait; the description performs no provider work.</param>
    /// <returns>One settings list per named model, in the order given.</returns>
    public async Task<IReadOnlyDictionary<string, IReadOnlyList<LlmRequestSetting>>> DescribeRequestSettingsAsync(
        string connectionId, IReadOnlyList<string> modelIds, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(connectionId);
        ArgumentNullException.ThrowIfNull(modelIds);
        LlmConnection connection = await LlmConnectionResolver.ResolveAsync(
            Connections,
            connectionId,
            cancellationToken);
        connection = _catalogs.AttachPublishedCatalog(connectionId, connection);
        ILlmAgentClient client = ClientFor(connection.Transport);
        Dictionary<string, IReadOnlyList<LlmRequestSetting>> described = new();
        foreach (string modelId in modelIds)
        {
            cancellationToken.ThrowIfCancellationRequested();
            described[modelId] = client.DescribeRequestSettings(connection, modelId);
        }

        return described;
    }

    /// <summary>Reopens a conversation by its thread ID through the transport's resume client.</summary>
    /// <gotcha>A transport whose client does not resume refuses with
    /// <c>{transport} agent sessions cannot resume a provider thread.</c>; that conversation continues by
    /// <see cref="StartSessionAsync"/> with its history.</gotcha>
    public async Task<ILlmAgentSession> ResumeSessionAsync(
        string connectionId,
        string threadId,
        LlmAgentResumeOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        using LlmOperationLifetime.Lease operation = Enter(cancellationToken);
        cancellationToken = operation.Token;
        options = options is null ? null : ClientTools.Snapshot(options);
        LiveConnection live = LiveFor(connectionId);
        LlmConnection connection = await live(cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        ThrowIfOpeningCanceled(cancellationToken);
        RuntimeInputAdmission.Validate(connection);
        ILlmAgentSession session = await ResumeClientFor(connection.Transport).ResumeSessionAsync(
            connectionId,
            connection,
            threadId,
            live,
            options,
            cancellationToken);
        return await OwnAsync(session, cancellationToken);
    }

    /// <summary>Resolves the live record and reserves a new observation for each resolution.</summary>
    private LiveConnection LiveFor(string connectionId) => async cancellationToken =>
    {
        LlmAccountUsageObservations.Reservation reservation = _observations.Reserve(connectionId);
        LlmConnection connection = await LlmConnectionResolver.ResolveAsync(Connections, connectionId, cancellationToken);
        connection = await _catalogs.AttachCatalogAsync(connectionId, connection, cancellationToken);
        return connection with { AccountUsageObservationBinding = reservation.Bind(connection) };
    };

    private void ThrowIfOpeningCanceled(CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        try { _lifetime.ThrowIfStopping(); }
        catch (ObjectDisposedException error)
        { throw new OperationCanceledException("Agent opening was canceled by retirement.", error, token); }
    }

    private LlmOperationLifetime.Lease Enter(CancellationToken cancellationToken)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_retiring, this);
            return _lifetime.Enter(cancellationToken);
        }
    }

    [SuppressMessage("Design", "CA1031", Justification = "Canceled session opening preserves its actual cleanup failure and cancellation token.")]
    private async Task<ILlmAgentSession> OwnAsync(ILlmAgentSession session, CancellationToken cancellationToken)
    {
        var owned = new OwnedLlmAgentSession(session, Forget);
        lock (_gate)
        {
            _sessions.Add(owned);
            if (!_retiring && !cancellationToken.IsCancellationRequested)
            {
                return owned;
            }
        }
        try { await owned.DisposeAsync().ConfigureAwait(false); }
        catch (Exception error)
        { throw new OperationCanceledException("Agent opening was canceled during session cleanup.", error, cancellationToken); }
        cancellationToken.ThrowIfCancellationRequested();
        throw new ObjectDisposedException(nameof(LlmAgentProviderService));
    }

    private void Forget(OwnedLlmAgentSession session)
    {
        lock (_gate) { _sessions.Remove(session); }
    }

    /// <summary>Cancels and drains session creation and retires all returned sessions. Supplied dependencies remain borrowed.</summary>
    public ValueTask DisposeAsync()
    {
        TaskCompletionSource completion;
        OwnedLlmAgentSession[] sessions;
        lock (_gate)
        {
            if (_retirement is not null) return new(_retirement.Task);
            _retiring = true;
            _retirement = completion = new(TaskCreationOptions.RunContinuationsAsynchronously);
            sessions = [.. _sessions];
        }
        _ = RetireAsync(sessions, completion);
        return new(completion.Task);
    }

    [SuppressMessage("Design", "CA1031", Justification = "The shared retirement completion preserves adapter failures for every disposal caller.")]
    private async Task RetireAsync(OwnedLlmAgentSession[] sessions, TaskCompletionSource completion)
    {
        try
        {
            Task openings = _lifetime.RetireAsync();
            Task retiredSessions = Task.WhenAll(sessions.Select(session => session.DisposeAsync().AsTask()));
            Task initial = Task.WhenAll(openings, retiredSessions);
            await initial.ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing);
            // Openings can return a refused cleanup owner after the initial snapshot.
            lock (_gate) { sessions = [.. _sessions]; }
            Task retirement = Task.WhenAll(initial, Task.WhenAll(sessions.Select(session => session.DisposeAsync().AsTask())));
            try { await retirement.ConfigureAwait(false); }
            catch
            {
                if (retirement.Exception is { InnerExceptions.Count: > 1 } failures)
                {
                    Exception[] distinct = failures.Flatten().InnerExceptions
                        .Distinct<Exception>(ReferenceEqualityComparer.Instance).ToArray();
                    if (distinct.Length == 1) ExceptionDispatchInfo.Throw(distinct[0]);
                    throw new AggregateException(distinct);
                }
                throw;
            }
            finally
            {
                _clients.Clear();
                _connections = null;
                if (_ownsObservations) { _observations.Dispose(); }
            }
            completion.TrySetResult();
        }
        catch (Exception error) { completion.TrySetException(error); }
    }

    /// <summary>Synchronously retires the facade. Use asynchronous disposal while sessions or provider work are active.</summary>
    public void Dispose() => DisposeAsync().AsTask().GetAwaiter().GetResult();

    private ILlmAgentClient ClientFor(LlmTransport transport) =>
        _clients.TryGetValue(transport, out ILlmAgentClient? client)
            ? client
            : throw new NotSupportedException(
                $"No LLM agent client is registered for transport {transport}.");

    private ILlmAgentResumeClient ResumeClientFor(LlmTransport transport) =>
        ClientFor(transport) as ILlmAgentResumeClient
            ?? throw new NotSupportedException($"{transport} agent sessions cannot resume a provider thread.");
}
