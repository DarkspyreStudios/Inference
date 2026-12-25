using Darkspyre.Inference.Common;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using Darkspyre.Inference.Common.LLM;
using Darkspyre.Inference.Connect.LLM.Internal;
using Darkspyre.Inference.Connect.LLM.Providers;

namespace Darkspyre.Inference.Connect.LLM;

/// <summary>
/// Resolves one configured connection and dispatches to exactly one matching transport. It never
/// retries against, or falls back to, another provider.
/// </summary>
public sealed partial class LlmProviderService : ILlmTextTokenizer, IDisposable, IAsyncDisposable
{
    private ILlmConnectionSource? _connections;
    private ILlmConnectionSource Connections => _connections ?? throw new ObjectDisposedException(nameof(LlmProviderService));
    private readonly Dictionary<LlmTransport, ILlmClient> _clients;
    private readonly Dictionary<LlmTransport, ILlmAccountUsageClient> _accountUsageClients;
    private readonly Dictionary<LlmTransport, ILlmAuthenticator> _authenticators;
    // AWS Bedrock, Google Vertex AI and Azure OpenAI use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
    // .LLM.Vertex and .LLM.Azure, outside the solution). It moves into their own libraries when they return to the build.
    private readonly Dictionary<LlmTransport, ILlmSetupEnvironment> _setupEnvironments;
    private readonly LlmModelListCache _modelLists;
    private readonly bool _ownsModelLists;
    private readonly string _modelListViewId;
    private readonly LlmAccountUsageObservations _observations;
    private readonly bool _ownsObservations;
    private LlmConnectionAccess? _connectionAccess;
    private LlmConnectionAccess ConnectionAccess => _connectionAccess ?? throw new ObjectDisposedException(nameof(LlmProviderService));
    private readonly bool _ownsConnectionAccess;
    private readonly LlmOperationLifetime _lifetime = new();
    private readonly Lock _disposeGate = new();
    private Task? _disposal;
    private readonly GeminiCacheBindings _cacheBindings = new();
    private readonly LlmCleanupOutcomes _cleanupOutcomes = new();

    internal LlmProviderService(
        ILlmConnectionSource connections,
        IEnumerable<ILlmClient> clients)
        : this(connections, clients, [])
    {
    }

    internal LlmProviderService(
        ILlmConnectionSource connections,
        IEnumerable<ILlmClient> clients,
        IEnumerable<ILlmAuthenticator> authenticators,
        // AWS Bedrock, Google Vertex AI and Azure OpenAI use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
        // .LLM.Vertex and .LLM.Azure, outside the solution). It moves into their own libraries when they return to the build.
        IEnumerable<ILlmSetupEnvironment>? setupEnvironments = null,
        LlmModelListCache? modelLists = null,
        LlmAccountUsageObservations? observations = null,
        LlmConnectionAccess? connectionAccess = null, string modelListViewId = "committed")
        : this(connections, clients, authenticators, setupEnvironments, modelLists, observations, connectionAccess, null, modelListViewId)
    {
    }

    internal LlmProviderService(ILlmConnectionSource connections, IEnumerable<ILlmClient> clients,
        IEnumerable<ILlmAuthenticator> authenticators, Action admission, LlmModelListCache? modelLists = null,
        string modelListViewId = "committed")
        : this(connections, clients, authenticators, null, modelLists, null, null, admission, modelListViewId)
    {
    }

    private LlmProviderService(ILlmConnectionSource connections, IEnumerable<ILlmClient> clients,
        // AWS Bedrock, Google Vertex AI and Azure OpenAI use setupEnvironments; they are out of the build
        // (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock, .LLM.Vertex and .LLM.Azure, outside the solution). It
        // moves into their own libraries when they return to the build.
        IEnumerable<ILlmAuthenticator> authenticators, IEnumerable<ILlmSetupEnvironment>? setupEnvironments,
        LlmModelListCache? modelLists, LlmAccountUsageObservations? observations,
        LlmConnectionAccess? connectionAccess, Action? admission, string modelListViewId)
    {
        ArgumentNullException.ThrowIfNull(connections);
        ArgumentNullException.ThrowIfNull(clients);
        ArgumentNullException.ThrowIfNull(authenticators);
        if (connectionAccess is not null && !connectionAccess.UsesSource(connections))
            throw new ArgumentException("Credential access must use the facade's connection source.", nameof(connectionAccess));

        _connections = connections;
        // A service built without the application's shared cache keeps its own lists.
        _modelLists = modelLists ?? new LlmModelListCache();
        _ownsModelLists = modelLists is null;
        _modelListViewId = modelListViewId;
        _observations = observations ?? new();
        _ownsObservations = observations is null;
        ILlmClient[] clientArray = [.. clients];
        IGrouping<LlmTransport, ILlmClient>? duplicate = clientArray
            .GroupBy(client => LlmConstructionAdmission.Read(admission, () => client.Transport))
            .FirstOrDefault(group => group.Skip(1).Any());
        if (duplicate is not null)
        {
            throw new InvalidOperationException(
                $"Multiple LLM clients are registered for transport {duplicate.Key}.");
        }
        ILlmClient? inconsistent = clientArray.FirstOrDefault(
            client => LlmConstructionAdmission.Read(admission, () => client.ProviderDefinition).Transport
                != LlmConstructionAdmission.Read(admission, () => client.Transport));
        if (inconsistent is not null)
        {
            throw new InvalidOperationException(
                $"Provider definition '{LlmConstructionAdmission.Read(admission, () => inconsistent.ProviderDefinition).Id}' does not match transport {LlmConstructionAdmission.Read(admission, () => inconsistent.Transport)}.");
        }
        IGrouping<string, ILlmClient>? duplicateProvider = clientArray
            .GroupBy(client => LlmConstructionAdmission.Read(admission, () => client.ProviderDefinition).Id, StringComparer.Ordinal)
            .FirstOrDefault(group => group.Skip(1).Any());
        if (duplicateProvider is not null)
        {
            throw new InvalidOperationException(
                $"Multiple LLM clients are registered for provider '{duplicateProvider.Key}'.");
        }

        _clients = clientArray.ToDictionary(client => LlmConstructionAdmission.Read(admission, () => client.Transport));
        _accountUsageClients = clientArray
            .OfType<ILlmAccountUsageClient>()
            .ToDictionary(client => LlmConstructionAdmission.Read(admission, () => client.Transport));
        ILlmAuthenticator[] authenticatorArray = [.. authenticators];
        _authenticators = authenticatorArray.ToDictionary(authenticator => LlmConstructionAdmission.Read(admission, () => authenticator.Transport));
        _connectionAccess = connectionAccess ?? new LlmConnectionAccess(connections, authenticatorArray, clientArray, admission);
        _ownsConnectionAccess = connectionAccess is null;
        _setupEnvironments = (setupEnvironments ?? []).ToDictionary(environment => LlmConstructionAdmission.Read(admission, () => environment.Transport));
        SupportedTransports = [.. _clients.Keys.OrderBy(transport => transport)];
        SupportedProviders =
        [
            .. clientArray
                .Select(client => LlmConstructionAdmission.Read(admission, () => client.ProviderDefinition))
                .OrderBy(provider => provider.DisplayOrder)
                .ThenBy(provider => provider.DisplayName, StringComparer.Ordinal)
        ];
    }

    /// <summary>The transports of the registered provider adapters.</summary>
    public IReadOnlyList<LlmTransport> SupportedTransports { get; }

    /// <summary>Canonical provider metadata and guided setup supplied by registered adapters.</summary>
    public IReadOnlyList<LlmProviderDefinition> SupportedProviders { get; }

    /// <summary>The guided setup definition of each supported provider, in provider order.</summary>
    public IReadOnlyList<Common.Setup.InferenceSetupDefinition> SetupDefinitions =>
        SupportedProviders.Select(provider => provider.SetupDefinition).ToArray();

    /// <summary>Creates connection setup for the explicitly requested text-generation or embedding task.</summary>
    /// <param name="target">The host-owned save target.</param>
    /// <param name="task">TextGeneration or Embedding; never inferred from provider or model names.</param>
    /// <param name="embeddingClients">Borrowed adapters used only by embedding tests. Null supplies none.</param>
    /// <param name="agents">The optional text-agent setup dependency, from the same connection source.</param>
    /// <gotcha>Embedding setup must supply an adapter for the selected transport. Purpose affects the draft only,
    /// not its saved connection shape. Disposing the manager does not dispose supplied clients.</gotcha>
    public LlmSettingsManager CreateSettingsManager(Common.Setup.ISetupCommitTarget<LlmSetupChanges> target,
        InferenceTask task, IEnumerable<ILlmEmbeddingClient>? embeddingClients = null, LlmAgentProviderService? agents = null)
    {
        using var operation = _lifetime.Enter(CancellationToken.None);
        agents?.ValidateSource(Connections);
        return new(_clients, _authenticators.Values, _setupEnvironments, target, task, embeddingClients ?? [], _modelLists, agents);
    }

    /// <summary>
    /// Binds the portable inference contract to one explicitly selected Connect connection. The
    /// returned adapter carries opaque continuation state unchanged and omits provider diagnostics.
    /// </summary>
    internal ILlmInference Bind(string connectionId)
    {
        _lifetime.ThrowIfStopping();
        ArgumentException.ThrowIfNullOrWhiteSpace(connectionId);
        return new ConnectLlmInference(this, connectionId);
    }

    /// <summary>Validates an explicit connection without refreshing credentials or invoking a provider. No provider in the build implements this; it is a forward seam until a provider that implements it returns to the build.</summary>
    public async Task<ILlmContextCacheClient> BindContextCacheAsync(
        string connectionId, CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        LlmConnection connection = await ResolveConnectionAsync(connectionId, operation.Token)
            .ConfigureAwait(false);
        ThrowIfOperationCanceled(operation.Token);
        connection = EmbeddingRequestData.Snapshot(connection);
        ILlmClient client = ClientFor(connection.Transport);
        ThrowIfOperationCanceled(operation.Token);
        if (client is not ILlmContextCacheAdapter cache) throw new NotSupportedException("No explicit context cache adapter is implemented.");
        cache.ValidateCacheConnection(connection);
        ThrowIfOperationCanceled(operation.Token);
        return new BoundContextCache(this, connectionId);
    }

    private static LlmProviderCapabilities FileCapabilities(LlmProviderCapabilities capabilities) =>
        capabilities with { Files = new() };

    /// <summary>Whether the connection has a usable credential, or for a provider that signs in outside Connect, whether that sign-in is active.</summary>
    public async Task<bool> IsAuthenticatedAsync(
        string connectionId,
        CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        cancellationToken = operation.Token;
        LlmConnection? connection = await Connections.GetConnectionAsync(connectionId, cancellationToken);
        ThrowIfOperationCanceled(cancellationToken);
        if (connection is not null) RuntimeInputAdmission.Validate(connection);
        LlmCredential? credential = LlmCredential.Parse(connection?.Credential);
        if (connection is not null
            && _clients.TryGetValue(connection.Transport, out ILlmClient? client)
            && client is IExternalLlmAuthenticationProbe externalProbe)
        {
            return await externalProbe.CheckAuthenticationAsync(connection, cancellationToken) == ExternalAuthenticationState.SignedIn;
        }

        return credential is not null
            && (!string.IsNullOrWhiteSpace(credential.ApiKey)
                || !string.IsNullOrWhiteSpace(credential.OAuth?.AccessToken)
                || credential.Aws is not null
                || credential.SecretHeaders.Count > 0);
    }

    /// <summary>
    /// Whether a provider that signs in outside Connect has its tool and an active sign-in. Throws
    /// <see cref="NotSupportedException"/> for a transport that signs in through Connect.
    /// </summary>
    internal async Task<ExternalAuthenticationState> CheckAuthenticationAsync(string connectionId, CancellationToken cancellationToken)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        cancellationToken = operation.Token;
        LlmConnection connection = await ResolveConnectionAsync(connectionId, cancellationToken).ConfigureAwait(false);
        return ClientFor(connection.Transport) is IExternalLlmAuthenticationProbe probe
            ? await probe.CheckAuthenticationAsync(connection, cancellationToken).ConfigureAwait(false)
            : throw new NotSupportedException($"{connection.Transport} signs in through Connect, not an external tool.");
    }

    /// <summary>Saves an API key as the connection's credential. Throws when the connection's version is not <paramref name="expectedVersion"/>.</summary>
    public async Task SetApiKeyAsync(
        string connectionId,
        string apiKey,
        string expectedVersion,
        CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        cancellationToken = operation.Token;
        if (string.IsNullOrWhiteSpace(apiKey))
        {
            throw new ArgumentException("An API key is required.", nameof(apiKey));
        }

        LlmConnection connection = await RequireExpectedVersionAsync(
            connectionId,
            expectedVersion,
            cancellationToken);
        // Azure OpenAI uses this; Azure OpenAI is out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Azure,
        // outside the solution). It moves into that provider's own library when the provider returns to the build.
        if (connection.Transport is LlmTransport.AzureOpenAiResponses or LlmTransport.AzureOpenAiChat
            && connection.Azure is { AuthenticationMode: not LlmAzureAuthenticationMode.ApiKey })
            throw new NotSupportedException("The selected Azure authentication mode does not accept an API key.");
        await Connections.SaveCredentialAsync(
            connectionId,
            new LlmCredential { ApiKey = apiKey }.Serialize(),
            connection.Version,
            cancellationToken);
    }

    /// <summary>Starts a device-code sign-in for the transport and returns the code the person enters.</summary>
    /// <exception cref="NotSupportedException">No device login is registered for <paramref name="transport"/>.</exception>
    public async Task<LlmDeviceCode> StartDeviceLoginAsync(
        LlmTransport transport,
        CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        return await DeviceLogin(transport).StartAsync(operation.Token).ConfigureAwait(false);
    }

    /// <summary>Polls a device-code sign-in once and saves the resulting credential on the connection.</summary>
    /// <exception cref="LlmAuthPendingException">The person has not approved the code yet. Nothing is saved.</exception>
    /// <exception cref="NotSupportedException">No device login is registered for <paramref name="transport"/>.</exception>
    public async Task CompleteDeviceLoginAsync(
        LlmTransport transport,
        string connectionId,
        string deviceAuthId,
        string userCode,
        string expectedVersion,
        CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        cancellationToken = operation.Token;
        LlmConnection connection = await RequireExpectedVersionAsync(
            connectionId,
            expectedVersion,
            cancellationToken);
        LlmCredential credential = await DeviceLogin(transport).CompleteAsync(
            deviceAuthId,
            userCode,
            cancellationToken);
        ThrowIfOperationCanceled(cancellationToken);
        RuntimeInputAdmission.ValidateCredential(connection.Transport, credential);
        await Connections.SaveCredentialAsync(
            connectionId,
            credential.Serialize(),
            connection.Version,
            cancellationToken);
    }

    /// <summary>Starts the browser sign-in registered for <paramref name="transport"/>.</summary>
    /// <exception cref="NotSupportedException">No browser login is registered for the transport.</exception>
    internal Task<LlmAuthorizationSession> StartBrowserLoginAsync(LlmTransport transport, CancellationToken cancellationToken)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        return Task.FromResult(BrowserLogin(transport).Start());
    }

    /// <summary>Completes a browser sign-in from the pasted code and saves the credential on the connection, at
    /// <paramref name="expectedVersion"/>. The login is the one registered for the connection's own transport.</summary>
    internal async Task CompleteBrowserLoginAsync(string connectionId, LlmAuthorizationSession session, string pastedCode,
        string expectedVersion, CancellationToken cancellationToken)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        cancellationToken = operation.Token;
        LlmRedirectResult redirect = LlmRedirectResult.ParsePastedCode(pastedCode);
        LlmConnection connection = await RequireExpectedVersionAsync(
            connectionId,
            expectedVersion,
            cancellationToken);
        LlmCredential credential = await BrowserLogin(connection.Transport).CompleteAsync(
            session,
            redirect.Code,
            redirect.State,
            cancellationToken);
        ThrowIfOperationCanceled(cancellationToken);
        RuntimeInputAdmission.ValidateCredential(connection.Transport, credential);
        await Connections.SaveCredentialAsync(
            connectionId,
            credential.Serialize(),
            connection.Version,
            cancellationToken);
    }

    // AWS Bedrock uses this; AWS Bedrock is out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
    // outside the solution). It moves into that provider's own library when the provider returns to the build.
    /// <summary>Saves AWS credentials as a Bedrock connection's credential.</summary>
    public async Task SetBedrockCredentialsAsync(
        string connectionId,
        LlmAwsCredentials aws,
        string expectedVersion,
        CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        cancellationToken = operation.Token;
        ArgumentNullException.ThrowIfNull(aws);
        LlmConnection connection = await RequireExpectedVersionAsync(
            connectionId,
            expectedVersion,
            cancellationToken);
        await Connections.SaveCredentialAsync(
            connectionId,
            new LlmCredential { Aws = aws }.Serialize(),
            connection.Version,
            cancellationToken);
    }

    /// <summary>
    /// Runs the interactive sign-in the connection's provider declares: a device-code sign-in, or a check that its
    /// command-line tool is signed in. The connection version is captured before authentication starts, so a delayed
    /// result cannot overwrite a connection that the host changed or replaced while the user was signing in.
    /// </summary>
    public async Task SignInAsync(
        string connectionId,
        ILlmAuthPrompt prompt,
        CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        cancellationToken = operation.Token;
        ArgumentNullException.ThrowIfNull(prompt);
        LlmConnection connection = await ResolveConnectionAsync(
            connectionId,
            cancellationToken);
        ILlmClient client = ClientFor(connection.Transport);
        LlmProviderDefinition definition = client.ProviderDefinition;
        if (definition.SignIn is { Flow: LlmProviderSignInFlow.DeviceCode })
        {
            ILlmDeviceLogin login = DeviceLogin(connection.Transport);
            LlmDeviceCode code = await login.StartAsync(cancellationToken);
            await prompt.ShowDeviceCodeAsync(code, cancellationToken);
            LlmCredential deviceCredential = await PollDeviceLoginAsync(login, code, cancellationToken);
            ThrowIfOperationCanceled(cancellationToken);
            RuntimeInputAdmission.ValidateCredential(connection.Transport, deviceCredential);
            await Connections.SaveCredentialAsync(
                connectionId,
                deviceCredential.Serialize(),
                connection.Version,
                cancellationToken);
        }
        else if (definition.AuthenticationCheck == LlmProviderAuthenticationCheck.ExternalTool)
        {
            if (client is not IExternalLlmAuthenticationProbe probe)
            {
                throw new InvalidOperationException(
                    $"{definition.DisplayName} cannot report whether its command-line tool is signed in.");
            }
            if (await probe.CheckAuthenticationAsync(connection, cancellationToken) != ExternalAuthenticationState.SignedIn)
            {
                throw new InvalidOperationException(
                    $"{definition.DisplayName} is not signed in. {definition.SetupSteps[0].Troubleshooting}");
            }
        }
        else
        {
            throw new NotSupportedException(
                $"{connection.Transport} does not use interactive sign-in; use SetApiKeyAsync.");
        }
    }

    internal IAsyncEnumerable<LlmStreamEvent> StreamAsync(
        string connectionId,
        LlmChatRequest request,
        CancellationToken cancellationToken = default) =>
        StreamCoreAsync(connectionId, request, expectedScope: null, cancellationToken);

    internal IAsyncEnumerable<LlmStreamEvent> StreamAgentAsync(
        string connectionId, LlmChatRequest request, string expectedScope, CancellationToken cancellationToken) =>
        StreamCoreAsync(connectionId, request, expectedScope, cancellationToken);

    private IAsyncEnumerable<LlmStreamEvent> StreamCoreAsync(
        string connectionId, LlmChatRequest request, string? expectedScope,
        CancellationToken cancellationToken) =>
        _lifetime.StreamAsync(token => ProduceStreamAsync(connectionId, request, expectedScope, token), cancellationToken);

    [SuppressMessage("Usage", "CA2219", Justification = "Iterator disposal executes finally; provider or projection failure must survive independently refused enumeration cleanup.")]
    private async IAsyncEnumerable<LlmStreamEvent> ProduceStreamAsync(
        string connectionId, LlmChatRequest request, string? expectedScope,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        request = ClientTools.Snapshot(request with { HostedTools = HostedTools.Snapshot(request.HostedTools) });
        LlmAccountUsageObservations.Reservation observationReservation = _observations.Reserve(connectionId);
        long cacheSequence = _cacheBindings.BeginOperation();
        LlmConnection connection = await ResolveConnectionAsync(
            connectionId,
            cancellationToken);
        ThrowIfOperationCanceled(cancellationToken);
        ILlmClient client = ClientFor(connection.Transport);
        string? resolvedCredential = connection.Credential;
        connection = WithContextCache(EmbeddingRequestData.Snapshot(connection), client);
        if (request.ExplicitCache is not null)
            ExplicitCaches.Validate(request, (client.GetCapabilities(connection, request.ModelId).SupportsExplicitCache != InferenceSupport.Unsupported));
        ThrowIfOperationCanceled(cancellationToken);
        (connection, request) = await AdmitContextCacheAsync(connectionId, connection, client, request, cacheSequence, cancellationToken).ConfigureAwait(false);
        if (client is not IStreamingCredentialRefreshPolicy refreshPolicy
            || refreshPolicy.RequiresFreshOAuthCredentialForStreaming(connection))
        {
            connection = await RefreshConnectionAsync(
                connectionId,
                connection,
                client,
                cancellationToken);
        }
        LlmAccountUsageObservations.Binding? observationBinding;
        if (connection.Credential == resolvedCredential)
        {
            observationBinding = observationReservation.Bind(connection);
        }
        else
        {
            observationReservation = _observations.Reserve(connectionId);
            LlmConnection? persisted = null;
            try
            {
                persisted = await Connections.GetConnectionAsync(connectionId, cancellationToken);
            }
            catch (Exception error) when (error is not OperationCanceledException)
            {
                // Failed observation confirmation drops evidence, not an otherwise valid generation.
                cancellationToken.ThrowIfCancellationRequested();
            }
            cancellationToken.ThrowIfCancellationRequested();
            observationBinding = persisted is not null && !string.IsNullOrWhiteSpace(persisted.Version)
                && persisted.Transport == connection.Transport && persisted.Credential == connection.Credential
                && ProviderContinuationStateCodec.Scope(persisted) == ProviderContinuationStateCodec.Scope(connection)
                ? observationReservation.Bind(persisted) : null;
        }
        // The adapter names the connection in its logs through the binding; the service alone records chat observations.
        connection = connection with { AccountUsageObservationBinding = observationBinding };
        // The Gemini API, OpenAI-compatible Chat and Google Vertex AI use this; they are out of the build
        // (Providers/GeminiApiLlmClient*.cs and ChatCompletionsLlmClientBase.cs, under Compile Remove;
        // Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Vertex, outside the solution). It moves into their own libraries
        // when they return to the build.
        if (client is ILlmConnectionPreparation preparation)
        {
            connection = await preparation.PrepareAsync(connection, cancellationToken).ConfigureAwait(false);
        }
        if (expectedScope is not null && ProviderContinuationStateCodec.Scope(connection) != expectedScope)
        {
            throw new LlmProviderException("The agent connection/account changed. Open a new session explicitly.", connection.Transport);
        }
        if (expectedScope is not null)
        {
            var capabilities = client.GetCapabilities(connection, request.ModelId);
            if ((capabilities.SupportsAgentSessions == InferenceSupport.Unsupported) || (request.Tools.Count > 0 && (capabilities.SupportsAgentToolUse == InferenceSupport.Unsupported)))
            {
                throw new LlmProviderException("The connection now disables the requested agent operation.", connection.Transport);
            }
        }
        (request, int omitted) = ContinuationStateProjection.Project(request, connection, client);
        connection = await AttachCatalogCoreAsync(connectionId, connection, client, cancellationToken);
        HostedTools.Validate(request, client.GetCapabilities(connection, request.ModelId));
        ThrowIfOperationCanceled(cancellationToken);
        // The catalog is attached first: it can narrow what the model accepts, such as its reasoning levels.
        request = LlmCapabilityOverrideLookup.WithModelDefaults(request, connection);
        request = LlmRequestNormalizer.Normalize(connection, request, client.GetCapabilities(connection, request.ModelId));
        ModelListScope modelListScope = ModelListScopeFor(connection);
        IAsyncEnumerable<LlmStreamEvent> stream = client.StreamAsync(connection, request, cancellationToken);
        IAsyncEnumerator<LlmStreamEvent> enumerator = stream.GetAsyncEnumerator(cancellationToken);
        bool exposed = false;
        Exception? operationFailure = null;
        try
        {
            while (true)
            {
                LlmStreamEvent projected;
                try
                {
                    if (!await enumerator.MoveNextAsync().ConfigureAwait(false)) break;
                    LlmStreamEvent streamEvent = enumerator.Current;
                    ThrowIfOperationCanceled(cancellationToken);
                    connection.CacheAdmission?.Check(connection, request.ExplicitCache);
                    if (streamEvent is AccountUsageObservedEvent observed)
                    { observationBinding?.Record(observed.Snapshot); continue; }
                    if (streamEvent is ModelListVersionObservedEvent version)
                    { _modelLists.ObserveVersion(connectionId, modelListScope, version.Version); continue; }
                    projected = streamEvent is LlmChatCompletionEvent completion
                        ? new LlmChatCompletionEvent(SanitizeDiagnostics(completion.Result, connection) with
                        {
                            OmittedContinuationStateCount = checked(omitted + completion.Result.OmittedContinuationStateCount)
                        })
                        : streamEvent;
                }
                catch (InferenceException error) when (!exposed && client is ILlmUnauthorizedRenewal
                    && error is
                    {
                        Code: InferenceFailureCode.AuthenticationRequired,
                        InnerException: LlmProviderException { StatusCode: System.Net.HttpStatusCode.Unauthorized }
                    })
                {
                    try { await ConnectionAccess.RenewRejectedAsync(connectionId, connection, cancellationToken).ConfigureAwait(false); }
                    catch (Exception renewalFailure) { operationFailure = renewalFailure; throw; }
                    operationFailure = error;
                    throw;
                }
                catch (Exception error) { operationFailure = error; throw; }
                exposed = true;
                yield return projected;
            }
            try
            {
                ThrowIfOperationCanceled(cancellationToken);
                connection.CacheAdmission?.Check(connection, request.ExplicitCache);
            }
            catch (Exception error) { operationFailure = error; throw; }
        }
        finally
        {
            try { await enumerator.DisposeAsync().ConfigureAwait(false); }
            catch (Exception cleanup)
            {
                Exception refused = LlmResourcePreparation.AsCleanupFailure(cleanup, refusedOwner: enumerator);
                _cleanupOutcomes.Record(refused);
                if (operationFailure is not null && !ReferenceEquals(operationFailure, cleanup))
                    throw new AggregateException(operationFailure, refused);
                ExceptionDispatchInfo.Throw(refused);
            }
        }
    }

    /// <summary>Tokenizes only the supplied plain text. No request projection, catalog, usage or estimate is substituted. No provider in the build implements this; it is a forward seam until a provider that implements it returns to the build.</summary>
    public async Task<LlmTokenization> TokenizeAsync(string connectionId, string modelId, string text,
        CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        cancellationToken = operation.Token;
        ArgumentException.ThrowIfNullOrWhiteSpace(connectionId);
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);
        ArgumentNullException.ThrowIfNull(text);
        LlmConnection connection = await ResolveConnectionAsync(connectionId, cancellationToken);
        ThrowIfOperationCanceled(cancellationToken);
        ILlmClient client = ClientFor(connection.Transport);
        if (client is not ILlmTextTokenizerClient tokenizer)
            throw new NotSupportedException("This route does not implement plain-text tokenization.");
        connection = await RefreshConnectionAsync(connectionId, connection, client, cancellationToken);
        ThrowIfOperationCanceled(cancellationToken);
        LlmTokenization result;
        try { result = await tokenizer.TokenizeAsync(connection, modelId, text, cancellationToken).ConfigureAwait(false); }
        catch (Exception error) when (cancellationToken.IsCancellationRequested)
        { throw new OperationCanceledException("The operation was canceled.", error, cancellationToken); }
        ThrowIfOperationCanceled(cancellationToken);
        return result;
    }

    internal async Task<LlmChatResult> CompleteAsync(
        string connectionId,
        LlmChatRequest request,
        CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        cancellationToken = operation.Token;
        LlmChatResult? result = null;
        await foreach (LlmStreamEvent streamEvent in StreamAsync(
                           connectionId,
                           request,
                           cancellationToken))
        {
            if (streamEvent is not LlmChatCompletionEvent completion)
            {
                continue;
            }

            if (result is not null)
            {
                throw new InvalidOperationException("The LLM transport emitted more than one completion event.");
            }

            result = completion.Result;
        }

        return result ?? throw new InvalidOperationException(
            "The LLM transport ended without emitting a completion event.");
    }

    /// <summary>
    /// The connection's models. A list is kept until its exact version/scope changes or
    /// <see cref="RefreshModelsAsync"/> replaces it, so repeated calls do not ask the provider again.
    /// </summary>
    public async Task<IReadOnlyList<LlmModel>> ListModelsAsync(
        string connectionId,
        CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        cancellationToken = operation.Token;
        LlmConnection connection = await ResolveFreshConnectionAsync(connectionId, cancellationToken);
        ILlmClient client = ClientFor(connection.Transport);
        // The Gemini API, OpenAI-compatible Chat and Google Vertex AI use this; they are out of the build
        // (Providers/GeminiApiLlmClient*.cs and ChatCompletionsLlmClientBase.cs, under Compile Remove;
        // Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Vertex, outside the solution). It moves into their own libraries
        // when they return to the build.
        if (client is ILlmConnectionPreparation preparation)
        {
            connection = await preparation.PrepareAsync(connection, cancellationToken).ConfigureAwait(false);
        }
        ThrowIfOperationCanceled(cancellationToken);
        LlmModelListing listing = await _modelLists.GetAsync(connectionId, ModelListScopeFor(connection),
            client, connection, ModelCatalogFamily.Chat, cancellationToken);
        ThrowIfOperationCanceled(cancellationToken);
        return listing.Models;
    }

    /// <summary>Asks the provider for the connection's models again and keeps the new list.</summary>
    /// <gotcha>Each demand dispatches its own read after prior production finishes. Cancellation stops the caller's
    /// wait. In the committed view a dispatched read remains owned by the shared cache through completion; in a
    /// private view, such as a settings object's, the read is cancelled when its last waiting caller cancels.</gotcha>
    public async Task<IReadOnlyList<LlmModel>> RefreshModelsAsync(
        string connectionId,
        CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        cancellationToken = operation.Token;
        LlmConnection connection = await ResolveFreshConnectionAsync(connectionId, cancellationToken);
        ILlmClient client = ClientFor(connection.Transport);
        // The Gemini API, OpenAI-compatible Chat and Google Vertex AI use this; they are out of the build
        // (Providers/GeminiApiLlmClient*.cs and ChatCompletionsLlmClientBase.cs, under Compile Remove;
        // Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Vertex, outside the solution). It moves into their own libraries
        // when they return to the build.
        if (client is ILlmConnectionPreparation preparation)
        {
            connection = await preparation.PrepareAsync(connection, cancellationToken).ConfigureAwait(false);
        }
        ThrowIfOperationCanceled(cancellationToken);
        LlmModelListing listing = await _modelLists.RefreshAsync(connectionId, ModelListScopeFor(connection),
            client, connection, ModelCatalogFamily.Chat, cancellationToken);
        ThrowIfOperationCanceled(cancellationToken);
        return listing.Models;
    }

    /// <summary>Releases this admitted caller's reservation through the selected adapter.</summary>
    /// <gotcha>Requires an explicitly reservation-capable listing and a private caller bound by the host;
    /// it never unloads the model, changes pins or releases another caller.</gotcha>
    public async Task<LlmModelReleaseResult> ReleaseModelAsync(string connectionId, string modelId,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);
        using var operation = _lifetime.Enter(cancellationToken);
        LlmConnection connection = await ResolveFreshConnectionAsync(connectionId, operation.Token).ConfigureAwait(false);
        ILlmClient client = ClientFor(connection.Transport);
        LlmModelListing listing = await _modelLists.GetAsync(connectionId, ModelListScopeFor(connection),
            client, connection, ModelCatalogFamily.Chat, operation.Token).ConfigureAwait(false);
        if (!listing.SupportsReservations || client is not ILlmModelReservationClient reservations)
            throw new NotSupportedException("This connection does not support named model reservations.");
        if (connection.ModelOwner is null)
            throw new InvalidOperationException("Release requires the calling session's private owner claim.");
        LlmModelReleaseResult result = await reservations.ReleaseModelAsync(
            connection with { SupportsModelReservations = true }, modelId, operation.Token).ConfigureAwait(false);
        ThrowIfOperationCanceled(operation.Token);
        _modelLists.Invalidate(connectionId);
        return result;
    }

    /// <summary>Reads passive quota evidence without a provider call, or null when none is observed for this identity.</summary>
    public async Task<LlmAccountUsageSnapshot?> GetObservedAccountUsageAsync(
        string connectionId, CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        LlmAccountUsageObservations.Reservation reservation = _observations.Reserve(connectionId);
        LlmConnection connection = await ResolveConnectionAsync(connectionId, operation.Token);
        ThrowIfOperationCanceled(operation.Token);
        LlmAccountUsageSnapshot? snapshot = reservation.Get(connection);
        ThrowIfOperationCanceled(operation.Token);
        return snapshot;
    }

    /// <summary>
    /// Reads the connection's current account usage: from the provider when its adapter reads account usage, otherwise
    /// the quota windows the connection's own responses reported, as <see cref="GetObservedAccountUsageAsync"/> returns
    /// them. Throws <see cref="NotSupportedException"/> when the connection does not expose account usage.
    /// </summary>
    /// <gotcha>A connection whose adapter has no account-usage read, such as the Claude CLI, throws
    /// <see cref="LlmProviderException"/> with provider code <c>account_usage_not_observed</c> until one of its turns
    /// has reported a quota.</gotcha>
    public async Task<LlmAccountUsageSnapshot> GetAccountUsageAsync(
        string connectionId,
        CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        cancellationToken = operation.Token;
        LlmAccountUsageObservations.Reservation reservation = _observations.Reserve(connectionId);
        LlmConnection connection = await ResolveConnectionAsync(
            connectionId,
            cancellationToken);
        ILlmClient client = ClientFor(connection.Transport);
        LlmProviderCapabilities capabilities = client.GetCapabilities(connection);
        ThrowIfOperationCanceled(cancellationToken);
        if (capabilities.SupportsAccountUsage == InferenceSupport.Unsupported)
        {
            throw new NotSupportedException(
                $"The {connection.Transport} connection does not expose account usage.");
        }

        if (!_accountUsageClients.TryGetValue(connection.Transport, out ILlmAccountUsageClient? usageClient))
        {
            LlmAccountUsageSnapshot observed = reservation.Get(connection)
                ?? throw new LlmProviderException(
                    "The connection has not reported account usage yet.",
                    connection.Transport,
                    providerCode: "account_usage_not_observed");
            ThrowIfOperationCanceled(cancellationToken);
            return observed;
        }

        connection = await RefreshConnectionAsync(connectionId, connection, client, cancellationToken);
        ThrowIfOperationCanceled(cancellationToken);
        LlmAccountUsageSnapshot usage = await usageClient.GetAccountUsageAsync(connection, cancellationToken);
        ThrowIfOperationCanceled(cancellationToken);
        return usage;
    }

    /// <summary>Returns what the connection supports across its models.</summary>
    public async Task<LlmProviderCapabilities> GetCapabilitiesAsync(
        string connectionId,
        CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        cancellationToken = operation.Token;
        LlmConnection connection = await ResolveFreshConnectionAsync(connectionId, cancellationToken);
        ILlmClient client = ClientFor(connection.Transport);
        connection = await AttachCatalogAsync(connectionId, connection, client, cancellationToken);
        connection = WithContextCache(connection, client);
        LlmProviderCapabilities capabilities = FileCapabilities(client.GetCapabilities(connection));
        ThrowIfOperationCanceled(cancellationToken);
        return capabilities;
    }

    /// <summary>Returns what the connection supports for one model.</summary>
    public async Task<LlmProviderCapabilities> GetModelCapabilitiesAsync(
        string connectionId,
        string modelId,
        CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        cancellationToken = operation.Token;
        LlmConnection connection = await ResolveFreshConnectionAsync(connectionId, cancellationToken);
        ILlmClient client = ClientFor(connection.Transport);
        connection = await AttachCatalogAsync(connectionId, connection, client, cancellationToken);
        connection = WithContextCache(connection, client);
        LlmProviderCapabilities capabilities = FileCapabilities(client.GetCapabilities(connection, modelId));
        ThrowIfOperationCanceled(cancellationToken);
        return capabilities;
    }

    /// <summary>
    /// Publishes the connection's kept model list to an adapter whose capabilities depend on its provider catalog.
    /// The list shares the cache entry <see cref="ListModelsAsync"/> uses, so the first call on a new connection
    /// version lists once. A failed listing does not fail the operation: the adapter then uses its family table.
    /// </summary>
    internal async Task<LlmConnection> AttachCatalogAsync(
        string connectionId,
        LlmConnection connection,
        ILlmClient client,
        CancellationToken cancellationToken)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        return await AttachCatalogCoreAsync(connectionId, connection, client, operation.Token).ConfigureAwait(false);
    }

    /// <summary>
    /// <see cref="AttachCatalogAsync(string, LlmConnection, ILlmClient, CancellationToken)"/> with the transport's chat
    /// client, for an agent session opened on the connection. A transport with no chat client keeps the connection.
    /// </summary>
    internal async Task<LlmConnection> AttachCatalogAsync(string connectionId, LlmConnection connection,
        CancellationToken cancellationToken)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        return _clients.TryGetValue(connection.Transport, out ILlmClient? client)
            ? await AttachCatalogCoreAsync(connectionId, connection, client, operation.Token).ConfigureAwait(false)
            : connection;
    }

    /// <summary>Attaches only the model list already published at the connection's current version, without provider
    /// work; a connection with no published list keeps no catalog and its client uses its family table.</summary>
    internal LlmConnection AttachPublishedCatalog(string connectionId, LlmConnection connection)
    {
        LlmPublishedModelList? published = _modelLists.ReadPublished(connectionId, connection.Version);
        return published is { Listed: true, Listing: { } listing }
            ? connection with
            {
                Catalog = listing.Models,
                SupportsModelReservations = listing.SupportsReservations,
                ModelOwner = listing.SupportsReservations ? connection.ModelOwner : null
            }
            : connection;
    }

    private async Task<LlmConnection> AttachCatalogCoreAsync(string connectionId, LlmConnection connection,
        ILlmClient client, CancellationToken cancellationToken)
    {
        ThrowIfOperationCanceled(cancellationToken);
        if (client is not ILlmCatalogCapabilities)
        {
            return connection;
        }
        if (client is ILlmCredentialAdmissionPolicy policy)
        {
            ThrowIfOperationCanceled(cancellationToken);
            connection = EmbeddingRequestData.Snapshot(connection);
            policy.ValidateCredential(connection);
            ThrowIfOperationCanceled(cancellationToken);
        }
        try
        {
            LlmModelListing listing = await _modelLists.GetAsync(connectionId,
                ModelListScopeFor(connection), client, connection, ModelCatalogFamily.Chat, cancellationToken);
            return connection with
            {
                Catalog = listing.Models,
                SupportsModelReservations = listing.SupportsReservations,
                ModelOwner = listing.SupportsReservations ? connection.ModelOwner : null
            };
        }
        catch (Exception error) when (connection.ModelOwner is null
            && error is HttpRequestException or LlmProviderException or System.Text.Json.JsonException)
        {
            return connection;
        }
    }

    private ModelListScope ModelListScopeFor(LlmConnection connection) => new(connection.Version,
        connection.ResolvedContinuationScope, _modelListViewId,
        ProviderContinuationStateCodec.Scope(connection with { ResolvedContinuationScope = null, ModelOwner = null }));

    internal LlmOperationLifetime.Lease EnterManagedOpening(CancellationToken cancellationToken) =>
        _lifetime.Enter(cancellationToken);

    internal void FenceManagedOpening(CancellationToken cancellationToken) => ThrowIfOperationCanceled(cancellationToken);

    // The opener holds EnterManagedOpening through preparation and session factory callbacks.
    internal async Task<LlmConnection> PrepareManagedConnectionAsync(string connectionId, LlmConnection connection,
        ILlmClient client, Action<LlmConnection> preflight, CancellationToken cancellationToken)
    {
        ThrowIfOperationCanceled(cancellationToken);
        connection = EmbeddingRequestData.Snapshot(connection);
        preflight(connection);
        ThrowIfOperationCanceled(cancellationToken);
        connection = await RefreshConnectionAsync(connectionId, connection, client, cancellationToken).ConfigureAwait(false);
        ThrowIfOperationCanceled(cancellationToken);
        // The Gemini API, OpenAI-compatible Chat and Google Vertex AI use this; they are out of the build
        // (Providers/GeminiApiLlmClient*.cs and ChatCompletionsLlmClientBase.cs, under Compile Remove;
        // Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Vertex, outside the solution). It moves into their own libraries
        // when they return to the build.
        if (client is ILlmConnectionPreparation preparation)
            connection = await preparation.PrepareAsync(connection, cancellationToken).ConfigureAwait(false);
        ThrowIfOperationCanceled(cancellationToken);
        connection = await AttachCatalogCoreAsync(connectionId, connection, client, cancellationToken).ConfigureAwait(false);
        ThrowIfOperationCanceled(cancellationToken);
        preflight(connection);
        ThrowIfOperationCanceled(cancellationToken);
        return connection;
    }

    private async Task<LlmConnection> ResolveConnectionAsync(string connectionId, CancellationToken cancellationToken)
    {
        LlmConnection connection = await LlmConnectionResolver.ResolveAsync(Connections, connectionId, cancellationToken)
            .ConfigureAwait(false);
        ThrowIfOperationCanceled(cancellationToken);
        RuntimeInputAdmission.Validate(connection);
        return connection;
    }

    private async Task<LlmConnection> ResolveFreshConnectionAsync(
        string connectionId,
        CancellationToken cancellationToken)
    {
        LlmConnection connection = await ResolveConnectionAsync(
            connectionId,
            cancellationToken);
        ILlmClient client = ClientFor(connection.Transport);
        return await RefreshConnectionAsync(connectionId, connection, client, cancellationToken);
    }

    private Task<LlmConnection> RefreshConnectionAsync(string connectionId, LlmConnection connection,
        ILlmClient client, CancellationToken cancellationToken)
    {
        if (client is not ILlmCredentialAdmissionPolicy policy)
            return ConnectionAccess.RefreshAsync(connectionId, connection, cancellationToken);

        return RefreshValidatedAsync();

        async Task<LlmConnection> RefreshValidatedAsync()
        {
            LlmConnection refreshed = await ConnectionAccess.RefreshAsync(connectionId, connection, Validate,
                () => ThrowIfOperationCanceled(cancellationToken), cancellationToken);
            ThrowIfOperationCanceled(cancellationToken);
            return refreshed;
        }

        void Validate(LlmConnection snapshot)
        {
            ThrowIfOperationCanceled(cancellationToken);
            policy.ValidateCredential(snapshot);
            ThrowIfOperationCanceled(cancellationToken);
        }
    }

    private async Task<LlmConnection> RequireExpectedVersionAsync(
        string connectionId,
        string expectedVersion,
        CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(expectedVersion))
        {
            throw new ArgumentException("An expected connection version is required.", nameof(expectedVersion));
        }

        LlmConnection connection = await ResolveConnectionAsync(
            connectionId,
            cancellationToken);
        return string.Equals(connection.Version, expectedVersion, StringComparison.Ordinal)
            ? connection
            : throw new InvalidOperationException("The LLM connection changed during authentication.");
    }

    private static async Task<LlmCredential> PollDeviceLoginAsync(
        ILlmDeviceLogin login,
        LlmDeviceCode code,
        CancellationToken cancellationToken)
    {
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            await Task.Delay(TimeSpan.FromSeconds(code.IntervalSeconds), cancellationToken);
            try
            {
                return await login.CompleteAsync(
                    code.DeviceAuthId,
                    code.UserCode,
                    cancellationToken);
            }
            catch (LlmAuthPendingException pending)
            {
                // Device authorization is intentionally polled until approval or cancellation.
                code = code.AfterPending(pending);
            }
        }
    }

    private void ThrowIfOperationCanceled(CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        // The owner fence is synchronous; linked stop-token callbacks can still be pending.
        try { _lifetime.ThrowIfStopping(); }
        catch (ObjectDisposedException error)
        {
            throw new OperationCanceledException("The operation was canceled by facade retirement.", error, token);
        }
    }

    private ILlmClient ClientFor(LlmTransport transport) =>
        _clients.TryGetValue(transport, out ILlmClient? client)
            ? client
            : throw new NotSupportedException($"No LLM client is registered for transport {transport}.");

    private static LlmChatResult SanitizeDiagnostics(LlmChatResult result, LlmConnection connection)
    {
        LlmCredential? credential = LlmCredential.Parse(connection.Credential);
        LlmProviderDiagnostics diagnostics = result.Diagnostics;
        return result with
        {
            Diagnostics = diagnostics with
            {
                RequestId = diagnostics.RequestId is null
                    ? null
                    : SecretRedactor.Sanitize(diagnostics.RequestId, credential),
                RawFinalResponseJson = diagnostics.RawFinalResponseJson is null
                    ? null
                    : SecretRedactor.Sanitize(diagnostics.RawFinalResponseJson, credential)
            }
        };
    }

    private ILlmDeviceLogin DeviceLogin(LlmTransport transport) =>
        _authenticators.TryGetValue(transport, out ILlmAuthenticator? authenticator)
            && authenticator is ILlmDeviceLogin login
                ? login
                : throw new NotSupportedException($"No device login is registered for transport {transport}.");

    private ILlmBrowserLogin BrowserLogin(LlmTransport transport) =>
        _authenticators.TryGetValue(transport, out ILlmAuthenticator? authenticator)
            && authenticator is ILlmBrowserLogin login
                ? login
                : throw new NotSupportedException($"No browser login is registered for transport {transport}.");

    /// <summary>
    /// Fences new operations, cancels and awaits active facade work, and retires a privately owned model cache.
    /// Supplied clients, authenticators, the connection source and an injected cache remain borrowed.
    /// </summary>
    public ValueTask DisposeAsync()
    {
        lock (_disposeGate) { return new(_disposal ??= RetireAsync()); }
    }

    private async Task RetireAsync()
    {
        Task operations = _lifetime.RetireAsync(_cleanupOutcomes.ReleaseAsync);
        Task credentials = _ownsConnectionAccess ? ConnectionAccess.DisposeAsync().AsTask() : Task.CompletedTask;
        Task catalogs = _ownsModelLists ? _modelLists.DisposeAsync().AsTask() : Task.CompletedTask;
        Task retirement = Task.WhenAll(operations, credentials, catalogs);
        try { await retirement.ConfigureAwait(false); }
        catch
        {
            if (retirement.Exception is { InnerExceptions.Count: > 1 } failures) throw failures;
            throw;
        }
        finally
        {
            _cacheBindings.Clear();
            _clients.Clear();
            _authenticators.Clear();
            _accountUsageClients.Clear();
            _setupEnvironments.Clear();
            _connections = null;
            _connectionAccess = null;
            if (_ownsObservations) { _observations.Dispose(); }
        }
    }

    /// <summary>Synchronously retires the facade. Use asynchronous disposal while provider work is active.</summary>
    public void Dispose() => DisposeAsync().AsTask().GetAwaiter().GetResult();
}
