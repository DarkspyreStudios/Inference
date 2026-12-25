using Darkspyre.Inference.Common;
using Darkspyre.Inference.Common.LLM;
using Darkspyre.Inference.Common.Embedding;
using Darkspyre.Inference.Connect.LLM.Providers;
using Darkspyre.Inference.Connect.LLM.Internal;
using Darkspyre.Inference.Common.Setup;
using System.Globalization;

namespace Darkspyre.Inference.Connect.LLM;

/// <summary>The saved configuration of an LLM setup entry.</summary>
/// <param name="Connection">The provider connection.</param>
/// <param name="ModelId">The selected model.</param>
public sealed record LlmSetupConfiguration(LlmConnection Connection, string ModelId);

/// <summary>The credential mutation is separate from ordinary persisted configuration.</summary>
/// <param name="Identity">The saved setup entry the changes apply to.</param>
/// <param name="Configuration">The new configuration.</param>
/// <param name="Credential">The change to the protected credential.</param>
/// <param name="RequiresReauthentication">True when the changes require signing in again.</param>
/// <param name="RequiresRetest">True when the changes require testing the connection again.</param>
public sealed record LlmSetupChanges(
    SetupConfigurationIdentity Identity, LlmSetupConfiguration Configuration,
    SetupSecretEdit Credential, bool RequiresReauthentication, bool RequiresRetest);

// AWS Bedrock, Google Vertex AI and Azure OpenAI use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
// .LLM.Vertex and .LLM.Azure, outside the solution). It moves into their own libraries when they return to the build.
/// <summary>Optional provider SDK operations implemented in the SDK-owning adapter assembly.</summary>
public interface ILlmSetupEnvironment
{
    /// <summary>The transport this environment serves.</summary>
    LlmTransport Transport { get; }
    /// <summary>Returns the credential profiles the provider SDK finds on this machine.</summary>
    Task<IReadOnlyList<SetupChoice>> GetProfilesAsync(CancellationToken cancellationToken = default);
    /// <summary>Returns the regions available for a profile, or for the default profile when null.</summary>
    Task<IReadOnlyList<SetupChoice>> GetRegionsAsync(string? profile, CancellationToken cancellationToken = default);
    /// <summary>Validates the provider SDK settings of a connection.</summary>
    SetupValidation Validate(LlmConnection connection);
}

/// <summary>
/// Editable LLM connection settings. Plain data: edits change only this object. A sign-in's credential
/// and its in-progress state are held here until Save.
/// </summary>
public sealed partial class LlmSettings : InferenceSettings<LlmSetupChanges>
{
    /// <summary>The connection version the settings present to their own sign-in; a draft has no saved version.</summary>
    internal const string DraftVersion = "draft";

    // OpenAI-compatible Chat and Azure OpenAI use this; they are out of the build (Providers/ChatCompletionsLlmClientBase.cs
    // and OpenAiCompatibleChatLlmClient.cs, under Compile Remove; Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Azure,
    // outside the solution). It moves into their own libraries when they return to the build.
    private static readonly SetupChoice[] OverrideChoices =
        [new("default", "Default"), new("enabled", "Enabled"), new("disabled", "Disabled")];

    // OpenAI-compatible Chat and Azure OpenAI use this; they are out of the build (Providers/ChatCompletionsLlmClientBase.cs
    // and OpenAiCompatibleChatLlmClient.cs, under Compile Remove; Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Azure,
    // outside the solution). It moves into their own libraries when they return to the build.
    private static readonly SetupChoice[] SupportChoices =
        [new("default", "Default"), new("unknown", "Unknown"), new("enabled", "Supported"), new("disabled", "Unsupported")];

    private readonly LlmProviderDefinition _definition;
    // AWS Bedrock, Google Vertex AI and Azure OpenAI use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
    // .LLM.Vertex and .LLM.Azure, outside the solution). It moves into their own libraries when they return to the build.
    private readonly Func<LlmConnection, SetupValidation>? _validateEnvironment;
    // AWS Bedrock, Google Vertex AI and Azure OpenAI use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
    // .LLM.Vertex and .LLM.Azure, outside the solution). It moves into their own libraries when they return to the build.
    private readonly bool _hasEnvironment;
    private readonly LlmConnection? _original;
    private readonly LlmConnection _baseline;
    private readonly string _originalModel;
    // OpenAI-compatible Chat and Azure OpenAI use this; they are out of the build (Providers/ChatCompletionsLlmClientBase.cs
    // and OpenAiCompatibleChatLlmClient.cs, under Compile Remove; Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Azure,
    // outside the solution). It moves into their own libraries when they return to the build.
    private readonly HashSet<string> _overrideFields = new(StringComparer.Ordinal);
    private LlmConnection _draft;
    private string _model;
    private SetupSecretEditKind _credentialChange;
    private string _callback = string.Empty;
    private bool _editingCallback;
    private string _callbackFieldId = string.Empty;
    // Google Vertex AI uses this; Google Vertex AI is out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Vertex,
    // outside the solution). It moves into that provider's own library when the provider returns to the build.
    private string _cacheBucket = string.Empty;
    // Google Vertex AI uses this; Google Vertex AI is out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Vertex,
    // outside the solution). It moves into that provider's own library when the provider returns to the build.
    private string _cachePrefix = string.Empty;
    // Azure OpenAI uses this; Azure OpenAI is out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Azure,
    // outside the solution). It moves into that provider's own library when the provider returns to the build.
    private readonly AzureEditorDraft? _azure;

    internal LlmSettings(LlmProviderDefinition definition, LlmTransport transport, SetupConfigurationIdentity identity,
        LlmConnection? existing, string? modelId, ILlmSetupEnvironment? environment, InferenceTask task)
        : base(definition.SetupDefinition with
        {
            Implementation = new(definition.Id, definition.DisplayName, InferenceImplementationKind.Connect, task)
        }, identity)
    {
        if ((identity.Intent == SetupChangeIntent.Edit) != (existing is not null)
            || (existing is not null && (existing.Transport != transport || existing.Version != identity.ExpectedVersion)))
        {
            throw new ArgumentException("An edit requires the exact saved connection and version.", nameof(existing));
        }
        _definition = definition;
        SetupTask = task;
        _hasEnvironment = environment is not null;
        _validateEnvironment = environment is null ? null : environment.Validate;
        _original = existing;
        LlmConnection opened = existing is null ? new()
        {
            Version = "0",
            Transport = transport,
            Endpoint = definition.DefaultEndpoint
        }
            : existing with
            {
                AdditionalHeaders = new Dictionary<string, string>(existing.AdditionalHeaders, StringComparer.OrdinalIgnoreCase),
                ProviderOptions = existing.ProviderOptions.ToDictionary(pair => pair.Key, pair => pair.Value.Clone(), StringComparer.Ordinal),
                ModelCapabilityOverrides = new Dictionary<string, LlmCapabilityOverrides>(existing.ModelCapabilityOverrides, StringComparer.Ordinal)
            };
        _draft = UsesFixedEndpoint(transport) ? opened with { Endpoint = definition.DefaultEndpoint } : opened;
        _model = _originalModel = modelId ?? (UsesAzure ? existing?.Azure?.DeploymentId : null) ?? definition.DefaultModelId;
        if (UsesAzure && _draft.Azure is null) _draft = _draft with { Azure = new() { DeploymentId = _model } };
        if (UsesAzure) _azure = new(_draft.Azure!, LlmCredential.Parse(existing?.Credential) ?? new());
        _baseline = opened;
        _cacheBucket = opened.Vertex?.CacheStaging?.Bucket ?? string.Empty;
        _cachePrefix = opened.Vertex?.CacheStaging?.ObjectPrefix ?? string.Empty;
        Status = new()
        {
            Configured = SetupObservation.Known(existing is not null),
            Authenticated = SetupObservation.Unknown,
            Installed = ChecksExternalTool ? SetupObservation.Unknown : SetupObservation.NotApplicable
        };
    }

    /// <summary>The task this setup operation tests; it is not persisted on the connection.</summary>
    public InferenceTask SetupTask { get; }

    /// <summary>Host-supplied model ids that keep a table row when the listing omits them; they are not saved.</summary>
    public Func<IReadOnlyList<string>> KeptModelIds { get; set; } = static () => [];

    internal LlmTransport Transport => _draft.Transport;

    internal string ModelId => _model;

    /// <summary>True when the endpoint is the name or path of the provider's command-line tool.</summary>
    private bool UsesExecutable => _definition.EndpointKind == LlmProviderEndpointKind.Executable;

    /// <summary>True when the Check action asks the provider's command-line tool whether it is installed and signed in.</summary>
    internal bool ChecksExternalTool => _definition.AuthenticationCheck == LlmProviderAuthenticationCheck.ExternalTool;

    // Apple Foundation Models uses this; Apple Foundation Models is out of the build (Providers/Apple*.cs and
    // Providers/ManagedAppleAgentClient.cs, under Compile Remove). It moves into that provider's own library when the
    // provider returns to the build.
    internal bool UsesApple => _draft.Transport == LlmTransport.AppleFoundationModels;
    // Apple Foundation Models uses this; Apple Foundation Models is out of the build (Providers/Apple*.cs and
    // Providers/ManagedAppleAgentClient.cs, under Compile Remove). It moves into that provider's own library when the
    // provider returns to the build.
    internal string? ApplePrerequisite { get; set; }
    // An engine connection's endpoint is the ID of an engine the host runs in its own process.
    private bool UsesEngine => _definition.EndpointKind == LlmProviderEndpointKind.Engine;

    // AWS Bedrock and AgentCore use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
    // outside the solution). It moves into that provider's own library when the provider returns to the build.
    internal string? AwsProfile => Credential.Aws?.Profile;

    /// <summary>The device sign-in in progress, if any.</summary>
    internal LlmDeviceCode? DeviceCode { get; private set; }

    /// <summary>The browser sign-in in progress, if any.</summary>
    internal LlmAuthorizationSession? BrowserAuthorization { get; private set; }

    internal string AuthorizationCallback => _callback;

    /// <summary>A CLI provider reported it is not installed or not authenticated; the settings show its prerequisite.</summary>
    internal bool CliPrerequisite { get; set; }

    /// <summary>The display names of the models the provider last listed for the model field, by model id.</summary>
    internal IReadOnlyDictionary<string, string> ModelNames { get; set; } = new Dictionary<string, string>(StringComparer.Ordinal);

    /// <summary>The models the provider listed for the models table, in the order the list returned them.</summary>
    internal IReadOnlyList<LlmModel> Models { get; private set; } = [];

    /// <summary>The state of the model-list read the models table shows.</summary>
    internal SetupModelListing ModelListing { get; private set; } = new(SetupModelListingState.NotLoaded, null);

    /// <summary>True when the settings offer an action that signs in.</summary>
    internal bool HasSignInAction => _definition.SignIn is not null;

    /// <summary>The sign-in action the provider declares, or null when it has none.</summary>
    internal LlmProviderSignIn? SignIn => _definition.SignIn;

    private bool UsesFixedEndpoint(LlmTransport transport) =>
        _definition.EndpointKind == LlmProviderEndpointKind.Fixed || KeptFixedEndpoint(transport);
    // Google Vertex AI and the Gemini API use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Vertex,
    // outside the solution; Providers/GeminiApiLlmClient*.cs and Internal/Gemini/, under Compile Remove). It moves into
    // their own libraries when they return to the build.
    private static bool KeptFixedEndpoint(LlmTransport transport) => transport is LlmTransport.GoogleVertexAi or LlmTransport.GoogleGeminiApi;
    // Google Vertex AI uses this; Google Vertex AI is out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Vertex,
    // outside the solution). It moves into that provider's own library when the provider returns to the build.
    private bool UsesVertex => _draft.Transport == LlmTransport.GoogleVertexAi;
    // Azure OpenAI uses this; Azure OpenAI is out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Azure,
    // outside the solution). It moves into that provider's own library when the provider returns to the build.
    private bool UsesAzure => _draft.Transport is LlmTransport.AzureOpenAiResponses or LlmTransport.AzureOpenAiChat;
    // Google Vertex AI uses this; Google Vertex AI is out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Vertex,
    // outside the solution). It moves into that provider's own library when the provider returns to the build.
    private LlmVertexConfiguration Vertex => _draft.Vertex ?? new();
    // AWS Bedrock and AgentCore use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
    // outside the solution). It moves into that provider's own library when the provider returns to the build.
    private bool UsesAws => _draft.Transport is LlmTransport.AwsBedrockConverse or LlmTransport.AwsBedrockAgentCore;
    // OpenAI-compatible Chat uses this; OpenAI-compatible Chat is out of the build (Providers/ChatCompletionsLlmClientBase.cs,
    // OpenAiCompatibleChatLlmClient.cs and ManagedOpenAiCompatibleAgentClient.cs, under Compile Remove). It moves into
    // that provider's own library when the provider returns to the build.
    private bool UsesChatCompletions => _draft.Transport == LlmTransport.OpenAiCompatibleChat;
    private bool UsesApiKey => _definition.AcceptsApiKey || KeptApiKey;
    // Anthropic Messages (Darkspyre.Inference.Connect.Anthropic) uses this. OpenAI-compatible Chat, the Gemini API, Google
    // Vertex AI and Azure OpenAI use it too; they are out of the build (Providers/ChatCompletionsLlmClientBase.cs,
    // OpenAiCompatibleChatLlmClient.cs and GeminiApiLlmClient*.cs, under Compile Remove;
    // Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Vertex and Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Azure,
    // outside the solution), and their parts move into their own libraries when they return to the build.
    private bool KeptApiKey => UsesChatCompletions || _draft.Transport is LlmTransport.AnthropicMessages or LlmTransport.GoogleGeminiApi
        || UsesVertex && Vertex.AuthenticationMode == LlmGoogleAuthenticationMode.ApiKey
        || UsesAzure && _azure!.Authentication == LlmAzureAuthenticationMode.ApiKey;
    private LlmCredential Credential => LlmCredential.Parse(_draft.Credential) ?? new();

    /// <inheritdoc />
    protected override bool IsDraftDirty =>
        _draft.Endpoint != _baseline.Endpoint || _draft.Vertex != _baseline.Vertex || (UsesAzure ? _azure!.IsDirty : _draft.Azure != _baseline.Azure) || _draft.ChatCompletions != _baseline.ChatCompletions || _draft.Xai != _baseline.Xai || _draft.Embedding != _baseline.Embedding || _model != _originalModel
            || (_draft.CapabilityOverrides ?? new()) != (_baseline.CapabilityOverrides ?? new()) || _callback.Length != 0
            || !SameModelOverrides(_draft.ModelCapabilityOverrides, _baseline.ModelCapabilityOverrides)
            || UsesVertex && (_cacheBucket != (_baseline.Vertex?.CacheStaging?.Bucket ?? string.Empty)
                || _cachePrefix != (_baseline.Vertex?.CacheStaging?.ObjectPrefix ?? string.Empty))
            || (UsesAws ? NormalizeAws(Credential.Aws) != NormalizeAws(LlmCredential.Parse(_baseline.Credential)?.Aws)
                : UsesAzure ? _azure!.HasCredentialEdits : _credentialChange != SetupSecretEditKind.Keep);

    /// <summary>A required sign-in must complete or keep the saved credential. A connection that runs only on its own
    /// sign-in's token (<see cref="RequiresSignInToken"/>) needs that token; its command-line tool's own login does not count.</summary>
    protected override bool IsSignInSatisfied => _definition.SignIn is not { IsRequired: true }
        || _original is not null && _credentialChange == SetupSecretEditKind.Clear && _draft.Credential is null
        || (RequiresSignInToken ? HasSignInToken : Status.Authenticated.Value == true
            || _credentialChange == SetupSecretEditKind.Keep && !string.IsNullOrEmpty(LlmCredential.Parse(_original?.Credential)?.Serialize()));

    /// <summary>True when the provider's Check asks its command-line tool and its sign-in is required: the connection then
    /// runs only on its own sign-in's token, never on the tool's own login.</summary>
    internal bool RequiresSignInToken => ChecksExternalTool && _definition.SignIn is { IsRequired: true };

    /// <summary>The draft holds a sign-in token: a new one from the provider's sign-in, or the saved one it keeps.</summary>
    internal bool HasSignInToken => !string.IsNullOrWhiteSpace(Credential.OAuth?.AccessToken)
        || _credentialChange == SetupSecretEditKind.Keep && !string.IsNullOrWhiteSpace(LlmCredential.Parse(_original?.Credential)?.OAuth?.AccessToken);

    /// <summary>The model-list refusal while a connection that runs only on its own sign-in's token has none, or null when
    /// its models may be listed.</summary>
    internal SetupIssue? MissingSignInToken => RequiresSignInToken && !HasSignInToken
        ? new($"{_definition.Id}-sign-in-required", $"{_definition.SignIn!.DisplayName} in the previous step to list its models.", "model")
        : null;

    // AWS Bedrock and AgentCore use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
    // outside the solution). It moves into that provider's own library when the provider returns to the build.
    private static LlmAwsCredentials NormalizeAws(LlmAwsCredentials? value) => (value ?? new()) with
    { Profile = value?.Profile ?? string.Empty, Region = value?.Region ?? string.Empty };

    /// <inheritdoc />
    protected override IReadOnlyList<SetupStep> CreateSteps()
    {
        List<SetupField> fields = [.. AccessFields()];
        SetupExecutableField? executable = fields.OfType<SetupExecutableField>().SingleOrDefault();
        if (executable is not null) fields.Remove(executable);
        if (_definition.ServiceTiers is not null) fields.Add(ServiceTiersField());
        fields.AddRange(EmbeddingFields());
        SetupStep connectionStep = _definition.SetupSteps.Count > 0 ? _definition.SetupSteps[0] : new("connection", "Connection", "Configure the provider.", []);
        SetupStep modelStep = _definition.SetupSteps.Count > 1 ? _definition.SetupSteps[1] : new("model", "Model", "Select a model.", []);
        var connectionSections = new List<SetupSection>();
        if (UsesChatCompletions || UsesAzure)
        {
            connectionSections.Add(new("connection", "Connection", fields.AsReadOnly()));
            connectionSections.Add(AdvancedCapabilities());
        }
        else if (fields.Count > 0) connectionSections.Add(new("connection", "Connection", fields.AsReadOnly()));
        if (executable is not null) connectionSections.Add(new("more-options", "More options", [executable], IsAdvanced: true));
        return
        [
            connectionStep with
            {
                Sections = connectionSections.AsReadOnly(),
                ActionIds = _definition.SignIn is { } signIn ? [signIn.ActionId, "sign-out", "check"] : ["check"]
            },
            modelStep with { ActionIds = ["test"], Sections = [new("model", "Model", [ModelField()])] }
        ];
    }

    /// <inheritdoc />
    protected override SetupForm? CreateEditForm()
    {
        List<SetupFormGroup> groups = [new(new("access", "Access", AccessFields()), true)];
        groups.Add(new(new("behaviour", "Behaviour", _definition.ServiceTiers is not null ? [ServiceTiersField()] : [])));
        if (EmbeddingFields() is { Count: > 0 } embedding) groups.Add(new(new("embedding", "Embedding", embedding)));
        if (UsesChatCompletions || UsesAzure) groups.Add(new(AdvancedCapabilities()));
        return new(
        [
            new("connection", "Connection", null, groups.AsReadOnly(),
                _definition.SignIn is { } signIn ? [signIn.ActionId, "sign-out", "check"] : ["check"]),
            new("models", "Models", null, [new(new("models", string.Empty, [ModelsTable()]))], ["test"])
        ]);
    }

    /// <summary>Every connection-wide access field, except service tiers, the embedding switches and the models table.</summary>
    private List<SetupField> AccessFields()
    {
        List<SetupField> fields = [];
        SetupExecutableField? executable = UsesExecutable || UsesApple
            ? new(new("executable", UsesApple ? "Apple helper executable or absolute path" : "CLI executable or absolute path") { IsRequired = !UsesExecutable },
                new(_draft.Endpoint), new(_definition.DefaultEndpoint), value => Edit(() => _draft = _draft with { Endpoint = value.Value }))
            : null;
        if (executable is not null) fields.Add(executable);
        if (UsesEngine)
        {
            fields.Add(new SetupChoiceField(new("engine", "Engine")
            {
                IsRequired = true,
                HelpText = "An engine this application runs in its own process. The application loads it."
            },
                _draft.Endpoint, string.Empty, value => Edit(() => _draft = _draft with { Endpoint = value }), false,
                SetupSideEffect.None, SetupChoiceCapabilities.Searchable));
        }
        // AWS AgentCore uses this; AWS AgentCore is out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
        // outside the solution). It moves into that provider's own library when the provider returns to the build.
        else if (_draft.Transport == LlmTransport.AwsBedrockAgentCore)
        {
            fields.Add(new SetupTextField(new("harness-arn", "Harness ARN") { IsRequired = true }, _draft.Endpoint,
                _definition.DefaultEndpoint, value => Edit(() => _draft = _draft with { Endpoint = value })));
        }
        else if (executable is null && !UsesFixedEndpoint(_draft.Transport))
        {
            fields.Add(new SetupUriField(new("endpoint", "Endpoint") { IsRequired = true },
                Uri.TryCreate(_draft.Endpoint, UriKind.Absolute, out Uri? uri) ? uri : null,
                Uri.TryCreate(_definition.DefaultEndpoint, UriKind.Absolute, out Uri? defaultUri) ? defaultUri : null,
                value => Edit(() => _draft = _draft with { Endpoint = value?.ToString() ?? string.Empty })));
        }
        if (UsesAzure) AddAzureFields(fields);
        if (UsesApiKey && !UsesAzure)
        {
            fields.Add(new SetupSecretField(new("api-key", "API key")
            {
                IsRequired = KeptApiKey && !UsesChatCompletions,
                HelpText = "Keep preserves the saved key; replace and clear are committed only when saved."
            }, !string.IsNullOrEmpty(Credential.ApiKey), _credentialChange,
                value => Edit(() =>
                {
                    _credentialChange = value.Kind;
                    string? key = value.Kind switch
                    {
                        SetupSecretEditKind.Replace => value.Value,
                        SetupSecretEditKind.Clear => null,
                        _ => LlmCredential.Parse(_original?.Credential)?.ApiKey
                    };
                    _draft = _draft with { Credential = (Credential with { ApiKey = key }).Serialize() };
                })));
        }
        // Google Vertex AI uses this; Google Vertex AI is out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Vertex,
        // outside the solution). It moves into that provider's own library when the provider returns to the build.
        if (UsesVertex)
        {
            if (Vertex.AuthenticationMode != LlmGoogleAuthenticationMode.ApiKey)
            {
                fields.Add(new SetupTextField(new("google-project", "Google Cloud project") { IsRequired = true }, Vertex.ProjectId ?? string.Empty,
                    string.Empty, value => Edit(() => _draft = _draft with { Vertex = Vertex with { ProjectId = value } })));
                fields.Add(new SetupTextField(new("google-location", "Location")
                {
                    IsRequired = true,
                    HelpText = "Enter an explicit region or global. Global routing does not pin processing to one region."
                }, Vertex.Location ?? string.Empty,
                    string.Empty, value => Edit(() => _draft = _draft with { Vertex = Vertex with { Location = value } })));
            }
            fields.Add(new SetupChoiceField(new("google-authentication", "Authentication"), Vertex.AuthenticationMode.ToString(),
                LlmGoogleAuthenticationMode.ApplicationDefault.ToString(), value =>
                {
                    if (!Enum.TryParse<LlmGoogleAuthenticationMode>(value, out var mode) || !Enum.IsDefined(mode))
                    { return new(SetupEditState.Invalid, [new("google-authentication-invalid", "Select a Google authentication mode.")]); }
                    return Edit(() =>
                    {
                        _draft = _draft with
                        {
                            Vertex = mode == LlmGoogleAuthenticationMode.ApiKey
                                ? Vertex with { AuthenticationMode = mode, ProjectId = null, Location = null }
                                : Vertex with { AuthenticationMode = mode }
                        };
                    });
                }, false));
            if (Vertex.AuthenticationMode != LlmGoogleAuthenticationMode.ApiKey
                && (Vertex.AuthenticationMode == LlmGoogleAuthenticationMode.ServiceAccount || Credential.Google is not null))
            {
                fields.Add(new SetupSecretField(new("google-service-account", "Service-account JSON key")
                {
                    IsRequired = Vertex.AuthenticationMode == LlmGoogleAuthenticationMode.ServiceAccount,
                    HelpText = "Stored only by the host's protected credential store. Clear a saved key when switching to ADC."
                },
                    Credential.Google is not null, _credentialChange, value => Edit(() =>
                    {
                        _credentialChange = value.Kind;
                        LlmGoogleCredentials? google = value.Kind switch
                        {
                            SetupSecretEditKind.Replace => new() { ServiceAccountJson = value.Value ?? string.Empty },
                            SetupSecretEditKind.Clear => null,
                            _ => LlmCredential.Parse(_original?.Credential)?.Google
                        };
                        _draft = _draft with { Credential = (Credential with { Google = google }).Serialize() };
                    })));
            }
            fields.Add(new SetupTextField(new("google-cache-bucket", "Cache staging bucket"), _cacheBucket,
                string.Empty, value => Edit(() => _cacheBucket = value)));
            fields.Add(new SetupTextField(new("google-cache-prefix", "Cache staging object prefix"), _cachePrefix,
                string.Empty, value => Edit(() => _cachePrefix = value)));
        }
        // AWS Bedrock and AgentCore use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
        // outside the solution). It moves into that provider's own library when the provider returns to the build.
        if (UsesAws)
        {
            LlmAwsCredentials aws = Credential.Aws ?? new();
            fields.Add(new SetupChoiceField(new("aws-profile", "AWS profile") { IsRequired = true, IsEnabled = _hasEnvironment }, aws.Profile ?? string.Empty,
                string.Empty, value => Edit(() => SetAws((Credential.Aws ?? new()) with { Profile = value })), true,
                SetupSideEffect.LocalVerification, SetupChoiceCapabilities.Searchable));
            fields.Add(new SetupChoiceField(new("aws-region", "AWS region") { IsRequired = true, IsEnabled = _hasEnvironment }, aws.Region ?? string.Empty,
                string.Empty, value => Edit(() => SetAws((Credential.Aws ?? new()) with { Region = value })), true,
                SetupSideEffect.LocalVerification, SetupChoiceCapabilities.Searchable));
        }
        if (UsesAzure)
        {
            fields.Add(new SetupTextField(new("azure-model-profile", "Underlying model profile"),
                _azure!.Profile, string.Empty,
                value => Edit(() => _azure.Profile = value)));
        }
        return fields;
    }

    /// <summary>The embedding switch fields, when the provider offers them.</summary>
    private IReadOnlyList<SetupField> EmbeddingFields()
    {
        if (!_definition.OffersEmbeddingOptions) return [];
        LlmEmbeddingConfiguration embedding = _draft.Embedding ?? new();
        return
        [
            new SetupBooleanField(new("embedding-input-type", "Embedding input type")
            {
                HelpText = "Sends whether each embedding is a query or a document, and each document's title, for an endpoint that formats them for its model."
            }, embedding.SendsInputType, false, value => Edit(() => SetEmbedding(embedding with { SendsInputType = value }))),
            new SetupBooleanField(new("embedding-images", "Embedding images")
            {
                HelpText = "Sends images to embed. Off refuses images before any request."
            }, embedding.AcceptsImages, false, value => Edit(() => SetEmbedding(embedding with { AcceptsImages = value })))
        ];
    }

    /// <summary>The model choice field.</summary>
    private SetupChoiceField ModelField() => new(new("model", UsesAzure ? "Deployment" : "Model") { IsRequired = true,
        HelpText = UsesAzure ? "Enter the exact Azure deployment name, not its underlying public model ID." : "Discover available models where supported, or enter an exact model ID." }, _model,
        _definition.DefaultModelId, value => Edit(() => SetModel(value)), true,
        UsesApple ? SetupSideEffect.LocalVerification | SetupSideEffect.ExternalCli : UsesEngine || UsesAzure ? SetupSideEffect.None : SetupSideEffect.Network | (ChecksExternalTool ? SetupSideEffect.ExternalCli : SetupSideEffect.None),
        SetupChoiceCapabilities.Searchable);

    /// <summary>The Service tiers checkbox. A value equal to the endpoint's default stores null, so the default follows a
    /// later endpoint change (B13).</summary>
    private SetupBooleanField ServiceTiersField()
    {
        LlmProviderServiceTiers tiers = _definition.ServiceTiers!;
        bool defaultValue = tiers.IsDefaultOn(_draft.Endpoint);
        return new(new("service-tiers", "Service tiers") { HelpText = tiers.HelpText }, _draft.CapabilityOverrides?.SupportsServiceTiers is { } set ? set == InferenceSupport.Supported : defaultValue, defaultValue,
            value => Edit(() => _draft = _draft with
            {
                CapabilityOverrides = (_draft.CapabilityOverrides ?? new()) with
                {
                    SupportsServiceTiers = value == tiers.IsDefaultOn(_draft.Endpoint) ? null
                        : value ? InferenceSupport.Supported : InferenceSupport.Unsupported
                }
            }));
    }

    /// <summary>One support switch a model's row offers: its name and its member of the model's overrides.</summary>
    private sealed record ModelSwitch(string Name, Func<LlmCapabilityOverrides, InferenceSupport?> Get,
        Func<LlmCapabilityOverrides, InferenceSupport?, LlmCapabilityOverrides> Set);

    private static readonly ModelSwitch[] ModelSwitches =
    [
        new("supports-streaming", o => o.SupportsStreaming, (o, v) => o with { SupportsStreaming = v }),
        new("supports-streaming-usage", o => o.SupportsStreamingUsage, (o, v) => o with { SupportsStreamingUsage = v }),
        new("supports-usage-deltas", o => o.SupportsUsageDeltas, (o, v) => o with { SupportsUsageDeltas = v }),
        new("supports-reasoning-text", o => o.SupportsReasoningText, (o, v) => o with { SupportsReasoningText = v }),
        new("supports-model-listing", o => o.SupportsModelListing, (o, v) => o with { SupportsModelListing = v }),
        new("supports-account-usage", o => o.SupportsAccountUsage, (o, v) => o with { SupportsAccountUsage = v }),
        new("supports-json-schema", o => o.SupportsJsonSchema, (o, v) => o with { SupportsJsonSchema = v }),
        new("supports-json-object", o => o.SupportsJsonObject, (o, v) => o with { SupportsJsonObject = v }),
        new("supports-temperature", o => o.SupportsTemperature, (o, v) => o with { SupportsTemperature = v }),
        new("supports-top-p", o => o.SupportsTopP, (o, v) => o with { SupportsTopP = v }),
        new("supports-top-k", o => o.SupportsTopK, (o, v) => o with { SupportsTopK = v }),
        new("supports-seed", o => o.SupportsSeed, (o, v) => o with { SupportsSeed = v }),
        new("supports-presence-penalty", o => o.SupportsPresencePenalty, (o, v) => o with { SupportsPresencePenalty = v }),
        new("supports-frequency-penalty", o => o.SupportsFrequencyPenalty, (o, v) => o with { SupportsFrequencyPenalty = v }),
        new("supports-tool-use", o => o.SupportsToolUse, (o, v) => o with { SupportsToolUse = v }),
        new("supports-image-generation-tool", o => o.SupportsImageGenerationTool, (o, v) => o with { SupportsImageGenerationTool = v }),
        new("supports-agent-sessions", o => o.SupportsAgentSessions, (o, v) => o with { SupportsAgentSessions = v }),
        new("supports-agent-tool-use", o => o.SupportsAgentToolUse, (o, v) => o with { SupportsAgentToolUse = v }),
        new("supports-agent-turn-instructions", o => o.SupportsAgentTurnInstructions, (o, v) => o with { SupportsAgentTurnInstructions = v }),
        new("supports-prompt-images", o => o.SupportsPromptImages, (o, v) => o with { SupportsPromptImages = v }),
        new("supports-prompt-documents", o => o.SupportsPromptDocuments, (o, v) => o with { SupportsPromptDocuments = v }),
        new("supports-tool-result-images", o => o.SupportsToolResultImages, (o, v) => o with { SupportsToolResultImages = v }),
        new("supports-tool-result-documents", o => o.SupportsToolResultDocuments, (o, v) => o with { SupportsToolResultDocuments = v }),
        new("supports-service-tiers", o => o.SupportsServiceTiers, (o, v) => o with { SupportsServiceTiers = v })
    ];

    private static readonly Dictionary<string, LlmReasoningLevel> ReasoningLevelNames =
        Enum.GetValues<LlmReasoningLevel>().ToDictionary(ReasoningLevelName, StringComparer.Ordinal);

    /// <summary>The largest whole number a double holds exactly; a larger count is refused.</summary>
    private const double LargestExactInteger = 9007199254740992d;

    /// <summary>The models table of the edit form: one row per listed model, then every model that has a saved value or
    /// is the connection's model and that the list lacks.</summary>
    private SetupModelTableField ModelsTable()
    {
        Dictionary<string, LlmModel> listed = Models
            .DistinctBy(model => model.Id, StringComparer.Ordinal)
            .ToDictionary(model => model.Id, StringComparer.Ordinal);
        HashSet<string> ids = new(listed.Keys, StringComparer.Ordinal);
        ids.UnionWith(_draft.ModelCapabilityOverrides.Keys);
        if (!string.IsNullOrWhiteSpace(_model)) ids.Add(_model);
        ids.UnionWith(this.KeptModelIds());
        List<SetupModelRow> rows = [.. ids.Select(id => listed.TryGetValue(id, out LlmModel? model) ? ModelRow(model) : UnlistedRow(id))];
        bool showsContextLimit = _definition.OffersContextLengths;
        bool showsThinkingCap = _definition.OffersThinkingCaps && !_definition.ServiceTiers!.IsDefaultOn(_draft.Endpoint);
        Func<string, SetupEditResult> setDefault = value => Edit(() => SetModel(value));
        Func<string, SetupModelValue, double?, SetupEditResult> setValue = (modelId, name, value) =>
            value is { } number && RefuseModelValue(name, number) is { } refusal
                ? RefuseModelEdit("model-value-invalid", refusal)
                : Edit(() => SetModelOverride(modelId, current => WithModelValue(current, name, value)));
        Func<string, string, SetupSupport, SetupEditResult> setSwitch = (modelId, switchName, support) =>
            UsesEngine ? RefuseModelEdit("self-host-capabilities", "A SelfHost engine owns its capabilities.")
            : ModelSwitches.FirstOrDefault(item => item.Name == switchName) is { } modelSwitch
                ? Edit(() => SetModelOverride(modelId, current => modelSwitch.Set(current, support switch
                {
                    SetupSupport.Supported => InferenceSupport.Supported,
                    SetupSupport.Unsupported => InferenceSupport.Unsupported,
                    _ => null
                })))
                : RefuseModelEdit("model-switch-unknown", $"Unknown support switch {switchName}.");
        return new(new("models", "Models"), ModelListing,
            [.. rows.OrderBy(row => row.DisplayName, StringComparer.Ordinal)],
            showsContextLimit, showsThinkingCap, setDefault, setValue, setSwitch, SetModelReasoningLevels,
            edits => ApplyModelEdits(edits, showsContextLimit, showsThinkingCap, setDefault, setValue, setSwitch));
    }

    private static readonly Dictionary<string, SetupModelValue> ModelValueCells = new(StringComparer.Ordinal)
    {
        ["context-length"] = SetupModelValue.ContextLength,
        ["thinking-cap"] = SetupModelValue.ThinkingCap,
        ["temperature"] = SetupModelValue.Temperature,
        ["top-p"] = SetupModelValue.TopP,
        ["top-k"] = SetupModelValue.TopK,
        ["presence-penalty"] = SetupModelValue.PresencePenalty,
        ["frequency-penalty"] = SetupModelValue.FrequencyPenalty,
        ["max-output-tokens"] = SetupModelValue.MaxOutputTokens
    };

    /// <summary>Applies a batch of cell edits all or nothing. The draft record, the selected model and every other field an
    /// edit changes (the setup status and the sign-in state) are kept first and put back at the first edit that is refused or
    /// throws, so an earlier unsaved edit stays and no model is dropped. Each edit
    /// goes through the same per-cell setter a row's control calls, so the checks live only there.</summary>
    private SetupEditResult ApplyModelEdits(IReadOnlyList<SetupModelEdit> edits, bool showsContextLimit, bool showsThinkingCap,
        Func<string, SetupEditResult> setDefault, Func<string, SetupModelValue, double?, SetupEditResult> setValue,
        Func<string, string, SetupSupport, SetupEditResult> setSwitch)
    {
        // Every edit also runs OnDraftEdited, which marks Status stale and ClearAuthorization, which drops the sign-in
        // state; a refused batch puts all of it back along with the draft.
        LlmConnection draft = _draft;
        string model = _model;
        bool deploymentEdited = _azure?.DeploymentEdited ?? false;
        SetupStatus status = Status;
        SetupInteraction? interaction = Interaction;
        LlmDeviceCode? deviceCode = DeviceCode;
        LlmAuthorizationSession? browserAuthorization = BrowserAuthorization;
        string callback = _callback;
        string callbackFieldId = _callbackFieldId;
        bool editingCallback = _editingCallback;
        bool cliPrerequisite = CliPrerequisite;
        string? applePrerequisite = ApplePrerequisite;
        void Restore()
        {
            _draft = draft;
            _model = model;
            if (_azure is not null) _azure.DeploymentEdited = deploymentEdited;
            Status = status;
            Interaction = interaction;
            DeviceCode = deviceCode;
            BrowserAuthorization = browserAuthorization;
            _callback = callback;
            _callbackFieldId = callbackFieldId;
            _editingCallback = editingCallback;
            CliPrerequisite = cliPrerequisite;
            ApplePrerequisite = applePrerequisite;
        }

        try
        {
            foreach (SetupModelEdit edit in edits)
            {
                SetupEditResult result = ApplyModelEdit(edit, showsContextLimit, showsThinkingCap, setDefault, setValue, setSwitch);
                if (result.State != SetupEditState.Applied)
                {
                    Restore();
                    return result;
                }
            }
        }
        catch
        {
            Restore();
            throw;
        }

        return SetupEditResult.Applied;
    }

    /// <summary>Reads one edit's text as its cell's kind and calls that cell's setter. A text that is not of the cell's
    /// kind, and a cell this table does not offer, are refused.</summary>
    private SetupEditResult ApplyModelEdit(SetupModelEdit edit, bool showsContextLimit, bool showsThinkingCap,
        Func<string, SetupEditResult> setDefault, Func<string, SetupModelValue, double?, SetupEditResult> setValue,
        Func<string, string, SetupSupport, SetupEditResult> setSwitch)
    {
        string cell = edit.Cell;
        if (ModelValueCells.TryGetValue(cell, out SetupModelValue name)
            && (name != SetupModelValue.ContextLength || showsContextLimit)
            && (name != SetupModelValue.ThinkingCap || showsThinkingCap))
        {
            if (edit.Value is null) return setValue(edit.ModelId, name, null);
            return double.TryParse(edit.Value, NumberStyles.Float, CultureInfo.InvariantCulture, out double number)
                ? setValue(edit.ModelId, name, number)
                : RefuseModelEdit("model-value-invalid", $"The {cell} cell must be a number.");
        }

        if (cell == "default")
        {
            return string.Equals(edit.Value, "true", StringComparison.OrdinalIgnoreCase)
                ? setDefault(edit.ModelId)
                : RefuseModelEdit("model-default-invalid", "The default cell can only be set to true; make another model the default instead.");
        }

        if (cell.StartsWith("supports-", StringComparison.Ordinal))
        {
            SetupSupport? support = edit.Value switch
            {
                null or "default" => SetupSupport.Default,
                "supported" => SetupSupport.Supported,
                "unsupported" => SetupSupport.Unsupported,
                _ => null
            };
            return support is { } chosen
                ? setSwitch(edit.ModelId, cell, chosen)
                : RefuseModelEdit("model-switch-invalid", $"The {cell} cell must be default, supported or unsupported.");
        }

        if (cell == "reasoning-levels")
        {
            IReadOnlyList<string>? levels = edit.Value switch
            {
                null or "default" => null,
                "" => [],
                var text => [.. text.Split(',').Select(level => level.Trim())]
            };
            return SetModelReasoningLevels(edit.ModelId, levels);
        }

        return RefuseModelEdit("model-cell-unknown", $"The models table has no editable cell {cell}.");
    }

    private static SetupEditResult RefuseModelEdit(string code, string message) =>
        new(SetupEditState.Invalid, [new(code, message, "models")]);

    /// <summary>The refusal message for a value outside its range, or null when the value is allowed. A range check
    /// that a NaN fails refuses it.</summary>
    private static string? RefuseModelValue(SetupModelValue name, double value) => name switch
    {
        SetupModelValue.ContextLength => IsWhole(value, 4096) ? null : "The context length must be a whole number of 4096 or more.",
        SetupModelValue.ThinkingCap => IsWhole(value, 256, int.MaxValue) ? null : "The thinking cap must be a whole number of 256 or more.",
        SetupModelValue.Temperature => value is >= 0 and <= 2 ? null : "Temperature must be between 0 and 2.",
        SetupModelValue.TopP => value is > 0 and <= 1 ? null : "top_p must be greater than 0 and at most 1.",
        SetupModelValue.TopK => IsWhole(value, 1, int.MaxValue) ? null : "top_k must be a whole number of 1 or more.",
        SetupModelValue.PresencePenalty or SetupModelValue.FrequencyPenalty =>
            value is >= -2 and <= 2 ? null : "The penalty must be between -2 and 2.",
        SetupModelValue.MaxOutputTokens => IsWhole(value, 1, int.MaxValue) ? null : "Maximum output tokens must be a whole number of 1 or more.",
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, null)
    };

    private static bool IsWhole(double value, double minimum, double maximum = LargestExactInteger) =>
        value >= minimum && value <= maximum && value == Math.Floor(value);

    /// <summary>The model's overrides with one number set, or cleared when <paramref name="value"/> is null. The value
    /// was checked by <see cref="RefuseModelValue"/>.</summary>
    private static LlmCapabilityOverrides WithModelValue(LlmCapabilityOverrides current, SetupModelValue name, double? value) => name switch
    {
        SetupModelValue.ContextLength => current with { MaxContextTokens = value is { } length ? (long)length : null },
        SetupModelValue.ThinkingCap => current with { ThinkingTokenBudget = value is { } cap ? (int)cap : null },
        SetupModelValue.Temperature => current with { Temperature = value },
        SetupModelValue.TopP => current with { TopP = value },
        SetupModelValue.TopK => current with { TopK = value is { } topK ? (int)topK : null },
        SetupModelValue.PresencePenalty => current with { PresencePenalty = value },
        SetupModelValue.FrequencyPenalty => current with { FrequencyPenalty = value },
        SetupModelValue.MaxOutputTokens => current with { MaxOutputTokens = value is { } tokens ? (int)tokens : null },
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, null)
    };

    /// <summary>Replaces one model's reasoning levels: null clears the override so the catalog's levels apply, an empty
    /// list stores an empty set, and each name is a level's kebab-case name.</summary>
    private SetupEditResult SetModelReasoningLevels(string modelId, IReadOnlyList<string>? names)
    {
        if (UsesEngine) return RefuseModelEdit("self-host-capabilities", "A SelfHost engine owns its capabilities.");
        HashSet<LlmReasoningLevel>? levels = null;
        if (names is not null)
        {
            levels = [];
            foreach (string name in names)
            {
                if (!ReasoningLevelNames.TryGetValue(name, out LlmReasoningLevel level))
                    return RefuseModelEdit("model-level-unknown", $"Unknown reasoning level {name}.");
                levels.Add(level);
            }
        }
        return Edit(() => SetModelOverride(modelId, current => current with { ReasoningLevels = levels }));
    }

    private static string ReasoningLevelName(LlmReasoningLevel level) =>
        level == LlmReasoningLevel.ExtraHigh ? "extra-high" : level.ToString().ToLowerInvariant();

    /// <summary>A row's six kept values, each null when unset.</summary>
    private static Dictionary<SetupModelValue, double?> ModelValues(LlmCapabilityOverrides? overrides) => new()
    {
        [SetupModelValue.Temperature] = overrides?.Temperature,
        [SetupModelValue.TopP] = overrides?.TopP,
        [SetupModelValue.TopK] = overrides?.TopK,
        [SetupModelValue.PresencePenalty] = overrides?.PresencePenalty,
        [SetupModelValue.FrequencyPenalty] = overrides?.FrequencyPenalty,
        [SetupModelValue.MaxOutputTokens] = overrides?.MaxOutputTokens
    };

    /// <summary>A row's support switches. An unset switch, and one holding Unknown, which no row edit writes, read as Default.</summary>
    private static Dictionary<string, SetupSupport> ModelSwitchStates(LlmCapabilityOverrides? overrides) =>
        ModelSwitches.ToDictionary(item => item.Name, item => overrides is null ? SetupSupport.Default : item.Get(overrides) switch
        {
            InferenceSupport.Supported => SetupSupport.Supported,
            InferenceSupport.Unsupported => SetupSupport.Unsupported,
            _ => SetupSupport.Default
        }, StringComparer.Ordinal);

    /// <summary>A row's reasoning-level names in level order, or null when the model has no override.</summary>
    private static List<string>? ModelReasoningLevels(LlmCapabilityOverrides? overrides) =>
        overrides?.ReasoningLevels is { } levels
            ? [.. Enum.GetValues<LlmReasoningLevel>().Where(levels.Contains).Select(ReasoningLevelName)]
            : null;

    /// <summary>A row for one listed model.</summary>
    private SetupModelRow ModelRow(LlmModel model)
    {
        _draft.ModelCapabilityOverrides.TryGetValue(model.Id, out LlmCapabilityOverrides? overrides);
        return new(model.Id, model.DisplayName, true, model.Id == _model,
            LimitChoice(overrides?.MaxContextTokens,
                model.MaxContextTokens is { } maximum ? "Default (" + FormatTokens(maximum) + ")" : "Default",
                LimitOptions(4096, model.MaxContextTokens ?? 1048576)),
            LimitChoice(overrides?.ThinkingTokenBudget, "No cap",
                LimitOptions(256, Math.Min(model.MaxOutputTokens ?? 65536,
                    overrides?.MaxContextTokens is { } context ? context : long.MaxValue))),
            ModelValues(overrides), UsesEngine ? new Dictionary<string, SetupSupport>() : ModelSwitchStates(overrides),
            UsesEngine ? null : ModelReasoningLevels(overrides));
    }

    /// <summary>A row for a model the list lacks, kept because it has a saved value or is the connection's model.</summary>
    private SetupModelRow UnlistedRow(string modelId)
    {
        _draft.ModelCapabilityOverrides.TryGetValue(modelId, out LlmCapabilityOverrides? overrides);
        return new(modelId, ModelNames.GetValueOrDefault(modelId) ?? modelId, false, modelId == _model,
            LimitChoice(overrides?.MaxContextTokens, "Default", LimitOptions(4096, 1048576)),
            LimitChoice(overrides?.ThinkingTokenBudget, "No cap",
                LimitOptions(256, Math.Min(65536, overrides?.MaxContextTokens ?? long.MaxValue))),
            ModelValues(overrides), UsesEngine ? new Dictionary<string, SetupSupport>() : ModelSwitchStates(overrides),
            UsesEngine ? null : ModelReasoningLevels(overrides));
    }

    /// <summary>A row's dropdown: the saved value selects a matching option; a saved value among none is added as one
    /// option labelled "N (saved)".</summary>
    private static SetupLimitChoice LimitChoice(long? value, string defaultLabel, IReadOnlyList<SetupLimitOption> options)
    {
        if (value is not { } saved) return new(null, defaultLabel, options);
        if (options.Any(option => option.Value == saved)) return new(saved, defaultLabel, options);
        SetupLimitOption[] withSaved = [.. options, new(saved, $"{FormatTokens(saved)} (saved)")];
        return new(saved, defaultLabel, [.. withSaved.OrderBy(option => option.Value)]);
    }

    /// <summary>The dropdown options: powers of two from <paramref name="first"/> up to <paramref name="maximum"/>,
    /// then that maximum when it is not a power of two.</summary>
    private static List<SetupLimitOption> LimitOptions(long first, long maximum)
    {
        var options = new List<SetupLimitOption>();
        for (long value = first; value <= maximum && value <= long.MaxValue / 2; value *= 2)
        {
            options.Add(new(value, FormatTokens(value)));
        }
        if (maximum > 0 && (maximum & (maximum - 1)) != 0 && options.All(option => option.Value != maximum))
        {
            options.Add(new(maximum, FormatTokens(maximum)));
        }
        return options;
    }

    private static string FormatTokens(long value) => value.ToString("N0", CultureInfo.InvariantCulture);

    /// <summary>Sets or clears one model's member of the model capability overrides. An entry left equal to an empty
    /// record is removed.</summary>
    private void SetModelOverride(string modelId, Func<LlmCapabilityOverrides, LlmCapabilityOverrides> change)
    {
        var overrides = new Dictionary<string, LlmCapabilityOverrides>(_draft.ModelCapabilityOverrides, StringComparer.Ordinal);
        LlmCapabilityOverrides updated = change(overrides.GetValueOrDefault(modelId) ?? new());
        if (updated == new LlmCapabilityOverrides()) overrides.Remove(modelId);
        else overrides[modelId] = updated;
        _draft = _draft with { ModelCapabilityOverrides = overrides };
    }

    private static bool SameModelOverrides(IReadOnlyDictionary<string, LlmCapabilityOverrides> first,
        IReadOnlyDictionary<string, LlmCapabilityOverrides> second) =>
        first.Count == second.Count
        && first.All(pair => second.TryGetValue(pair.Key, out LlmCapabilityOverrides? other)
            && (pair.Value with { ReasoningLevels = null }) == (other with { ReasoningLevels = null })
            && (pair.Value.ReasoningLevels is { } levels
                ? other.ReasoningLevels is { } otherLevels && levels.SetEquals(otherLevels)
                : other.ReasoningLevels is null));

    // OpenAI-compatible Chat and Azure OpenAI use this; they are out of the build (Providers/ChatCompletionsLlmClientBase.cs
    // and OpenAiCompatibleChatLlmClient.cs, under Compile Remove; Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Azure,
    // outside the solution). It moves into their own libraries when they return to the build.
    private SetupSection AdvancedCapabilities()
    {
        LlmCapabilityOverrides current = _draft.CapabilityOverrides ?? new();
        SetupChoiceField ReasoningOverride(string id, string label, bool? value,
            Func<LlmCapabilityOverrides, bool?, LlmCapabilityOverrides> update, string? helpText = null)
        {
            _overrideFields.Add(id);
            return new(
                new(id, label) { HelpText = helpText ?? "Override only when the endpoint's protocol support is known. Default uses the adapter's detection." },
                value is null ? "default" : value.Value ? "enabled" : "disabled", "default", selection =>
                {
                    if (selection is not ("default" or "enabled" or "disabled"))
                    { return new(SetupEditState.Invalid, [new("override-invalid", "Select default, enabled or disabled.", id)]); }
                    return Edit(() => _draft = _draft with
                    { CapabilityOverrides = update(_draft.CapabilityOverrides ?? new(), selection == "default" ? null : selection == "enabled") });
                }, false);
        }
        SetupChoiceField Override(string id, string label, InferenceSupport? value,
            Func<LlmCapabilityOverrides, InferenceSupport?, LlmCapabilityOverrides> update, string? helpText = null)
        {
            _overrideFields.Add(id);
            return new(new(id, label) { HelpText = helpText ?? "Default uses the adapter's evidence. Unknown permits an explicit attempt." },
                value switch { null => "default", InferenceSupport.Unknown => "unknown", InferenceSupport.Supported => "enabled", _ => "disabled" },
                "default", selection =>
                {
                    if (selection is not ("default" or "unknown" or "enabled" or "disabled"))
                        return new(SetupEditState.Invalid, [new("override-invalid", "Select default, unknown, enabled or disabled.", id)]);
                    InferenceSupport? support = selection switch
                    {
                        "default" => null,
                        "unknown" => InferenceSupport.Unknown,
                        "enabled" => InferenceSupport.Supported,
                        _ => InferenceSupport.Unsupported
                    };
                    return Edit(() => _draft = _draft with { CapabilityOverrides = update(_draft.CapabilityOverrides ?? new(), support) });
                }, false);
        }
        SetupSection section = new("capabilities", "Endpoint capability overrides",
        [
            new SetupChoiceField(new("output-limit-field", "Output-limit field")
                { HelpText = UsesAzure ? "Default uses max_completion_tokens on Azure v1." : "Default uses max_completion_tokens on api.openai.com and max_tokens elsewhere." },
                _draft.ChatCompletions?.OutputLimitField switch
                {
                    LlmChatCompletionsOutputLimitField.MaxTokens => "max_tokens",
                    LlmChatCompletionsOutputLimitField.MaxCompletionTokens => "max_completion_tokens",
                    _ => "default"
                }, "default", selection =>
                {
                    if (selection is not ("default" or "max_tokens" or "max_completion_tokens"))
                        return new(SetupEditState.Invalid, [new("output-limit-invalid", "Select default, max_tokens or max_completion_tokens.", "output-limit-field")]);
                    return Edit(() => SetChatCompletions((_draft.ChatCompletions ?? new()) with
                    {
                        OutputLimitField = selection == "default" ? null : selection == "max_tokens"
                            ? LlmChatCompletionsOutputLimitField.MaxTokens : LlmChatCompletionsOutputLimitField.MaxCompletionTokens
                    }));
                }, false),
            new SetupChoiceField(new("prompt-cache-key", "Conversation cache key")
                { HelpText = UsesAzure ? "Default omits the conversation cache key. Enable only when the deployment supports prompt_cache_key." : "Default sends the conversation key only to api.openai.com. Enable only when the endpoint supports prompt_cache_key." },
                _draft.ChatCompletions?.UsePromptCacheKey is { } cacheKey ? cacheKey ? "enabled" : "disabled" : "default",
                "default", selection =>
                {
                    if (selection is not ("default" or "enabled" or "disabled"))
                        return new(SetupEditState.Invalid, [new("cache-key-invalid", "Select default, enabled or disabled.", "prompt-cache-key")]);
                    return Edit(() => SetChatCompletions((_draft.ChatCompletions ?? new()) with
                    { UsePromptCacheKey = selection == "default" ? null : selection == "enabled" }));
                }, false),
            Override("streaming", "Streaming", current.SupportsStreaming, (value, selection) => value with { SupportsStreaming = selection },
                "Disabled sends the endpoint's non-streaming request. The reply arrives in one piece when generation ends."),
            Override("streaming-usage", "Streaming usage", current.SupportsStreamingUsage, (value, selection) => value with { SupportsStreamingUsage = selection }),
            Override("usage-deltas", "Running usage", current.SupportsUsageDeltas, (value, selection) => value with { SupportsUsageDeltas = selection },
                "Enabled asks a vLLM-compatible endpoint for usage on every chunk."),
            Override("model-listing", "Model listing", current.SupportsModelListing, (value, selection) => value with { SupportsModelListing = selection }),
            Override("json-schema", "JSON schema output", current.SupportsJsonSchema, (value, selection) => value with { SupportsJsonSchema = selection }),
            Override("json-object", "JSON object output", current.SupportsJsonObject, (value, selection) => value with { SupportsJsonObject = selection }),
            Override("reasoning-text", "Reasoning text", current.SupportsReasoningText, (value, selection) => value with { SupportsReasoningText = selection }),
            .. Enum.GetValues<LlmReasoningLevel>().Select(level => ReasoningOverride(
                "reasoning-level-" + level.ToString().ToLowerInvariant(), "Reasoning level: " + level,
                current.ReasoningLevels?.Contains(level),
                (value, selection) => value with { ReasoningLevels = WithReasoningLevel(value.ReasoningLevels, level, selection) })),
            Override("temperature", "Temperature", current.SupportsTemperature, (value, selection) => value with { SupportsTemperature = selection }),
            Override("top-p", "Top-p", current.SupportsTopP, (value, selection) => value with { SupportsTopP = selection }),
            Override("top-k", "Top-k", current.SupportsTopK, (value, selection) => value with { SupportsTopK = selection }),
            Override("seed", "Seed", current.SupportsSeed, (value, selection) => value with { SupportsSeed = selection }),
            Override("presence-penalty", "Presence penalty", current.SupportsPresencePenalty, (value, selection) => value with { SupportsPresencePenalty = selection }),
            Override("frequency-penalty", "Frequency penalty", current.SupportsFrequencyPenalty, (value, selection) => value with { SupportsFrequencyPenalty = selection }),
            new SetupIntegerField(new("max-stop-sequences", "Maximum stop sequences") { HelpText = "Blank uses the adapter default. Zero disables stop sequences." },
                current.MaxStopSequences, null, selection =>
                {
                    if (selection is < 0 or > int.MaxValue)
                        return new(SetupEditState.Invalid, [new("stop-limit-invalid", "Enter a non-negative 32-bit integer.", "max-stop-sequences")]);
                    return Edit(() => _draft = _draft with
                    { CapabilityOverrides = (_draft.CapabilityOverrides ?? new()) with { MaxStopSequences = (int?)selection } });
                }, 0, int.MaxValue),
            Override("tools", "Tool use", current.SupportsToolUse, (value, selection) => value with { SupportsToolUse = selection }),
            Override("prompt-images", "Prompt images", current.SupportsPromptImages, (value, selection) => value with { SupportsPromptImages = selection }),
            Override("prompt-documents", "Prompt documents", current.SupportsPromptDocuments, (value, selection) => value with { SupportsPromptDocuments = selection }),
            Override("tool-result-images", "Tool-result images", current.SupportsToolResultImages, (value, selection) => value with { SupportsToolResultImages = selection }),
            Override("tool-result-documents", "Tool-result documents", current.SupportsToolResultDocuments, (value, selection) => value with { SupportsToolResultDocuments = selection })
        ], IsAdvanced: true);
        return !UsesAzure ? section : section with
        {
            Fields = [.. section.Fields.Where(field => field.Description.Id != "model-listing"
                && (_draft.Transport != LlmTransport.AzureOpenAiResponses || field.Description.Id is not ("output-limit-field" or "prompt-cache-key")))]
        };
    }

    // OpenAI-compatible Chat and Azure OpenAI use this; they are out of the build (Providers/ChatCompletionsLlmClientBase.cs
    // and OpenAiCompatibleChatLlmClient.cs, under Compile Remove; Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Azure,
    // outside the solution). It moves into their own libraries when they return to the build.
    /// <summary>
    /// Updates the accepted-level override for one level. An explicit Enabled or Disabled makes the
    /// override explicit: the endpoint then accepts exactly the enabled levels. Default removes the level,
    /// and the override returns to the adapter's detection once no level is enabled.
    /// </summary>
    private static HashSet<LlmReasoningLevel>? WithReasoningLevel(
        IReadOnlySet<LlmReasoningLevel>? levels, LlmReasoningLevel level, bool? selection)
    {
        HashSet<LlmReasoningLevel> updated = levels is null ? [] : [.. levels];
        if (selection is true) { updated.Add(level); }
        else { updated.Remove(level); }
        return selection is null && updated.Count == 0 ? null : updated;
    }

    // AWS Bedrock and AgentCore use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
    // outside the solution). It moves into that provider's own library when the provider returns to the build.
    private void SetAws(LlmAwsCredentials aws)
    {
        _draft = _draft with { Credential = (Credential with { Aws = aws }).Serialize() };
        _credentialChange = SetupSecretEditKind.Replace;
    }

    // OpenAI-compatible Chat and Azure OpenAI use this; they are out of the build (Providers/ChatCompletionsLlmClientBase.cs
    // and OpenAiCompatibleChatLlmClient.cs, under Compile Remove; Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Azure,
    // outside the solution). It moves into their own libraries when they return to the build.
    private void SetEmbedding(LlmEmbeddingConfiguration configuration) =>
        _draft = _draft with { Embedding = configuration == new LlmEmbeddingConfiguration() ? null : configuration };

    private void SetChatCompletions(LlmChatCompletionsConfiguration configuration) =>
        _draft = _draft with { ChatCompletions = configuration.OutputLimitField is null && configuration.UsePromptCacheKey is null ? null : configuration };

    private void SetModel(string value)
    {
        _model = value;
        if (UsesAzure) _azure!.DeploymentEdited = true;
    }

    /// <summary>Stores the models a model-list read returned, their listing state and the display names the model
    /// field shows.</summary>
    internal void LoadedModels(IReadOnlyList<LlmModel> models)
    {
        Models = models;
        ModelNames = models.DistinctBy(model => model.Id, StringComparer.Ordinal)
            .ToDictionary(model => model.Id, model => model.DisplayName, StringComparer.Ordinal);
        ModelListing = new(SetupModelListingState.Loaded, null);
    }

    /// <summary>Reports that a model-list read is running.</summary>
    internal void ModelListLoading() => ModelListing = new(SetupModelListingState.Loading, null);

    /// <summary>Reports that a model-list read failed, with its message.</summary>
    internal void ModelListFailed(string message) => ModelListing = new(SetupModelListingState.Failed, message);

    /// <summary>A cancelled list load leaves the list as it was last loaded.</summary>
    internal void ModelListCancelled() =>
        ModelListing = new(Models.Count > 0 ? SetupModelListingState.Loaded : SetupModelListingState.NotLoaded, null);

    // OpenAI-compatible Chat, Azure OpenAI and Google Vertex AI use this; they are out of the build
    // (Providers/ChatCompletionsLlmClientBase.cs and OpenAiCompatibleChatLlmClient.cs, under Compile Remove;
    // Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Azure and .LLM.Vertex, outside the solution). It moves into their own
    // libraries when they return to the build.
    /// <inheritdoc />
    protected internal override SetupChoicePage? GetLocalChoices(string fieldId, SetupChoiceQuery query)
    {
        _ = CreateSteps(); // Registers the override field IDs for the current transport.
        if (UsesAzure && AzureEditorDraft.Choices(fieldId) is { } azureChoices) return Page(query, azureChoices);
        return fieldId == "google-authentication" && UsesVertex
            ? Page(query, [new(LlmGoogleAuthenticationMode.ApplicationDefault.ToString(), "Application default credentials"),
                new(LlmGoogleAuthenticationMode.ServiceAccount.ToString(), "Service-account key"),
                new(LlmGoogleAuthenticationMode.ApiKey.ToString(), "API key (express mode)")])
            : fieldId == "output-limit-field" && _draft.Transport is LlmTransport.OpenAiCompatibleChat or LlmTransport.AzureOpenAiChat
                ? Page(query, [new("default", "Default"), new("max_tokens", "max_tokens"), new("max_completion_tokens", "max_completion_tokens")])
            : fieldId == "prompt-cache-key" && _draft.Transport is LlmTransport.OpenAiCompatibleChat or LlmTransport.AzureOpenAiChat ? Page(query, OverrideChoices)
            : _overrideFields.Contains(fieldId) ? Page(query, fieldId.StartsWith("reasoning-level-", StringComparison.Ordinal) ? OverrideChoices : SupportChoices) : null;
    }

    /// <inheritdoc />
    protected override IReadOnlyList<SetupActionDescriptor> CreateActions()
    {
        var actions = new List<SetupActionDescriptor>();
        if (_definition.SignIn is { } signIn)
        {
            actions.Add(new(signIn.ActionId, signIn.DisplayName, SetupActionPurpose.Authenticate,
                SetupSideEffect.Network | SetupSideEffect.BrowserInteraction));
            if (HasSignInToken && DeviceCode is null && BrowserAuthorization is null) actions.Add(SignOutAction);
        }
        if (DeviceCode is not null || BrowserAuthorization is not null)
        {
            actions.Add(ContinueAction);
            actions.Add(CancelAction);
        }
        actions.Add(new("check", UsesApple ? "Check helper and on-device model" : ChecksExternalTool ? "Check CLI and authentication" : UsesEngine ? "Check the engine's models" : "Check authentication and model access",
            SetupActionPurpose.CheckPrerequisites,
            UsesApple ? SetupSideEffect.LocalVerification | SetupSideEffect.ExternalCli : UsesEngine ? SetupSideEffect.LocalVerification : SetupSideEffect.Network | (ChecksExternalTool ? SetupSideEffect.ExternalCli : SetupSideEffect.None),
            ConnectionValidation().IsValid));
        actions.Add(new("test", SetupTask == InferenceTask.Embedding ? "Test selected embedding model" : "Test selected text model", SetupActionPurpose.Test,
            SetupTask == InferenceTask.Embedding
                ? UsesEngine ? SetupSideEffect.LocalVerification : SetupSideEffect.Network | SetupSideEffect.PotentialBilling
                : UsesApple ? SetupSideEffect.LocalVerification | SetupSideEffect.ExternalCli : UsesEngine ? SetupSideEffect.LocalVerification
                    : SetupSideEffect.Network | SetupSideEffect.PotentialBilling | (ChecksExternalTool ? SetupSideEffect.ExternalCli : SetupSideEffect.None),
            ValidateDraft().IsValid));
        return actions.AsReadOnly();
    }

    private static SetupActionDescriptor ContinueAction { get; } =
        new("continue-authorization", "Continue authorization", SetupActionPurpose.ContinueAuthentication, SetupSideEffect.Network);

    private static SetupActionDescriptor CancelAction { get; } =
        new("cancel-authorization", "Cancel authorization", SetupActionPurpose.CancelAuthentication, SetupSideEffect.None);

    private static SetupActionDescriptor SignOutAction { get; } =
        new("sign-out", "Sign out", SetupActionPurpose.SignOut, SetupSideEffect.None);

    /// <summary>Rebuilds <see cref="InferenceSettings.Interaction"/> from the sign-in in progress.</summary>
    internal void RefreshInteraction()
    {
        if (ApplePrerequisite is { } prerequisite)
        {
            Interaction = new SetupExternalPrerequisite(prerequisite,
                new("check", "Recheck on-device model", SetupActionPurpose.CheckPrerequisites,
                    SetupSideEffect.ExternalCli | SetupSideEffect.LocalVerification));
        }
        else if (CliPrerequisite)
        {
            Interaction = new SetupExternalPrerequisite(_definition.SetupSteps.Count > 0
                ? _definition.SetupSteps[0].Instructions : "Install and authenticate the provider's CLI, then recheck.",
                new("check", "Recheck authentication", SetupActionPurpose.CheckPrerequisites,
                    SetupSideEffect.ExternalCli | SetupSideEffect.Network));
        }
        else if (DeviceCode is not null)
        {
            Interaction = new SetupDeviceAuthorization(new(DeviceCode.VerificationUrl), DeviceCode.UserCode, DeviceCode.ExpiresAt, ContinueAction, CancelAction);
        }
        else if (BrowserAuthorization is not null)
        {
            // The attempt-scoped ID lets a renderer retain one-way input for this sign-in only.
            var callback = new SetupTextField(new(_callbackFieldId, "Complete authorization code") { IsRequired = true },
                string.Empty, string.Empty, value => Edit(() => { _callback = value; _editingCallback = true; }));
            Interaction = new SetupBrowserAuthorization(new(BrowserAuthorization.AuthorizeUrl), callback, ContinueAction, CancelAction);
        }
        else
        {
            Interaction = null;
        }
    }

    internal void BeginDeviceAuthorization(LlmDeviceCode code)
    {
        ClearAuthorization();
        DeviceCode = code;
        RefreshInteraction();
    }

    /// <summary>Keeps the device authorization open with the code to poll next.</summary>
    internal void ContinueDeviceAuthorization(LlmDeviceCode code)
    {
        DeviceCode = code;
        RefreshInteraction();
    }

    internal void BeginBrowserAuthorization(LlmAuthorizationSession authorization)
    {
        ClearAuthorization();
        BrowserAuthorization = authorization;
        _callbackFieldId = "authorization-callback-" + Guid.NewGuid().ToString("N");
        RefreshInteraction();
    }

    internal void ClearAuthorization()
    {
        DeviceCode = null; BrowserAuthorization = null; _callback = string.Empty;
        _callbackFieldId = string.Empty; CliPrerequisite = false; ApplePrerequisite = null;
        Interaction = null;
    }

    /// <summary>Clears the draft's sign-in; Save sends a credential Clear. The connection's other values stay.</summary>
    internal void SignOut()
    {
        _draft = _draft with { Credential = null };
        _credentialChange = SetupSecretEditKind.Clear;
        ClearAuthorization();
        Status = Status with
        {
            Authenticated = SetupObservation.Known(false),
            Verified = SetupObservation.Unknown,
            Ready = SetupObservation.Unknown
        };
    }

    /// <summary>Stores a sign-in's credential in these settings; Save commits it.</summary>
    internal void AcceptCredential(string credentialJson)
    {
        _draft = _draft with { Credential = credentialJson };
        _credentialChange = SetupSecretEditKind.Replace;
        Status = Status with
        {
            Authenticated = ChecksExternalTool ? Status.Authenticated : SetupObservation.Unknown,
            Verified = SetupObservation.Unknown,
            Ready = SetupObservation.Unknown
        };
    }

    /// <inheritdoc />
    protected override SetupValidation ValidateDraft()
    {
        List<SetupIssue> issues = [.. ConnectionValidation().Issues];
        if (string.IsNullOrWhiteSpace(_model)) { issues.Add(new("model-required", "Select or enter a model.", "model")); }
        return new(issues.AsReadOnly());
    }

    internal SetupValidation ConnectionValidation()
    {
        var issues = new List<SetupIssue>();
        // Google Vertex AI uses this; Google Vertex AI is out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Vertex,
        // outside the solution). It moves into that provider's own library when the provider returns to the build.
        if (UsesVertex)
        {
            try { _ = CacheStaging(); }
            catch (ArgumentException)
            { return new([new("google-cache-staging-invalid", "Enter a valid staging bucket, or clear both staging fields.", "google-cache-bucket")]); }
        }
        try { RuntimeInputAdmission.Validate(_draft); }
        catch (NotSupportedException error)
        { return new([new("runtime-inputs-unsupported", error.Message)]); }
        if (UsesExecutable)
        {
            if (_draft.Endpoint.IndexOfAny(['\r', '\n', '\0']) >= 0)
            { issues.Add(new("executable-invalid", "Enter an executable name or path, not a shell command.", "executable")); }
        }
        // AWS AgentCore uses this; AWS AgentCore is out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
        // outside the solution). It moves into that provider's own library when the provider returns to the build.
        else if (_draft.Transport != LlmTransport.AwsBedrockAgentCore
            && (!Uri.TryCreate(_draft.Endpoint, UriKind.Absolute, out Uri? endpoint) || endpoint.Scheme is not ("http" or "https")
                || endpoint.UserInfo.Length > 0 || endpoint.Query.Length > 0 || endpoint.Fragment.Length > 0))
        { issues.Add(new("endpoint-invalid", "Use an HTTP(S) base URL without credentials, query or fragment.", "endpoint")); }
        if (KeptApiKey && !UsesAzure && !UsesChatCompletions
            && string.IsNullOrWhiteSpace(Credential.ApiKey) && Credential.SecretHeaders.Count == 0)
        { issues.Add(new("key-required", "An API credential is required.", "api-key")); }
        if (UsesAzure)
        {
            SetupIssue[] azureIssues = _azure!.Validate(_model);
            issues.AddRange(azureIssues);
            if (azureIssues.Length > 0) return new(issues.AsReadOnly());
        }
        // AWS Bedrock, Google Vertex AI and Azure OpenAI use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
        // .LLM.Vertex and .LLM.Azure, outside the solution). It moves into their own libraries when they return to the build.
        if (UsesAws || UsesVertex || UsesAzure)
        {
            if (_validateEnvironment is null) { issues.Add(new("setup-environment-missing", "Register the provider's setup support.")); }
            else { issues.AddRange(_validateEnvironment(CurrentConnection()).Issues); }
        }
        return new(issues.AsReadOnly());
    }

    /// <inheritdoc />
    protected override void OnDraftEdited()
    {
        if (_editingCallback) { _editingCallback = false; return; }
        base.OnDraftEdited();
        ClearAuthorization();
    }

    /// <summary>The connection these settings describe, as their own sign-in and tests use it.</summary>
    internal LlmConnection CurrentConnection()
    {
        LlmConnection current = _draft with
        {
            Version = DraftVersion,
            Endpoint = UsesExecutable && string.IsNullOrWhiteSpace(_draft.Endpoint) ? _definition.DefaultEndpoint : _draft.Endpoint,
            Vertex = UsesVertex ? Vertex with { CacheStaging = CacheStaging() } : _draft.Vertex
        };
        return !UsesAzure ? current : current with
        { Azure = _azure!.Configuration(_model), Credential = _azure.ComposeCredential().Serialize() };
    }

    // Google Vertex AI uses this; Google Vertex AI is out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Vertex,
    // outside the solution). It moves into that provider's own library when the provider returns to the build.
    private LlmVertexCacheStaging? CacheStaging()
    {
        if (_cacheBucket.Length != 0) return new(_cacheBucket, _cachePrefix);
        if (_cachePrefix.Length != 0) throw new ArgumentException("Staging prefixes require a bucket.");
        return null;
    }

    /// <inheritdoc />
    protected internal override LlmSetupChanges CreateChanges()
    {
        LlmConnection draft = CurrentConnection();
        return new(Identity,
        new(draft with { Credential = null, Version = Identity.ExpectedVersion ?? string.Empty }, _model),
        UsesAzure ? _azure!.CredentialChange() : _credentialChange == SetupSecretEditKind.Keep ? SetupSecretEdit.Keep
            : _draft.Credential is null ? SetupSecretEdit.Clear : SetupSecretEdit.Replace(_draft.Credential),
        _original is not null && (_original.Endpoint != _draft.Endpoint || _original.Vertex != draft.Vertex || _original.Azure != draft.Azure)
            || UsesAzure && _azure!.HasCredentialEdits,
        _original is null || _original.Endpoint != _draft.Endpoint || _original.Vertex != draft.Vertex || _original.Azure != draft.Azure || _original.Xai != _draft.Xai || _originalModel != _model
            || _original.ChatCompletions != _draft.ChatCompletions || _original.Embedding != _draft.Embedding || _original.CapabilityOverrides != _draft.CapabilityOverrides
            || !SameModelOverrides(_original.ModelCapabilityOverrides, _draft.ModelCapabilityOverrides)
            || (UsesAzure ? _azure!.HasCredentialEdits : _credentialChange != SetupSecretEditKind.Keep));
    }
}

/// <summary>
/// Opens, acts on and saves LLM connection settings. Sign-in, checks, tests and model lists run against
/// the settings' current values through a provider service that reads its connection from the settings.
/// </summary>
public sealed class LlmSettingsManager : InferenceSettingsManager<LlmSettings, LlmSetupChanges>, IDisposable, IAsyncDisposable
{
    private IReadOnlyDictionary<LlmTransport, ILlmClient>? _clients;
    private IReadOnlyList<ILlmAuthenticator>? _authenticators;
    private IReadOnlyList<ILlmEmbeddingClient>? _embeddingClients;
    private readonly InferenceTask _task;
    // AWS Bedrock, Google Vertex AI and Azure OpenAI use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
    // .LLM.Vertex and .LLM.Azure, outside the solution). It moves into their own libraries when they return to the build.
    private IReadOnlyDictionary<LlmTransport, ILlmSetupEnvironment>? _environments;
    private LlmAgentProviderService? _agents;
    private readonly LlmModelListCache _modelLists;
    private readonly Lock _viewsGate = new();
    private readonly Dictionary<LlmSettings, string> _modelListViews = new(ReferenceEqualityComparer.Instance);
    private readonly LlmOperationLifetime _lifetime = new();

    internal LlmSettingsManager(IReadOnlyDictionary<LlmTransport, ILlmClient> clients, IEnumerable<ILlmAuthenticator> authenticators,
        IReadOnlyDictionary<LlmTransport, ILlmSetupEnvironment> environments, ISetupCommitTarget<LlmSetupChanges> target,
        InferenceTask task, IEnumerable<ILlmEmbeddingClient> embeddingClients, LlmModelListCache modelLists,
        LlmAgentProviderService? agents = null)
        : base(target)
    {
        if (task is not (InferenceTask.TextGeneration or InferenceTask.Embedding))
            throw new ArgumentOutOfRangeException(nameof(task), task, "Setup task must be TextGeneration or Embedding.");
        _task = task;
        _clients = clients;
        _authenticators = [.. authenticators];
        _embeddingClients = [.. embeddingClients];
        _environments = environments;
        _agents = agents;
        _modelLists = modelLists;
    }

    /// <summary>Returns settings for <paramref name="transport"/>, blank or from the saved connection.</summary>
    public Task<LlmSettings> OpenAsync(LlmTransport transport, SetupConfigurationIdentity identity,
        LlmConnection? existing = null, string? modelId = null, CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        ILlmClient client = Client(transport);
        LlmProviderDefinition definition = client.ProviderDefinition;
        Fence(operation.Token);
        LlmTransport actualTransport = client.Transport;
        Fence(operation.Token);
        var settings = new LlmSettings(definition, actualTransport, identity, existing, modelId,
            _environments!.GetValueOrDefault(transport), _task);
        Fence(operation.Token);
        return Task.FromResult(settings);
    }

    /// <inheritdoc />
    public override async Task<SetupActionResult> RunAsync(InferenceSettings settings, string actionId,
        IProgress<SetupProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        SetupActionResult result = await base.RunAsync(settings, actionId, progress, operation.Token).ConfigureAwait(false);
        return IsStopping(operation.Token) ? new(SetupActionState.Cancelled) : result;
    }

    /// <inheritdoc />
    public override async Task<SetupChoicePage> QueryChoicesAsync(InferenceSettings settings, string fieldId,
        SetupChoiceQuery query, CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        SetupChoicePage result = await base.QueryChoicesAsync(settings, fieldId, query, operation.Token).ConfigureAwait(false);
        return IsStopping(operation.Token) ? new([], State: SetupChoiceState.Cancelled) : result;
    }

    /// <inheritdoc />
    public override async Task<SetupCommitResult> SaveAsync(InferenceSettings settings, CancellationToken cancellationToken = default)
    {
        using var operation = _lifetime.Enter(cancellationToken);
        return await base.SaveAsync(settings, operation.Token).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public override async Task<SetupEditResult> LoadModelsAsync(InferenceSettings settings, bool refresh,
        CancellationToken cancellationToken = default)
    {
        if (settings is not LlmSettings llmSettings) return await base.LoadModelsAsync(settings, refresh, cancellationToken).ConfigureAwait(false);
        using var operation = _lifetime.Enter(cancellationToken);
        llmSettings.ModelListLoading();
        try
        {
            await using LlmProviderService service = Service(llmSettings, operation.Token);
            Fence(operation.Token);
            IReadOnlyList<LlmModel> models = refresh
                ? await service.RefreshModelsAsync(llmSettings.Identity.Id, operation.Token).ConfigureAwait(false)
                : await service.ListModelsAsync(llmSettings.Identity.Id, operation.Token).ConfigureAwait(false);
            Fence(operation.Token);
            llmSettings.LoadedModels(models);
            return SetupEditResult.Applied;
        }
        catch (OperationCanceledException)
        {
            llmSettings.ModelListCancelled();
            throw;
        }
        catch (Exception error) when (error is not OperationCanceledException && !IsStopping(operation.Token))
        {
            llmSettings.ModelListFailed(error.Message);
            return new(SetupEditState.Invalid, [new("model-list-failed", error.Message, "models")]);
        }
    }

    /// <inheritdoc />
    protected override async Task<SetupActionResult> RunCoreAsync(LlmSettings settings, SetupActionDescriptor action,
        IProgress<SetupProgress>? progress, CancellationToken cancellationToken)
    {
        Fence(cancellationToken);
        if (action.Id == "sign-out")
        {
            settings.SignOut();
            return SetupActionResult.Completed;
        }
        RuntimeInputAdmission.Validate(settings.CurrentConnection());
        if (action.Id == "test" && settings.SetupTask == InferenceTask.Embedding)
            return await TestEmbeddingAsync(settings, cancellationToken).ConfigureAwait(false);
        await using LlmProviderService service = Service(settings, cancellationToken);
        Fence(cancellationToken);
        switch (action.Id)
        {
            case var id when settings.SignIn is { } signIn && id == signIn.ActionId:
                if (signIn.Flow == LlmProviderSignInFlow.DeviceCode)
                {
                    LlmDeviceCode code = await service.StartDeviceLoginAsync(settings.Transport, cancellationToken).ConfigureAwait(false);
                    Fence(cancellationToken);
                    settings.BeginDeviceAuthorization(code);
                }
                else
                {
                    LlmAuthorizationSession authorization = await service.StartBrowserLoginAsync(settings.Transport, cancellationToken).ConfigureAwait(false);
                    Fence(cancellationToken);
                    settings.BeginBrowserAuthorization(authorization);
                }
                return new(SetupActionState.NeedsInteraction, Interaction: settings.Interaction);
            case "continue-authorization":
                return await ContinueAuthorizationAsync(settings, service, progress, cancellationToken).ConfigureAwait(false);
            case "cancel-authorization":
                settings.ClearAuthorization();
                return SetupActionResult.Completed;
            case "check":
                return await CheckAsync(settings, service, cancellationToken).ConfigureAwait(false);
            case "test":
                return await TestAsync(settings, service, cancellationToken).ConfigureAwait(false);
            default:
                return new(SetupActionState.Unavailable);
        }
    }

    /// <inheritdoc />
    protected override async Task<SetupChoicePage> QueryProviderChoicesAsync(LlmSettings settings, string fieldId,
        SetupChoiceQuery query, CancellationToken cancellationToken)
    {
        Fence(cancellationToken);
        RuntimeInputAdmission.Validate(settings.CurrentConnection());
        ILlmSetupEnvironment? environment = _environments!.GetValueOrDefault(settings.Transport);
        switch (fieldId)
        {
            // AWS Bedrock and AgentCore use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
            // outside the solution). It moves into that provider's own library when the provider returns to the build.
            case "aws-profile" when environment is not null:
                var profiles = await environment.GetProfilesAsync(cancellationToken).ConfigureAwait(false);
                Fence(cancellationToken);
                return InferenceSettings.Page(query, profiles);
            case "aws-region" when environment is not null:
                var regions = await environment.GetRegionsAsync(settings.AwsProfile, cancellationToken).ConfigureAwait(false);
                Fence(cancellationToken);
                return InferenceSettings.Page(query, regions);
            case "model":
                {
                    // A connection that runs only on its own sign-in's token lists models with that token, never through
                    // its command-line tool's login.
                    if (settings.MissingSignInToken is { } signInIssue)
                    {
                        return new([], State: SetupChoiceState.Unavailable, Issues: [signInIssue]);
                    }
                    await using LlmProviderService service = Service(settings, cancellationToken);
                    Fence(cancellationToken);
                    LlmProviderCapabilities capabilities = await service.GetCapabilitiesAsync(settings.Identity.Id, cancellationToken).ConfigureAwait(false);
                    Fence(cancellationToken);
                    if ((capabilities.SupportsModelListing == InferenceSupport.Unsupported))
                    {
                        return new([], State: SetupChoiceState.Unavailable,
                            Issues: [new("manual-model", "This connection requires manual model entry.", "model", Severity: SetupIssueSeverity.Warning)]);
                    }
                    // The cached list serves an ordinary query; only an explicit refresh asks the provider again.
                    IReadOnlyList<LlmModel> models = query.Refresh
                        ? await service.RefreshModelsAsync(settings.Identity.Id, cancellationToken).ConfigureAwait(false)
                        : await service.ListModelsAsync(settings.Identity.Id, cancellationToken).ConfigureAwait(false);
                    Fence(cancellationToken);
                    settings.ModelNames = models.DistinctBy(model => model.Id, StringComparer.Ordinal)
                        .ToDictionary(model => model.Id, model => model.DisplayName, StringComparer.Ordinal);
                    return InferenceSettings.Page(query, models.Select(model => new SetupChoice(model.Id, model.DisplayName, model.AvailabilityReason ?? model.OwnedBy)
                    { Tags = ModelTags(model) })
                        .OrderBy(choice => choice.Value, StringComparer.Ordinal));
                }
            default:
                return new([], State: SetupChoiceState.Unavailable);
        }
    }

    /// <summary>The model's chips: its context size, and Images and Thinking when its capabilities support them.</summary>
    private static string[] ModelTags(LlmModel model)
    {
        if (model.Capabilities is not { } capabilities) return [];
        var tags = new List<string>();
        if (model.MaxContextTokens is { } context) tags.Add(string.Create(CultureInfo.InvariantCulture, $"{context / 1000}K context"));
        if (capabilities.SupportsPromptImages == InferenceSupport.Supported) tags.Add("Images");
        if (capabilities.SupportsReasoning == InferenceSupport.Supported) tags.Add("Thinking");
        return [.. tags];
    }

    private async Task<SetupActionResult> ContinueAuthorizationAsync(LlmSettings settings, LlmProviderService service,
        IProgress<SetupProgress>? progress, CancellationToken token)
    {
        if (settings.DeviceCode is { } code)
        {
            progress?.Report(new("authorizing", "Waiting for device authorization."));
            Fence(token);
            try
            {
                await Task.Delay(TimeSpan.FromSeconds(Math.Max(1, code.IntervalSeconds)), token).ConfigureAwait(false);
                Fence(token);
                await service.CompleteDeviceLoginAsync(settings.Transport, settings.Identity.Id, code.DeviceAuthId,
                    code.UserCode, LlmSettings.DraftVersion, token).ConfigureAwait(false);
            }
            catch (LlmAuthPendingException pending)
            {
                Fence(token);
                settings.ContinueDeviceAuthorization(code.AfterPending(pending));
                return new(SetupActionState.NeedsInteraction, Interaction: settings.Interaction);
            }
        }
        else if (settings.BrowserAuthorization is { } authorization)
        {
            await service.CompleteBrowserLoginAsync(settings.Identity.Id, authorization, settings.AuthorizationCallback,
                LlmSettings.DraftVersion, token).ConfigureAwait(false);
        }
        else { return new(SetupActionState.Unavailable); }
        Fence(token);
        settings.ClearAuthorization();
        settings.Status = settings.Status with { Authenticated = SetupObservation.Known(true) };
        return SetupActionResult.Completed;
    }

    private async Task<SetupActionResult> CheckAsync(LlmSettings settings, LlmProviderService service, CancellationToken token)
    {
        Fence(token);
        settings.Status = settings.Status with { Authenticated = SetupObservation.Unknown, Verified = SetupObservation.Unknown };
        if (settings.ChecksExternalTool) return await CheckCliAsync(settings, service, token).ConfigureAwait(false);
        LlmProviderCapabilities capabilities = await service.GetCapabilitiesAsync(settings.Identity.Id, token).ConfigureAwait(false);
        Fence(token);
        if ((capabilities.SupportsModelListing == InferenceSupport.Unsupported))
        {
            return new(SetupActionState.Unavailable, [new("explicit-test-required", "This provider requires an explicit inference test to confirm remote access.")]);
        }
        await service.RefreshModelsAsync(settings.Identity.Id, token).ConfigureAwait(false);
        Fence(token);
        settings.Status = settings.Status with
        {
            Authenticated = SetupObservation.Known(true),
            // Google Vertex AI and Azure OpenAI use this; they are out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Vertex
            // and Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Azure, outside the solution). It moves into their own
            // libraries when they return to the build.
            Verified = settings.Transport is LlmTransport.GoogleVertexAi or LlmTransport.AzureOpenAiResponses or LlmTransport.AzureOpenAiChat
                ? SetupObservation.Unknown : SetupObservation.Known(true)
        };
        settings.CliPrerequisite = false;
        settings.RefreshInteraction();
        return SetupActionResult.Completed;
    }

    /// <summary>
    /// Checks a CLI provider's tool and sign-in. A missing tool, or a signed-out tool with no sign-in action of its own,
    /// shows the provider's prerequisite; a signed-out tool with a sign-in action completes so its sign-in is offered.
    /// </summary>
    private async Task<SetupActionResult> CheckCliAsync(LlmSettings settings, LlmProviderService service, CancellationToken token)
    {
        settings.Status = settings.Status with { Installed = SetupObservation.Unknown };
        ExternalAuthenticationState state = await service.CheckAuthenticationAsync(settings.Identity.Id, token).ConfigureAwait(false);
        Fence(token);
        bool installed = state != ExternalAuthenticationState.NotInstalled;
        // A connection that runs only on its own sign-in's token is signed in only through that token; the tool's own
        // login is not used.
        bool signedIn = state == ExternalAuthenticationState.SignedIn
            && (!settings.RequiresSignInToken || settings.HasSignInToken);
        settings.Status = settings.Status with
        {
            Installed = SetupObservation.Known(installed),
            Authenticated = SetupObservation.Known(signedIn),
            Verified = SetupObservation.Known(signedIn)
        };
        settings.CliPrerequisite = !installed || !signedIn && !settings.HasSignInAction;
        settings.RefreshInteraction();
        return settings.CliPrerequisite ? new(SetupActionState.NeedsInteraction, Interaction: settings.Interaction) : SetupActionResult.Completed;
    }

    private async Task<SetupActionResult> TestAsync(LlmSettings settings, LlmProviderService service, CancellationToken token)
    {
        Fence(token);
        settings.Status = settings.Status with { Ready = SetupObservation.Unknown };
        bool completed;
        var reply = new System.Text.StringBuilder();
        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        // AWS AgentCore uses this; AWS AgentCore is out of the build (Connect/src/LLM/Darkspyre.Inference.Connect.LLM.Bedrock,
        // outside the solution). It moves into that provider's own library when the provider returns to the build.
        if (settings.Transport == LlmTransport.AwsBedrockAgentCore && Client(settings.Transport) is ILlmAgentClient agent)
        {
            await using ILlmAgentSession session = await agent.StartSessionAsync(settings.Identity.Id, settings.CurrentConnection(), new()
            {
                ModelId = settings.ModelId,
                Runtime = new() { WorkingDirectory = string.Empty, Policy = new LlmAgentHostRuntimePolicy { Sandbox = LlmAgentSandboxMode.ReadOnly } },
                ToolHandler = (_, _) => throw new NotSupportedException("Setup tests grant no host tools.")
            }, _ => Task.FromResult(settings.CurrentConnection()), token).ConfigureAwait(false);
            Fence(token);
            completed = false;
            await foreach (LlmAgentEvent item in session.RunTurnAsync(new()
            { Input = [new LlmAgentTextContent("Reply with OK. Do not use tools.")] }, token).ConfigureAwait(false))
            {
                Fence(token);
                if (item is LlmAgentTextDeltaEvent delta) { reply.Append(delta.Delta); }
                if (item is LlmAgentTurnCompletedEvent done) { completed = done.Status == LlmAgentTurnStatus.Completed; }
            }
        }
        else
        {
            LlmChatResult result = await service.CompleteAsync(settings.Identity.Id, new()
            { ModelId = settings.ModelId, Messages = [new LlmChatMessage("user", "Reply with OK.")] }, token).ConfigureAwait(false);
            Fence(token);
            completed = result.Status == LlmCompletionStatus.Completed
                || settings.UsesApple && result.Status == LlmCompletionStatus.Unknown && !string.IsNullOrWhiteSpace(result.Text);
            reply.Append(result.Text);
        }
        TimeSpan elapsed = System.Diagnostics.Stopwatch.GetElapsedTime(started);
        Fence(token);
        settings.Status = settings.Status with { Ready = SetupObservation.Known(completed), Verified = SetupObservation.Known(completed) };
        if (!completed) return new(SetupActionState.Failed, [new("test-incomplete", "The provider did not complete the test.")]) { Elapsed = elapsed };
        string text = reply.ToString().Trim();
        string name = settings.ModelNames.GetValueOrDefault(settings.ModelId) ?? settings.ModelId;
        return new(SetupActionState.Completed)
        {
            Message = $"{name} answered \"{(text.Length > 120 ? text[..120] : text)}\"",
            Elapsed = elapsed
        };
    }

    private async Task<SetupActionResult> TestEmbeddingAsync(LlmSettings settings, CancellationToken token)
    {
        Fence(token);
        settings.Status = settings.Status with { Ready = SetupObservation.Unknown };
        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        await using var service = new LlmEmbeddingProviderService(new SettingsSource(settings, this), _embeddingClients!, _authenticators!);
        await service.EmbedAsync(settings.Identity.Id, new()
        {
            ModelId = settings.ModelId,
            Inputs = [new TextEmbeddingInput("Embedding setup test.")],
            Kind = EmbeddingInputKind.Document
        }, token).ConfigureAwait(false);
        Fence(token);
        TimeSpan elapsed = System.Diagnostics.Stopwatch.GetElapsedTime(started);
        settings.Status = settings.Status with { Ready = SetupObservation.Known(true), Verified = SetupObservation.Known(true) };
        string name = settings.ModelNames.GetValueOrDefault(settings.ModelId) ?? settings.ModelId;
        return new(SetupActionState.Completed) { Message = $"Embedding test succeeded for {name}.", Elapsed = elapsed };
    }

    private ILlmClient Client(LlmTransport transport) => _clients!.TryGetValue(transport, out ILlmClient? client)
        ? client
        : throw new NotSupportedException($"No LLM client is registered for transport {transport}.");

    /// <summary>A provider service whose one connection is these settings' current connection.</summary>
    private LlmProviderService Service(LlmSettings settings, CancellationToken token)
    {
        Fence(token);
        string view;
        lock (_viewsGate)
        {
            if (!_modelListViews.TryGetValue(settings, out view!))
                _modelListViews.Add(settings, view = Guid.NewGuid().ToString("N"));
        }
        return new(new SettingsSource(settings, this), [Client(settings.Transport)], _authenticators!,
            () => Fence(token), _modelLists, view);
    }

    private sealed class SettingsSource(LlmSettings settings, LlmSettingsManager owner) : ILlmConnectionSource
    {
        public Task<LlmConnection?> GetConnectionAsync(string connectionId, CancellationToken cancellationToken = default)
        {
            owner.Fence(cancellationToken);
            return Task.FromResult(connectionId == settings.Identity.Id ? settings.CurrentConnection() : null);
        }

        public Task SaveCredentialAsync(string connectionId, string credentialJson, string expectedVersion, CancellationToken cancellationToken = default)
        {
            owner.Fence(cancellationToken);
            if (connectionId != settings.Identity.Id || expectedVersion != LlmSettings.DraftVersion)
            {
                throw new InvalidOperationException("The sign-in does not belong to these settings.");
            }
            settings.AcceptCredential(credentialJson);
            return Task.CompletedTask;
        }
    }

    private void Fence(CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        try { _lifetime.ThrowIfStopping(); }
        catch (ObjectDisposedException error) { throw new OperationCanceledException("The LLM settings owner is retiring.", error, token); }
    }

    private bool IsStopping(CancellationToken token)
    {
        if (token.IsCancellationRequested) return true;
        try { _lifetime.ThrowIfStopping(); return false; }
        catch (ObjectDisposedException) { return true; }
    }

    /// <summary>Retires the manager and blocks until in-flight operations finish.</summary>
    public void Dispose() => Retire().GetAwaiter().GetResult();
    /// <summary>Retires the manager once in-flight operations finish.</summary>
    public ValueTask DisposeAsync() => new(Retire());
    private Task Retire() => _lifetime.RetireAsync(() =>
    {
        _clients = null; _authenticators = null; _environments = null; _embeddingClients = null;
        lock (_viewsGate)
        {
            foreach (string view in _modelListViews.Values) _modelLists.RetireView(view);
            _modelListViews.Clear();
        }
        Interlocked.Exchange(ref _agents, null);
        DetachCommitTarget();
        return Task.CompletedTask;
    });
}
