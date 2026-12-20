using Darkspyre.Inference.Common;
using System.Collections.Frozen;
using System.IO.Compression;
using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Darkspyre.Inference.Common.LLM;
using Darkspyre.Inference.Connect.LLM.Internal;

using LlmReasoningLevel = Darkspyre.Inference.Common.LLM.LlmReasoningLevel;

namespace Darkspyre.Inference.Connect.LLM.Providers;

/// <summary>Direct ChatGPT subscription transport; never reads CLI credentials.</summary>
internal sealed class OpenAiCodexLlmClient(HttpClient http)
    : ResponsesLlmClientBase(http), ILlmAccountUsageClient, ILlmCatalogCapabilities, ICodexEntryOwner, IDisposable
{
    internal const string DefaultEndpoint = "https://chatgpt.com/backend-api/codex";
    private const string CodexCompatibilityVersion = "0.179.0";

    /// <summary>The CLI's enrollment link for security access; the catalog carries no field for it (7.2, comment 21185).</summary>
    private const string SecurityAccessEnrollmentUrl = "https://chatgpt.com/admin/status-and-access";

    /// <summary>How long an idle entry survives before the lazy sweep removes it (7.4).</summary>
    private static readonly TimeSpan IdleLifetime = TimeSpan.FromMinutes(5);

    private readonly object _entriesGate = new();
    private readonly Dictionary<CodexEntryKey, CodexEntry> _entries = [];

    public override LlmTransport Transport => LlmTransport.OpenAiCodex;

    protected override bool SupportsResourcePreparation => true;

    protected override LlmAccountUsageSnapshot? ObserveAccountUsage(HttpResponseMessage response) =>
        CodexRateLimitHeaders.Parse(response.Headers,
            (response.Content as CodexRequestContent)?.HandshakeAt ?? DateTimeOffset.UtcNow);

    protected override async Task ThrowIfUnsuccessfulAsync(HttpResponseMessage response, LlmCredential? credential,
        IReadOnlyList<string> secrets, CancellationToken cancellationToken)
    {
        try
        {
            await base.ThrowIfUnsuccessfulAsync(response, credential, secrets, cancellationToken).ConfigureAwait(false);
        }
        catch (LlmProviderException failure) when ((CodexRateLimitHeaders.FailureLimit(response.Headers, DateTimeOffset.UtcNow)
            ?? (response.StatusCode == HttpStatusCode.TooManyRequests ? new LlmLimitFact(LlmLimitKind.Rate, null) : null)) is { } limit)
        {
            throw new LlmProviderException(failure.Message, failure.Transport, failure.StatusCode, failure.ProviderCode,
                failure.RequestId, failure.RetryAfter, failure.SanitizedResponseBody, failure.InnerException,
                failure.IsContextOverflow, failure.IsResponseStreamInterrupted)
            {
                Limit = limit,
                ShouldRetry = failure.ShouldRetry,
                Usage = failure.Usage,
                ReportedInputTokens = failure.ReportedInputTokens,
                ReportedContextLimit = failure.ReportedContextLimit,
                RefusedSettings = failure.RefusedSettings
            };
        }
    }

    protected override LlmAccountUsageSnapshot? ObserveStreamUsage(string? type, JsonElement root) =>
        type == "codex.rate_limits" ? CodexAccountUsageParser.ParseRateLimitEvent(root, DateTimeOffset.UtcNow) : null;

    protected override string? ObserveModelListVersion(HttpResponseMessage response) =>
        response.Headers.TryGetValues("x-models-etag", out IEnumerable<string>? values)
            ? values.FirstOrDefault(value => !string.IsNullOrWhiteSpace(value))
            : null;

    protected override string? ObserveModelListVersion(string? type, JsonElement root) =>
        type is "response.metadata" or "codex.response.metadata"
        && root.TryGetProperty("headers", out JsonElement headers) && headers.ValueKind == JsonValueKind.Object
            ? LlmJson.GetString(headers, "x-models-etag") is { Length: > 0 } etag ? etag : null
            : null;

    /// <inheritdoc />
    public override ILlmContinuationCodec? ContinuationCodec => CodexReplay.Codec;

    /// <summary>The encrypted reasoning and compaction state, counted as Codex does and removed from the counted text.</summary>
    protected override long CountEncryptedState(JsonArray input)
    {
        long cipherTokens = 0;
        foreach (JsonObject item in input.OfType<JsonObject>())
        {
            if (item["type"]?.GetValue<string>() is not ("reasoning" or "compaction" or "compaction_summary")
                || item["encrypted_content"] is not { } cipher) continue;
            // Codex 0.179.0 estimates decoded bytes minus fixed framing, then four bytes per token.
            // A CLR string's int length keeps both multiplications below long overflow.
            long bytes = Math.Max(0, cipher.GetValue<string>().Length * 3L / 4 - 650);
            cipherTokens = checked(cipherTokens + (bytes + 3) / 4);
            item.Remove("encrypted_content");
        }
        return cipherTokens;
    }

    /// <summary>Codex determines terminal state from the SSE type without requiring response.status.</summary>
    protected override string? TerminalStatusFromEvent(JsonElement eventRoot) => CodexStreamEvents.TerminalStatus(eventRoot);

    public override LlmProviderDefinition ProviderDefinition => CodexDefinition.Value;

    protected override LlmProviderCapabilities DefaultCapabilities { get; } = new()
    {
        OutputLimitEnforcement = Common.LLM.LlmOutputLimitEnforcement.Unknown,
        SupportsStreaming = InferenceSupport.Supported,
        SupportsReasoningText = InferenceSupport.Supported,
        SupportsStreamingUsage = InferenceSupport.Supported,
        SupportsModelListing = InferenceSupport.Supported,
        SupportsAccountUsage = InferenceSupport.Supported,
        PromptCache = PromptCaching.Automatic,
        SupportsJsonSchema = InferenceSupport.Supported,
        // No catalog observation means unknown effort support, not a transport-wide model allowlist.
        ReasoningLevels = LlmReasoningEffort.Levels(),
        SupportsToolUse = InferenceSupport.Supported,
        HostedTools = new[] { LlmHostedToolKind.ImageGeneration, LlmHostedToolKind.WebSearch }.ToFrozenSet(),
        Tools = new()
        {
            ChoiceModes = new[] { LlmToolChoiceMode.Auto, LlmToolChoiceMode.None, LlmToolChoiceMode.Required, LlmToolChoiceMode.Specific }.ToFrozenSet(),
            SupportsParallelCalls = InferenceSupport.Supported,
            SupportsParallelCallControl = InferenceSupport.Supported,
            SupportsArgumentStreaming = InferenceSupport.Supported
        },
        SupportsAgentSessions = InferenceSupport.Supported,
        SupportsAgentToolUse = InferenceSupport.Supported,
        SupportsAgentTurnInstructions = InferenceSupport.Supported,
        Agent = ManagedAbilities,
        SupportsPromptImages = InferenceSupport.Supported,
        SupportsPromptDocuments = InferenceSupport.Supported,
        RichContentSupported = RichContentRoutes.Responses
    };

    public override LlmProviderCapabilities GetCapabilities(LlmConnection connection, string? modelId = null)
    {
        ValidateConnection(connection);
        LlmProviderCapabilities capabilities = base.GetCapabilities(connection, modelId);
        JsonElement? entry = ILlmCatalogCapabilities.EntryFor(connection, modelId);
        bool? supportsImages = CatalogSupportsImages(entry);
        InferenceSupport? toolImages = LlmCapabilityOverrideLookup.Overrides(connection, modelId,
            overrides => overrides.SupportsToolResultImages) ? null : supportsImages switch
            {
                true => InferenceSupport.Supported,
                false => InferenceSupport.Unsupported,
                _ => InferenceSupport.Unknown
            };
        return capabilities with
        {
            SupportsTopK = InferenceSupport.Unsupported,
            SupportsSeed = InferenceSupport.Unsupported,
            SupportsPresencePenalty = InferenceSupport.Unsupported,
            SupportsFrequencyPenalty = InferenceSupport.Unsupported,
            MaxStopSequences = 0,
            SupportsJsonObject = InferenceSupport.Unsupported,
            SupportsReasoningText = !LlmCapabilityOverrideLookup.Overrides(connection, modelId,
                overrides => overrides.SupportsReasoningText)
                    ? CatalogSupportsReasoningText(entry) switch
                    {
                        true => InferenceSupport.Supported,
                        false => InferenceSupport.Unsupported,
                        _ => capabilities.SupportsReasoningText
                    }
                    : capabilities.SupportsReasoningText,
            SupportsPromptImages = !LlmCapabilityOverrideLookup.Overrides(connection, modelId,
                overrides => overrides.SupportsPromptImages)
                    ? supportsImages switch
                    {
                        true => InferenceSupport.Supported,
                        false => InferenceSupport.Unsupported,
                        _ => capabilities.SupportsPromptImages
                    }
                    : capabilities.SupportsPromptImages,
            RichContentSupported = capabilities.RichContentSupported.Restrict(toolImages, null),
            Agent = capabilities.Agent with
            {
                RichContentSupported = capabilities.Agent.RichContentSupported.Restrict(toolImages, null)
            },
            ReasoningLevels = !LlmCapabilityOverrideLookup.Overrides(connection, modelId, overrides => overrides.ReasoningLevels)
                && CatalogLevels(entry) is { } catalog
                    ? catalog
                    : capabilities.ReasoningLevels,
            ServiceTiers = CatalogServiceTiers(entry) ?? capabilities.ServiceTiers,
            SecurityAccess = CatalogSecurityAccess(connection, entry)
        };
    }

    /// <summary>The tiers a Codex entry offers. An entry whose <c>service_tiers</c> lists <c>priority</c> offers Fast
    /// beside Standard; the menu's existing tier row then appears, starting at Auto, which sends nothing (7.2).</summary>
    private static FrozenSet<LlmServiceTier>? CatalogServiceTiers(JsonElement? entry) =>
        entry is { } model && model.TryGetProperty("service_tiers", out JsonElement tiers) && tiers.ValueKind == JsonValueKind.Array
        && tiers.EnumerateArray().Any(tier => tier.ValueKind == JsonValueKind.Object && LlmJson.GetString(tier, "id") == "priority")
            ? new[] { LlmServiceTier.Standard, LlmServiceTier.Fast }.ToFrozenSet()
            : null;

    /// <summary>The security-access offer for a Codex entry (7.2). Null when the entry says nothing, unless no entry on
    /// the connection offers it, when every entry is filled with <see cref="LlmSecurityAccessState.NotOffered"/>.</summary>
    private static LlmSecurityAccess? CatalogSecurityAccess(LlmConnection connection, JsonElement? entry)
    {
        LlmSecurityAccess? own = OwnSecurityAccess(entry);
        if (own is not null) { return own; }
        bool anyOffered = connection.Catalog?.Any(model => OwnSecurityAccess(model.CatalogEntry) is not null) ?? false;
        return anyOffered ? null
            : new LlmSecurityAccess("Daybreak", LlmSecurityAccessState.NotOffered, false, SecurityAccessEnrollmentUrl);
    }

    /// <summary>The security-access state a Codex entry declares on its own, or null when its metadata names none. An
    /// explicit <c>daybreak_availability</c> wins over the accepted-program list; a missing, default or unrecognised
    /// value maps to Available only when the list advertises Daybreak (7.2 (3)).</summary>
    private static LlmSecurityAccess? OwnSecurityAccess(JsonElement? entry)
    {
        if (entry is not { ValueKind: JsonValueKind.Object } model
            || !model.TryGetProperty("available_access_programs", out JsonElement programs)
            || programs.ValueKind != JsonValueKind.Object)
        {
            return null;
        }
        bool cyberHasDaybreak = false;
        bool cyberHasStandard = false;
        if (programs.TryGetProperty("cyber", out JsonElement cyber) && cyber.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement program in cyber.EnumerateArray())
            {
                switch (program.ValueKind == JsonValueKind.String ? program.GetString() : null)
                {
                    case "daybreak_blue" or "daybreak_red": cyberHasDaybreak = true; break;
                    case "standard": cyberHasStandard = true; break;
                }
            }
        }
        LlmSecurityAccessState? state = LlmJson.GetString(programs, "daybreak_availability") switch
        {
            "available" => LlmSecurityAccessState.Available,
            "enrollment_required" => LlmSecurityAccessState.EnrollmentRequired,
            "unavailable_for_model" => LlmSecurityAccessState.UnavailableForModel,
            _ => cyberHasDaybreak ? LlmSecurityAccessState.Available : null
        };
        return state is { } offered
            ? new LlmSecurityAccess("Daybreak", offered, cyberHasDaybreak && !cyberHasStandard, SecurityAccessEnrollmentUrl)
            : null;
    }

    /// <summary>The Daybreak level a Codex entry advertises in its accepted-program list, or null. An empty list
    /// advertises nothing and is distinct from missing metadata (7.3).</summary>
    private static string? AdvertisedDaybreakLevel(JsonElement? entry)
    {
        if (entry is not { ValueKind: JsonValueKind.Object } model
            || !model.TryGetProperty("available_access_programs", out JsonElement programs)
            || programs.ValueKind != JsonValueKind.Object
            || !programs.TryGetProperty("cyber", out JsonElement cyber) || cyber.ValueKind != JsonValueKind.Array)
        {
            return null;
        }
        bool blue = false;
        bool red = false;
        foreach (JsonElement program in cyber.EnumerateArray())
        {
            if (program.ValueKind != JsonValueKind.String) { continue; }
            if (program.GetString() == "daybreak_blue") { blue = true; }
            else if (program.GetString() == "daybreak_red") { red = true; }
        }
        return blue ? "daybreak_blue" : red ? "daybreak_red" : null;
    }

    private static bool CyberListsStandard(JsonElement? entry) =>
        entry is { ValueKind: JsonValueKind.Object } model
        && model.TryGetProperty("available_access_programs", out JsonElement programs) && programs.ValueKind == JsonValueKind.Object
        && programs.TryGetProperty("cyber", out JsonElement cyber) && cyber.ValueKind == JsonValueKind.Array
        && cyber.EnumerateArray().Any(program => program.ValueKind == JsonValueKind.String && program.GetString() == "standard");

    private static bool? CatalogSupportsReasoningText(JsonElement? entry) =>
        entry is { ValueKind: JsonValueKind.Object } model
        && model.TryGetProperty("supports_reasoning_summary_parameter", out JsonElement supported)
        && supported.ValueKind is JsonValueKind.True or JsonValueKind.False
            ? supported.GetBoolean()
            : null;

    private static bool? CatalogSupportsImages(JsonElement? entry) =>
        entry is { ValueKind: JsonValueKind.Object } model
        && model.TryGetProperty("input_modalities", out JsonElement modalities)
        && modalities.ValueKind == JsonValueKind.Array
        && modalities.EnumerateArray().All(modality => modality.ValueKind == JsonValueKind.String)
            ? modalities.EnumerateArray().Any(modality => modality.GetString() == "image")
            : null;

    /// <summary>
    /// The levels a Codex catalog entry lists in <c>supported_reasoning_levels</c>, or null when the entry is absent
    /// or does not list them. An effort Connect has no level for is left out.
    /// </summary>
    internal static IReadOnlySet<LlmReasoningLevel>? CatalogLevels(JsonElement? entry)
    {
        if (entry is not { } model
            || !model.TryGetProperty("supported_reasoning_levels", out JsonElement presets)
            || presets.ValueKind != JsonValueKind.Array)
        {
            return null;
        }

        var levels = new HashSet<LlmReasoningLevel>();
        foreach (JsonElement preset in presets.EnumerateArray())
        {
            LlmReasoningLevel? level = (preset.ValueKind == JsonValueKind.Object ? LlmJson.GetString(preset, "effort") : null) switch
            {
                "none" => LlmReasoningLevel.None,
                "minimal" => LlmReasoningLevel.Minimal,
                "low" => LlmReasoningLevel.Low,
                "medium" => LlmReasoningLevel.Medium,
                "high" => LlmReasoningLevel.High,
                "xhigh" => LlmReasoningLevel.ExtraHigh,
                "max" => LlmReasoningLevel.Maximum,
                _ => null
            };
            if (level is { } known)
            {
                levels.Add(known);
            }
        }
        return levels.ToFrozenSet();
    }

    protected override JsonObject BuildPayload(
        LlmConnection connection, LlmChatRequest request, LlmStructuredOutputEnforcement? enforcement, bool stream,
        LlmResourcePreparation? resources = null)
    {
        var instructions = new List<string>();
        if (request.Instructions is not null)
        {
            instructions.Add(request.Instructions);
        }
        // An instruction message's state and tool exchanges are dropped; only its text is sent (6.2 R43).
        foreach (var message in request.Messages.Where(message => message.Role is "system" or "developer"))
        {
            instructions.Add(message.Content);
        }
        LlmChatRequest projected = request with
        {
            Messages = [.. request.Messages.Where(message => message.Role is not ("system" or "developer"))]
        };
        if (request.StructuredOutput is { } structured && enforcement != LlmStructuredOutputEnforcement.ProviderJsonSchema)
        {
            // Without a JSON-schema format the model learns the answer's shape from the instructions.
            instructions.Add(StructuredOutput.Guidance(structured.Schema));
        }
        JsonObject payload = base.BuildPayload(connection, projected, enforcement, stream, resources);
        payload["instructions"] = string.Join("\n\n", instructions);
        ApplyCatalogRequestDefaults(connection, request, payload);
        return payload;
    }

    /// <summary>Adds the model's default effort and answer length, and the security-access selection, after the base
    /// payload (7.3). A session's chosen level and tier still win, and the saved security-access choice is unchanged.</summary>
    private void ApplyCatalogRequestDefaults(LlmConnection connection, LlmChatRequest request, JsonObject payload)
    {
        JsonElement? entry = ILlmCatalogCapabilities.EntryFor(connection, request.ModelId);
        LlmProviderCapabilities capabilities = GetCapabilities(connection, request.ModelId);

        if (request.ReasoningLevel is null
            && capabilities.SupportsReasoning != InferenceSupport.Unsupported
            && CatalogDefaultLevel(entry) is { } defaultLevel)
        {
            payload["reasoning"] ??= new JsonObject();
            payload["reasoning"]!["effort"] = LlmReasoningEffort.OpenAiWord(defaultLevel);
        }

        if (entry is { } model && model.TryGetProperty("support_verbosity", out JsonElement supports)
            && supports.ValueKind == JsonValueKind.True
            && LlmJson.GetString(model, "default_verbosity") is { Length: > 0 } verbosity)
        {
            payload["text"] ??= new JsonObject();
            payload["text"]!["verbosity"] = verbosity;
        }

        if (SecurityAccessCyber(capabilities.SecurityAccess, request.SecurityAccess, entry) is { } cyber)
        {
            payload["access_programs"] = new JsonObject { ["cyber"] = cyber };
        }
    }

    /// <summary>The model's default effort word, mapped from <c>default_reasoning_level</c>, or null when absent or
    /// unknown.</summary>
    private static LlmReasoningLevel? CatalogDefaultLevel(JsonElement? entry) =>
        entry is { } model ? LlmJson.GetString(model, "default_reasoning_level") switch
        {
            "none" => LlmReasoningLevel.None,
            "minimal" => LlmReasoningLevel.Minimal,
            "low" => LlmReasoningLevel.Low,
            "medium" => LlmReasoningLevel.Medium,
            "high" => LlmReasoningLevel.High,
            "xhigh" => LlmReasoningLevel.ExtraHigh,
            "max" => LlmReasoningLevel.Maximum,
            _ => null
        } : null;

    /// <summary>The <c>access_programs.cyber</c> value a request sends, or null when it sends none (7.3).</summary>
    private static string? SecurityAccessCyber(LlmSecurityAccess? offer, bool? choice, JsonElement? entry)
    {
        string? advertised = AdvertisedDaybreakLevel(entry);
        // A required-Daybreak model sends its advertised level whatever the saved ordinary-model choice.
        if (offer is { State: LlmSecurityAccessState.Available, Required: true }) { return advertised; }
        return choice switch
        {
            true => advertised,
            false => CyberListsStandard(entry) ? "standard" : null,
            _ => null
        };
    }

    protected override bool ReasonsByDefault(LlmConnection connection, string modelId) =>
        GetCapabilities(connection, modelId).SupportsReasoning != InferenceSupport.Unsupported;

    protected override void ApplyRequestHeaders(
        HttpRequestMessage message, LlmConnection connection, LlmChatRequest request)
    {
        ApplyCodexHeaders(message, connection);
        message.Headers.Accept.Clear();
        message.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("text/event-stream"));
        message.Headers.TryAddWithoutValidation("OpenAI-Beta", "responses=experimental");
        if (request.ConversationKey is { Length: > 0 } key)
        {
            message.Headers.Add("session-id", key);
        }
    }

    public override async Task<LlmModelListing> ListModelsAsync(
        LlmConnection connection, CancellationToken cancellationToken = default)
    {
        if ((GetCapabilities(connection).SupportsModelListing == InferenceSupport.Unsupported)) { return new([], false, []); }
        using var consumption = SdkHttpConsumption.Enter(Http, cancellationToken); cancellationToken = consumption.Token;
        var result = new List<LlmModel>();
        string? providerVersion = null;
        {
            using var request = new HttpRequestMessage(HttpMethod.Get,
                ProviderHttp.BuildUri(connection, $"models?client_version={CodexCompatibilityVersion}"));
            ApplyCodexHeaders(request, connection);
            using var response = await Http.SendAsync(request, cancellationToken);
            LlmCredential? credential = LlmCredential.Parse(connection.Credential);
            string[] secrets = request.Headers.SelectMany(header => header.Value).ToArray();
            await ProviderHttp.ThrowIfUnsuccessfulAsync(response, Transport, credential,
                "Codex model discovery", secrets, ErrorReading, cancellationToken);
            // The catalog's ETag is the list's version; a turn's x-models-etag is compared against it (7.8).
            providerVersion = response.Headers.ETag?.Tag is { Length: > 0 } tag ? tag : null;
            string body = await SdkHttpConsumption.ReadAsStringAsync(response.Content, cancellationToken);
            try
            {
                using var document = JsonDocument.Parse(body);
                if (document.RootElement.ValueKind != JsonValueKind.Object
                    || !document.RootElement.TryGetProperty("models", out var models) || models.ValueKind != JsonValueKind.Array)
                {
                    throw ProtocolException("Codex model discovery did not return a model catalog.", response,
                        body, credential, extraSecrets: secrets);
                }
                var collected = new List<(LlmModel Model, long? Priority)>();
                foreach (var model in models.EnumerateArray())
                {
                    string? id = LlmJson.GetString(model, "slug") ?? LlmJson.GetString(model, "id");
                    if (string.IsNullOrWhiteSpace(id) || LlmJson.GetString(model, "visibility") == "hide")
                    {
                        continue;
                    }
                    // A model that allows experimental context takes its catalog maximum; the live limit test confirmed
                    // Codex accepts requests that large.
                    bool experimental = model.TryGetProperty("supports_experimental_context", out JsonElement flag)
                        && flag.ValueKind == JsonValueKind.True;
                    JsonElement limit = default;
                    if ((!experimental || !model.TryGetProperty("max_context_window", out limit) || limit.ValueKind != JsonValueKind.Number)
                        && (!model.TryGetProperty("context_window", out limit) || limit.ValueKind == JsonValueKind.Null))
                    {
                        model.TryGetProperty("max_context_window", out limit);
                    }
                    long? context = limit.ValueKind == JsonValueKind.Number
                        && limit.TryGetInt64(out long raw) && raw > 0 ? raw : null;
                    long? priority = model.TryGetProperty("priority", out JsonElement order)
                        && order.ValueKind == JsonValueKind.Number && order.TryGetInt64(out long value) ? value : null;
                    collected.Add((new LlmModel(id, LlmJson.GetString(model, "display_name") ?? id)
                    {
                        CatalogEntry = model.Clone(),
                        MaxContextTokens = UsableContextTokens(context, model),
                        Notice = CatalogNotice(model, credential)
                    }, priority));
                }
                // Catalog order breaks priority ties: OrderBy is stable, and a missing priority sorts last (7.2 (1)).
                result.AddRange(collected.OrderBy(item => item.Priority ?? long.MaxValue).Select(item => item.Model));
            }
            catch (JsonException error)
            {
                throw ProtocolException("Codex model discovery returned invalid JSON.", response,
                    body, credential, error, secrets);
            }
        }
        return consumption.Publish(new LlmModelListing(result, false, []) { ProviderVersion = providerVersion });
    }

    /// <summary>The usable context the model exposes: the catalog limit scaled by <c>effective_context_window_percent</c>,
    /// rounded down, when that percent is a whole number from 1 to 100; otherwise the limit unchanged (7.2 (2)).</summary>
    private static long? UsableContextTokens(long? limit, JsonElement model)
    {
        if (limit is not { } value) { return null; }
        return model.TryGetProperty("effective_context_window_percent", out JsonElement percent)
            && percent.ValueKind == JsonValueKind.Number && percent.TryGetInt64(out long whole) && whole is >= 1 and <= 100
                ? value * whole / 100
                : value;
    }

    /// <summary>The model's short notice, from <c>availability_nux.message</c>, or null.</summary>
    private static string? CatalogNotice(JsonElement model, LlmCredential? credential) =>
        model.TryGetProperty("availability_nux", out JsonElement nux) && nux.ValueKind == JsonValueKind.Object
        && LlmJson.GetString(nux, "message") is { Length: > 0 } message
            ? AccountUsageSanitizer.Sanitize(message.Trim(), credential) : null;

    public async Task<LlmAccountUsageSnapshot> GetAccountUsageAsync(
        LlmConnection connection, CancellationToken cancellationToken = default)
    {
        if ((GetCapabilities(connection).SupportsAccountUsage == InferenceSupport.Unsupported))
        {
            throw new NotSupportedException("The connection disables account usage.");
        }
        // Usage is a sibling of /codex, on the same configured origin; credentials never cross origins.
        var endpoint = new Uri(connection.Endpoint.TrimEnd('/') + "/");
        using var consumption = SdkHttpConsumption.Enter(Http, cancellationToken); cancellationToken = consumption.Token;
        LlmAccountUsageSnapshot result;
        {
            using var request = new HttpRequestMessage(HttpMethod.Get, new Uri(endpoint, "../wham/usage"));
            ApplyCodexHeaders(request, connection);
            using var response = await Http.SendAsync(request, cancellationToken);
            LlmCredential? credential = LlmCredential.Parse(connection.Credential);
            string[] secrets = request.Headers.SelectMany(header => header.Value).ToArray();
            await ProviderHttp.ThrowIfUnsuccessfulAsync(response, Transport, credential,
                "Codex account usage", secrets, ErrorReading, cancellationToken);
            string body = await SdkHttpConsumption.ReadAsStringAsync(response.Content, cancellationToken);
            try
            {
                using var document = JsonDocument.Parse(body);
                if (document.RootElement.ValueKind != JsonValueKind.Object) { throw new JsonException(); }
                result = CodexAccountUsageParser.Parse(document.RootElement, DateTimeOffset.UtcNow);
            }
            catch (JsonException error)
            {
                throw ProtocolException("Codex account usage returned invalid JSON.", response,
                    body, credential, error, secrets);
            }
        }
        return consumption.Publish(result);
    }

    private static void ValidateConnection(LlmConnection connection)
    {
        if (connection.AdditionalHeaders.Keys.Any(name =>
                string.Equals(name, "version", StringComparison.OrdinalIgnoreCase)
                || string.Equals(name, "User-Agent", StringComparison.OrdinalIgnoreCase)))
        {
            throw new InvalidOperationException("Codex version and User-Agent headers are reserved for the selected protocol compatibility version.");
        }
        if (!Uri.TryCreate(connection.Endpoint, UriKind.Absolute, out var uri)
            || uri.Scheme != Uri.UriSchemeHttps)
        {
            throw new InvalidOperationException("Direct Codex requires an HTTPS endpoint, normally "
                + DefaultEndpoint + ". Replace the former CLI executable setting and sign in with ChatGPT OAuth.");
        }
        var credential = LlmCredential.Parse(connection.Credential);
        if (credential?.ApiKey is not null || credential?.Aws is not null || credential?.SecretHeaders.Count > 0)
        {
            throw new NotSupportedException("Codex subscription accepts ChatGPT OAuth only, not API-key credentials.");
        }
    }

    private static void ApplyCodexHeaders(HttpRequestMessage request, LlmConnection connection)
    {
        LlmOAuthTokens tokens = LlmCredential.Parse(connection.Credential)?.OAuth ?? throw ChatGptSignInRequired();
        if (string.IsNullOrWhiteSpace(tokens.AccessToken) || string.IsNullOrWhiteSpace(tokens.AccountId))
        {
            throw ChatGptSignInRequired();
        }
        ProviderHttp.ApplyHeaders(request, connection, applyApiKeyAsBearer: false);
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", tokens.AccessToken);
        request.Headers.Add("ChatGPT-Account-ID", tokens.AccountId);
        request.Headers.Add("originator", "darkspyre-inference-connect");
        request.Headers.UserAgent.ParseAdd($"Darkspyre.Inference.Connect.LLM/{CodexCompatibilityVersion}");
        request.Headers.Add("version", CodexCompatibilityVersion);
    }

    private static LlmProviderException ChatGptSignInRequired() => new(
        "This ChatGPT connection is not signed in. Sign in again in the connection's settings.",
        LlmTransport.OpenAiCodex, HttpStatusCode.Unauthorized, providerCode: "chatgpt_sign_in_required");

    /// <summary>Streams one Responses turn over the persistent connection when the request has a conversation key, and
    /// over compressed HTTP otherwise or as the fallback (7.4, 7.5). The returned content owns the logical request's
    /// end step; the socket content owns the socket lease.</summary>
    protected override async Task<HttpResponseMessage> SendResponsesAsync(HttpRequestMessage request, JsonObject payload,
        LlmConnection connection, LlmChatRequest chat, CancellationToken cancellationToken)
    {
        if (StartRequest(connection, chat) is not { } started)
        {
            // No conversation key (one-shot, listing, usage): compressed HTTP with no entry (7.5).
            await CompressRequestAsync(request, cancellationToken).ConfigureAwait(false);
            return await Http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
        }
        (CodexEntryKey key, CodexEntry entry, Guid? turnId) = started;
        bool owned = true;
        try
        {
            HttpResponseMessage response = await SendKeyedAsync(request, payload, connection, key, entry, turnId, cancellationToken)
                .ConfigureAwait(false);
            owned = false; // the response content now owns the end step
            return response;
        }
        finally { if (owned) { EndRequest(entry); } }
    }

    /// <summary>The start of a keyed request (7.4): sweep, find or create the entry, reset turn state on a new turn,
    /// and count this request. Returns null when the request carries no conversation key.</summary>
    private (CodexEntryKey Key, CodexEntry Entry, Guid? TurnId)? StartRequest(LlmConnection connection, LlmChatRequest chat)
    {
        if (chat.ConversationKey is not { Length: > 0 } conversation)
        {
            lock (_entriesGate) Sweep();
            return null;
        }
        string accountId = LlmCredential.Parse(connection.Credential)?.OAuth?.AccountId ?? string.Empty;
        var key = new CodexEntryKey(connection.Endpoint, accountId, conversation);
        lock (_entriesGate)
        {
            Sweep();
            if (!_entries.TryGetValue(key, out CodexEntry? entry)) { entry = new CodexEntry(); _entries[key] = entry; }
            if (entry.TurnId != chat.TurnId) { entry.TurnId = chat.TurnId; entry.TurnState = null; }
            entry.InFlight++;
            entry.LastUsed = DateTimeOffset.UtcNow;
            return (key, entry, chat.TurnId);
        }
    }

    /// <summary>Removes each idle, out-of-flight entry more than five minutes old, closing its socket (7.4). The caller
    /// holds the map lock. An in-flight entry is never removed.</summary>
    private void Sweep()
    {
        DateTimeOffset cutoff = DateTimeOffset.UtcNow - IdleLifetime;
        foreach (CodexEntryKey stale in _entries
            .Where(pair => pair.Value.InFlight == 0 && pair.Value.LastUsed < cutoff)
            .Select(pair => pair.Key).ToList())
        {
            _entries[stale].Socket?.Close();
            _entries.Remove(stale);
        }
    }

    private async Task<HttpResponseMessage> SendKeyedAsync(HttpRequestMessage request, JsonObject payload,
        LlmConnection connection, CodexEntryKey key, CodexEntry entry, Guid? turnId, CancellationToken cancellationToken)
    {
        string accessToken = LlmCredential.Parse(connection.Credential)?.OAuth?.AccessToken ?? string.Empty;

        CodexResponsesSocket? socket;
        object? lease = null;
        bool openNew = false;
        string? turnStateOut;
        lock (_entriesGate)
        {
            // Credential fence (7.4): an unleased stale socket is closed now; a leased one retires at its release.
            if (entry.SocketAccessToken is not null && entry.SocketAccessToken != accessToken)
            {
                if (entry.Lease is null) { CloseSocket(entry); }
                else { entry.RetireSocket = true; }
            }
            turnStateOut = OutboundTurnStateUnderLock(key, entry, turnId);
            bool httpForced = (entry.CooldownUntil is { } until && until > DateTimeOffset.UtcNow)
                || entry.Lease is not null;
            if (httpForced) { socket = null; }
            else
            {
                lease = new object();
                entry.Lease = lease;
                socket = entry.Socket;
                openNew = socket is null;
                if (openNew) entry.SocketAccessToken = accessToken;
            }
        }

        if (lease is null)
        {
            return await SendHttpKeyedAsync(request, connection, key, entry, turnId, turnStateOut, cancellationToken)
                .ConfigureAwait(false);
        }

        DateTimeOffset? recordedHandshakeAt = null;
        if (openNew)
        {
            CodexResponsesSocket opened;
            try { opened = await CodexResponsesSocket.ConnectAsync(SocketEndpoint(connection), request.Headers, cancellationToken).ConfigureAwait(false); }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                ReleaseLease(entry, lease, closeSocket: true);
                throw;
            }
            catch { return await FallbackAsync(request, connection, key, entry, lease, turnId, cancellationToken).ConfigureAwait(false); }
            DateTimeOffset handshakeAt = DateTimeOffset.UtcNow;
            lock (_entriesGate)
            {
                entry.Socket = opened;
                entry.SocketAccessToken = accessToken;
                entry.HandshakeUsage = opened.HandshakeHeaders;
                entry.HandshakeAt = handshakeAt;
                if (opened.HandshakeTurnState is { } handshakeState && entry.TurnId == turnId) { entry.TurnState = handshakeState; }
                turnStateOut = OutboundTurnStateUnderLock(key, entry, turnId);
            }
            socket = opened;
        }

        string message = BuildSocketMessage(payload, turnStateOut);
        if (socket!.MaxMessageBytes is { } maxMessageBytes
            && Encoding.UTF8.GetByteCount(message) > maxMessageBytes)
        {
            ReleaseLease(entry, lease, closeSocket: false);
            return await SendHttpKeyedAsync(request, connection, key, entry, turnId, turnStateOut, cancellationToken)
                .ConfigureAwait(false);
        }
        string? first;
        try
        {
            await socket!.SendAsync(message, cancellationToken).ConfigureAwait(false);
            first = await socket.ReceiveAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            ReleaseLease(entry, lease, closeSocket: true);
            throw;
        }
        catch { return await FallbackAsync(request, connection, key, entry, lease, turnId, cancellationToken).ConfigureAwait(false); }
        if (first is null) { return await FallbackAsync(request, connection, key, entry, lease, turnId, cancellationToken).ConfigureAwait(false); }

        var response = new HttpResponseMessage(HttpStatusCode.OK);
        lock (_entriesGate)
        {
            // The first response on a socket takes its handshake headers once; later responses carry none (7.5 step 6).
            if (entry.HandshakeUsage is { } handshake && ReferenceEquals(entry.Socket, socket))
            {
                foreach (KeyValuePair<string, IEnumerable<string>> header in handshake)
                {
                    response.Headers.TryAddWithoutValidation(header.Key, header.Value);
                }
                recordedHandshakeAt = entry.HandshakeAt;
                entry.HandshakeUsage = null;
            }
        }
        var socketContent = new CodexSocketContent(this, key, entry, socket!, turnId, lease, first);
        response.Content = new CodexRequestContent(this, entry, socketContent, recordedHandshakeAt);
        return response;
    }

    /// <summary>The before-first-message fallback (7.5 step 5): close and retire the socket, start the five-minute HTTP
    /// cooldown, release the lease, and send the same request once over compressed HTTP under the same logical request.</summary>
    private async Task<HttpResponseMessage> FallbackAsync(HttpRequestMessage request, LlmConnection connection,
        CodexEntryKey key, CodexEntry entry, object lease, Guid? turnId, CancellationToken cancellationToken)
    {
        string? turnStateOut;
        lock (_entriesGate)
        {
            entry.CooldownUntil = DateTimeOffset.UtcNow + IdleLifetime;
            turnStateOut = OutboundTurnStateUnderLock(key, entry, turnId);
        }
        ReleaseLease(entry, lease, closeSocket: true);
        return await SendHttpKeyedAsync(request, connection, key, entry, turnId, turnStateOut, cancellationToken)
            .ConfigureAwait(false);
    }

    private async Task<HttpResponseMessage> SendHttpKeyedAsync(HttpRequestMessage request, LlmConnection connection,
        CodexEntryKey key, CodexEntry entry, Guid? turnId, string? turnState, CancellationToken cancellationToken)
    {
        if (turnState is { Length: > 0 }) { request.Headers.TryAddWithoutValidation("x-codex-turn-state", turnState); }
        await CompressRequestAsync(request, cancellationToken).ConfigureAwait(false);
        HttpResponseMessage response = await Http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);
        if (response.Headers.TryGetValues("x-codex-turn-state", out IEnumerable<string>? values)
            && values.FirstOrDefault(value => !string.IsNullOrWhiteSpace(value)) is { } inbound)
        {
            CaptureTurnState(key, entry, turnId, inbound);
        }
        HttpContent inner = response.Content;
        response.Content = new CodexRequestContent(this, entry, inner, handshakeAt: null);
        return response;
    }

    /// <summary>The <c>response.create</c> message for the socket: the payload without <c>instructions</c>, with the
    /// instructions as the first developer input item, and the routing token in <c>client_metadata</c> (7.5 step 3).</summary>
    private static string BuildSocketMessage(JsonObject payload, string? turnState)
    {
        var message = (JsonObject)payload.DeepClone();
        string? instructions = message["instructions"]?.GetValue<string>();
        message.Remove("instructions");
        if (instructions is not null && message["input"] is JsonArray input)
        {
            input.Insert(0, new JsonObject
            {
                ["type"] = "message",
                ["role"] = "developer",
                ["content"] = new JsonArray(new JsonObject { ["type"] = "input_text", ["text"] = instructions })
            });
        }
        message["type"] = "response.create";
        if (turnState is { Length: > 0 })
        {
            message["client_metadata"] = new JsonObject { ["x-codex-turn-state"] = turnState };
        }
        return message.ToJsonString();
    }

    private static Uri SocketEndpoint(LlmConnection connection)
    {
        var https = new Uri(connection.Endpoint);
        return new Uri($"wss://{https.Authority}{https.AbsolutePath.TrimEnd('/')}/responses");
    }

    /// <summary>Replaces the request body with its zstd-compressed form at quality 3 and sets
    /// <c>Content-Encoding: zstd</c>, as the CLI does (7.5).</summary>
    private static async Task CompressRequestAsync(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        if (request.Content is null) { return; }
        byte[] raw = await request.Content.ReadAsByteArrayAsync(cancellationToken).ConfigureAwait(false);
        MediaTypeHeaderValue? contentType = request.Content.Headers.ContentType;
        using var buffer = new MemoryStream();
        await using (var zstd = new ZstandardStream(buffer, new ZstandardCompressionOptions { Quality = 3 }, leaveOpen: true))
        {
            await zstd.WriteAsync(raw, cancellationToken).ConfigureAwait(false);
        }
        var compressed = new ByteArrayContent(buffer.ToArray());
        compressed.Headers.ContentType = contentType ?? new MediaTypeHeaderValue("application/json");
        compressed.Headers.ContentEncoding.Add("zstd");
        request.Content.Dispose();
        request.Content = compressed;
    }

    private string? OutboundTurnStateUnderLock(CodexEntryKey key, CodexEntry entry, Guid? turnId) =>
        _entries.TryGetValue(key, out CodexEntry? current) && ReferenceEquals(current, entry) && entry.TurnId == turnId
            ? entry.TurnState : null;

    /// <summary>Writes the routing token to the captured entry only when the key still maps to it and its turn is
    /// unchanged, so a swept, replaced or newer-turn entry is never overwritten (7.4).</summary>
    /// <inheritdoc />
    public void CaptureTurnState(CodexEntryKey key, CodexEntry entry, Guid? turnId, string value)
    {
        lock (_entriesGate)
        {
            if (_entries.TryGetValue(key, out CodexEntry? current) && ReferenceEquals(current, entry) && entry.TurnId == turnId)
            {
                entry.TurnState = value;
            }
        }
    }

    /// <summary>Releases the content's own socket lease once (7.5). On a terminal event the socket is kept; on
    /// abandonment it is closed. A pending retirement from the credential fence closes it at release.</summary>
    /// <inheritdoc />
    public void ReleaseLease(CodexEntry entry, object lease, bool closeSocket)
    {
        lock (_entriesGate)
        {
            if (ReferenceEquals(entry.Lease, lease))
            {
                if (closeSocket) { CloseSocket(entry); }
                entry.Lease = null;
                if (entry.RetireSocket) { CloseSocket(entry); entry.RetireSocket = false; }
            }
        }
    }

    /// <summary>The end of the logical request (7.4): decrement the in-flight count and stamp the entry.</summary>
    /// <inheritdoc />
    public void EndRequest(CodexEntry entry)
    {
        lock (_entriesGate) { entry.InFlight--; entry.LastUsed = DateTimeOffset.UtcNow; }
    }

    private static void CloseSocket(CodexEntry entry)
    {
        entry.Socket?.Close();
        entry.Socket = null;
        entry.SocketAccessToken = null;
        entry.HandshakeUsage = null;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        lock (_entriesGate)
        {
            foreach (CodexEntry entry in _entries.Values) { entry.Socket?.Close(); }
            _entries.Clear();
        }
    }
}
