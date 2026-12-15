using Darkspyre.Inference.Common;
using System.Collections.Frozen;
using System.Globalization;
using System.Net.Http.Headers;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Darkspyre.Inference.Common.LLM;
using Darkspyre.Inference.Common.Resources;
using Darkspyre.Inference.Connect.LLM.Internal;

namespace Darkspyre.Inference.Connect.LLM.Providers;

/// <summary>Direct Anthropic Messages API adapter for API-key connections.</summary>
/// <remarks>
/// It reads the first-party Models API catalog for per-model reasoning levels and web search. Vertex Claude, which
/// derives from it, has no Models API; the service never attaches a catalog to a Vertex connection.
/// </remarks>
internal class AnthropicMessagesLlmClient : LlmClientBase, ILlmCatalogCapabilities, ILlmContextEstimator, ILlmInputTokenCounter
{
    private const string AnthropicVersion = "2023-06-01";
    private const int DefaultMaxOutputTokens = 8192;
    private const int ModelPageSize = 1000;
    private static readonly string[] CountExcludedFields =
        ["max_tokens", "stream", "temperature", "top_p", "top_k", "stop_sequences", "service_tier", "anthropic_version"];

    public AnthropicMessagesLlmClient(HttpClient http) : base(http)
    {
    }

    public override LlmTransport Transport => LlmTransport.AnthropicMessages;

    /// <summary>Anthropic reports a prompt that is too long as an <c>invalid_request_error</c>.</summary>
    protected override ProviderErrorReading ErrorReading { get; } =
        new(error => LlmContextOverflow.Anthropic(error.Type, error.Message));

    public override LlmProviderDefinition ProviderDefinition => AnthropicDefinition.Value;

    /// <summary>Reports the settings the payload builds for the model's turns, deciding each from what
    /// <see cref="AnthropicModelProfiles.Fields"/> actually returns for the effective profile at each offered reasoning
    /// level and at no level: a budget raises max_tokens, an effort level adds an effort, and a profile whose levels all
    /// map to none sends no budget and keeps the output cap at the client default. An empty level list is unconstrained
    /// rather than none, so one positive level is probed as well.</summary>
    public override IReadOnlyList<LlmRequestSetting> DescribeRequestSettings(LlmConnection connection, string modelId)
    {
        List<LlmRequestSetting> settings = [.. base.DescribeRequestSettings(connection, modelId)];
        AnthropicModelProfile profile = AnthropicModelProfiles.Resolve(
            ReasoningModelId(modelId),
            ILlmCatalogCapabilities.EntryFor(connection, modelId))
            with { ReasoningLevels = GetCapabilities(connection, modelId).ReasoningLevels };
        LlmProviderCapabilities capabilities = GetCapabilities(connection, modelId);
        // The payload writes temperature, top_p and top_k as normalization leaves them; a request the sampling check
        // refuses at its mapped reasoning level carries nothing. No penalty is written, so those stay not sent.
        string[] samplingNames = [LlmRequestSettingNames.Temperature, LlmRequestSettingNames.TopP, LlmRequestSettingNames.TopK];
        foreach (string name in samplingNames)
        {
            if (LlmModelValueDescriptions.Describe(connection, modelId, name, capabilities,
                normalized => SamplingCarried(normalized, profile)) is { } kept)
            {
                settings[settings.FindIndex(setting => setting.Name == name)] = kept;
            }
        }

        bool requestReasoningText = capabilities.SupportsReasoningText != InferenceSupport.Unsupported;
        bool budgetEmitted = false;
        bool effortEmitted = false;
        bool summariesEmitted = false;
        List<LlmReasoningLevel?> offered = profile.ReasoningLevels.Select(level => (LlmReasoningLevel?)level).ToList();
        if (offered.Count == 0)
        {
            // MapReasoning treats an empty level list as unconstrained and accepts any positive level, so the
            // payload can send an effort or a budget the null probe alone would miss.
            offered.Add(LlmReasoningLevel.High);
        }
        offered.Add(null);
        foreach (LlmReasoningLevel? level in offered)
        {
            AnthropicReasoningFields fields = AnthropicModelProfiles.Fields(profile, level, DefaultMaxOutputTokens, requestReasoningText);
            budgetEmitted |= fields.MaxTokens is not null;
            effortEmitted |= fields.OutputConfig is not null;
            summariesEmitted |= fields.Thinking is { } thinking && (string?)thinking["display"] == "summarized";
        }

        // A kept output cap replaces the client default as max_tokens; a thinking budget is still added to it.
        LlmRequestSetting? keptMax = LlmModelValueDescriptions.Describe(
            connection, modelId, LlmRequestSettingNames.MaxOutputTokens, capabilities);
        int maxOutputIndex = settings.FindIndex(setting => setting.Name == LlmRequestSettingNames.MaxOutputTokens);
        if (budgetEmitted)
        {
            settings[settings.FindIndex(setting => setting.Name == LlmRequestSettingNames.ThinkingBudget)] =
                new(LlmRequestSettingNames.ThinkingBudget, null, LlmRequestSettingSource.VariesWithRequest, "reasoning level");
            settings[maxOutputIndex] = new(LlmRequestSettingNames.MaxOutputTokens, keptMax?.Value,
                LlmRequestSettingSource.VariesWithRequest,
                keptMax is null ? "reasoning level" : "reasoning level adds its thinking budget to this value");
        }
        else
        {
            settings[maxOutputIndex] = keptMax ?? new(LlmRequestSettingNames.MaxOutputTokens,
                DefaultMaxOutputTokens.ToString(CultureInfo.InvariantCulture), LlmRequestSettingSource.ClientDefault);
        }

        if (effortEmitted)
        {
            settings.Add(new(LlmRequestSettingNames.ReasoningEffort, null,
                LlmRequestSettingSource.VariesWithRequest, "reasoning level"));
        }

        if (summariesEmitted)
        {
            settings.Add(new(LlmRequestSettingNames.ReasoningSummaries, "summarized",
                LlmRequestSettingSource.VariesWithRequest, "sent when adaptive thinking is sent"));
        }

        return settings;
    }

    protected override LlmProviderCapabilities DefaultCapabilities { get; } = new()
    {
        OutputLimitEnforcement = Common.LLM.LlmOutputLimitEnforcement.ProviderEnforced,
        SupportsStreaming = InferenceSupport.Supported,
        SupportsReasoningText = InferenceSupport.Supported,
        SupportsStreamingUsage = InferenceSupport.Supported,
        SupportsUsageDeltas = InferenceSupport.Supported,
        SupportsModelListing = InferenceSupport.Supported,
        SupportsAccountUsage = InferenceSupport.Unsupported,
        PromptCache = PromptCaching.Claude,
        SupportsJsonSchema = InferenceSupport.Unsupported,
        SupportsJsonObject = InferenceSupport.Unsupported,
        SupportsTemperature = InferenceSupport.Unsupported,
        SupportsToolUse = InferenceSupport.Supported,
        SupportsAgentSessions = InferenceSupport.Supported,
        SupportsAgentToolUse = InferenceSupport.Supported,
        SupportsAgentTurnInstructions = InferenceSupport.Supported,
        Agent = ManagedAgentPolicy.Capabilities with { RichContentSupported = RichContentRoutes.Anthropic },
        Tools = new()
        {
            ChoiceModes = new[] { LlmToolChoiceMode.Auto, LlmToolChoiceMode.None, LlmToolChoiceMode.Required, LlmToolChoiceMode.Specific }.ToFrozenSet(),
            SupportsParallelCalls = InferenceSupport.Supported,
            SupportsParallelCallControl = InferenceSupport.Supported,
            SupportsArgumentStreaming = InferenceSupport.Supported
        },
        SupportsPromptImages = InferenceSupport.Supported,
        SupportsPromptDocuments = InferenceSupport.Supported,
        RichContentSupported = RichContentRoutes.Anthropic
    };

    public override LlmProviderCapabilities GetCapabilities(
        LlmConnection connection,
        string? modelId = null)
    {
        LlmProviderCapabilities capabilities = base.GetCapabilities(connection, modelId);
        JsonElement? entry = ILlmCatalogCapabilities.EntryFor(connection, modelId);
        AnthropicModelProfile profile = AnthropicModelProfiles.Resolve(modelId, entry);
        InferenceSupport sampling = Transport == LlmTransport.AnthropicMessages
            && profile.AllowsSampling == InferenceSupport.Unsupported ? InferenceSupport.Unknown : profile.AllowsSampling;
        LlmCredential? credential = LlmCredential.Parse(connection.Credential);
        if (credential?.OAuth is not null || credential?.Aws is not null)
        {
            throw new NotSupportedException(
                "Anthropic Messages API connections accept only an API key or x-api-key secret header.");
        }
        return capabilities with
        {
            SupportsJsonSchema = LlmProviderCapabilities.Intersect(profile.SupportsStructuredOutputs ?? InferenceSupport.Unknown,
                LlmCapabilityOverrideLookup.Overrides(connection, modelId, overrides => overrides.SupportsJsonSchema)
                    ? capabilities.SupportsJsonSchema : profile.SupportsStructuredOutputs ?? InferenceSupport.Unknown),
            SupportsJsonObject = InferenceSupport.Unsupported,
            SupportsAccountUsage = InferenceSupport.Unsupported,
            // Web search is offered only where the Models API reports it for the model.
            HostedTools = AnthropicWebSearch.Offered(entry)
                ? new HashSet<LlmHostedToolKind>(capabilities.HostedTools) { LlmHostedToolKind.WebSearch } : capabilities.HostedTools,
            SupportsTemperature = LlmProviderCapabilities.Intersect(sampling,
                LlmCapabilityOverrideLookup.Overrides(connection, modelId, overrides => overrides.SupportsTemperature)
                    ? capabilities.SupportsTemperature : sampling),
            SupportsTopP = LlmProviderCapabilities.Intersect(sampling,
                LlmCapabilityOverrideLookup.Overrides(connection, modelId, overrides => overrides.SupportsTopP)
                    ? capabilities.SupportsTopP : sampling),
            SupportsTopK = LlmProviderCapabilities.Intersect(profile.AllowsSampling,
                LlmCapabilityOverrideLookup.Overrides(connection, modelId, overrides => overrides.SupportsTopK)
                    ? capabilities.SupportsTopK : profile.AllowsSampling),
            SupportsSeed = InferenceSupport.Unsupported,
            SupportsPresencePenalty = InferenceSupport.Unsupported,
            SupportsFrequencyPenalty = InferenceSupport.Unsupported,
            MaxStopSequences = LlmCapabilityOverrideLookup.Overrides(connection, modelId, overrides => overrides.MaxStopSequences)
                ? capabilities.MaxStopSequences : int.MaxValue,
            ReasoningLevels = profile.Thinking == AnthropicThinkingMode.None ? profile.ReasoningLevels
                : LlmCapabilityOverrideLookup.Overrides(connection, modelId, overrides => overrides.ReasoningLevels)
                ? capabilities.ReasoningLevels
                : profile.ReasoningLevels
        };
    }

    private (LlmProviderCapabilities Capabilities, LlmStructuredOutputEnforcement? Enforcement) ValidateMessagesRequest(
        LlmConnection connection, LlmChatRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        LlmProviderCapabilities capabilities = AnthropicSchemas.ForRequest(request, GetCapabilities(connection, request.ModelId));
        ValidateRequest(connection, request, capabilities);
        AnthropicModelProfile profile = AnthropicModelProfiles.Resolve(
            ReasoningModelId(request.ModelId), ILlmCatalogCapabilities.EntryFor(connection, request.ModelId))
            with { ReasoningLevels = capabilities.ReasoningLevels };
        request = request with { ReasoningLevel = AnthropicModelProfiles.MapReasoning(profile, request.ReasoningLevel) };
        AnthropicModelProfiles.ValidateSampling(SamplingRequest(request, profile), profile);
        LlmStructuredOutputEnforcement? enforcement = AnthropicSchemas.Enforcement(request, capabilities);
        return (capabilities, enforcement);
    }

    /// <summary>First-party post-4.6 models accept the default temperature and top_p without offering controllable
    /// sampling, so the sampling check treats those defaults as unset.</summary>
    private LlmChatRequest SamplingRequest(LlmChatRequest request, AnthropicModelProfile profile) =>
        Transport == LlmTransport.AnthropicMessages && profile.AllowsSampling == InferenceSupport.Unsupported
            ? request with
            {
                Temperature = request.Temperature == 1 ? null : request.Temperature,
                TopP = request.TopP is >= 0.99 ? null : request.TopP
            }
            : request;

    /// <summary>Whether a normalized request holding one sampling value passes the checks a send applies at its mapped
    /// reasoning level: true when it does, false when the sampling check refuses it, null when the level maps to no
    /// native effort and the request cannot be made.</summary>
    private bool? SamplingCarried(LlmChatRequest normalized, AnthropicModelProfile profile)
    {
        LlmChatRequest mapped;
        try
        {
            mapped = normalized with { ReasoningLevel = AnthropicModelProfiles.MapReasoning(profile, normalized.ReasoningLevel) };
        }
        catch (NotSupportedException)
        {
            return null;
        }

        try
        {
            AnthropicModelProfiles.ValidateSampling(SamplingRequest(mapped, profile), profile);
            return true;
        }
        catch (Exception exception) when (exception is NotSupportedException or ArgumentOutOfRangeException)
        {
            return false;
        }
    }

    /// <summary>
    /// The adapter's own checks, after the shared ones: the native tool configuration (a native server tool's name never
    /// equals a function tool's) and Anthropic's web-search checks.
    /// </summary>
    protected override void ValidateAdditionalRequest(LlmConnection connection, LlmChatRequest request) =>
        AnthropicWebSearch.Validate(request, AnthropicTools.Resolve(connection, request));

    public string? EstimateDiagnostic =>
        "Estimated from the Messages plaintext projection with a general-purpose tokenizer; media and opaque provider state remain unknown.";

    /// <summary>
    /// Validates the generation projection and counts it locally, without a network call. Caller-owned resources count by
    /// their resolved descriptors; the text projection counts without them, and a request whose projection is not plain
    /// text gets no estimate.
    /// </summary>
    public ValueTask<ContextEstimate?> EstimateAsync(LlmConnection connection, LlmChatRequest request,
        IReadOnlyDictionary<InferenceResourceReference, InferenceResourceDescriptor?> resources, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _ = ValidateMessagesRequest(connection, request);
        long sized = ResourceSizes.Tokens(request.Messages, request.Messages, resources);
        LlmChatRequest text = request with
        {
            Resources = null,
            Messages = [.. request.Messages.Select(message => message with
            {
                Attachments = [.. message.Attachments.OfType<LlmAttachment>()],
                ToolResults = [.. message.ToolResults.Select(result => result is LlmToolResult function
                    ? function with { Output = function.Output with { Parts = [.. function.Output.Parts.Where(part => part is not LlmToolOutputSessionResource)] } }
                    : result)]
            })]
        };
        JsonObject payload = BuildPayload(connection, text, output => ProjectToolOutput(connection, text.ModelId, output), false);
        if (payload["container"] is not null
            || payload["messages"] is not JsonArray messages
            || messages.Any(message => message is not JsonObject item || !IsPlaintextContent(item["content"]))
            || payload["system"] is { } system && !IsPlaintextContent(system)) return ValueTask.FromResult<ContextEstimate?>(null);
        foreach (string name in CountExcludedFields) payload.Remove(name);
        return ValueTask.FromResult<ContextEstimate?>(new ContextEstimate(checked(LocalTokenCount.Count(payload.ToJsonString()) + sized)));
    }

    /// <summary>
    /// Anthropic's count of the whole request as generation would send it, or null, with no request sent, when the count
    /// route cannot count it as sent: caller resources, a server tool other than the advisor, or a <c>url</c> or
    /// <c>file</c> source. The key goes only in the <c>x-api-key</c> header.
    /// </summary>
    public async ValueTask<long?> CountInputTokensAsync(LlmConnection connection, LlmChatRequest request,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _ = ValidateMessagesRequest(connection, request);
        if (request.Resources is not null || request.Messages.Any(message =>
                message.Attachments.Any(attachment => attachment is not LlmAttachment)
                || message.ToolResults.Any(result => result is LlmToolResult function
                    && function.Output.Parts.Any(part => part is LlmToolOutputSessionResource))))
            return null;
        JsonObject payload = BuildPayload(connection, request, output => ProjectToolOutput(connection, request.ModelId, output), false);
        if (!AnthropicTokenCounting.Countable(payload)) return null;
        // The count route takes the prompt-bearing fields only; generation-only controls are left out.
        foreach (string name in CountExcludedFields) payload.Remove(name);
        using var message = new HttpRequestMessage(HttpMethod.Post, BuildApiUri(connection, "messages/count_tokens"))
        { Content = RequestJson.Content(payload) };
        ApplyAnthropicHeaders(message, connection, LlmCredential.Parse(connection.Credential));
        return await AnthropicTokenCounting.SendAsync(Http, message, Transport, cancellationToken).ConfigureAwait(false);
    }

    private static bool IsPlaintextContent(JsonNode? content)
    {
        if (content is JsonValue value && value.TryGetValue<string>(out _)) return true;
        return content is JsonArray blocks && blocks.All(block => block is JsonObject item && ((string?)item["type"] switch
        {
            "text" => item["text"] is JsonValue text && text.TryGetValue<string>(out _),
            "tool_use" => item["input"] is JsonObject,
            "tool_result" => IsPlaintextContent(item["content"]),
            "document" => item["source"] is JsonObject source && (string?)source["type"] == "text"
                && source["data"] is JsonValue data && data.TryGetValue<string>(out _),
            _ => false
        }));
    }

    protected override bool SupportsResourcePreparation => true;

    public override IAsyncEnumerable<LlmStreamEvent> StreamAsync(
        LlmConnection connection, LlmChatRequest request, CancellationToken cancellationToken = default) =>
        request.Resources is null ? StreamPreparedAsync(connection, request, cancellationToken)
            : LlmResourcePreparation.StreamInlineAsync(request, input => { _ = ValidateMessagesRequest(connection, input); },
                (input, token) => StreamPreparedAsync(connection, input, token), cancellationToken);

    private async IAsyncEnumerable<LlmStreamEvent> StreamPreparedAsync(
        LlmConnection connection,
        LlmChatRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var (capabilities, enforcement) = ValidateMessagesRequest(connection, request);
        LlmCredential? credential = LlmCredential.Parse(connection.Credential);
        bool stream = (capabilities.SupportsStreaming != InferenceSupport.Unsupported);
        bool reasoningText = capabilities.SupportsReasoningText != InferenceSupport.Unsupported;
        JsonObject payload = BuildPayload(connection, request, output => ProjectToolOutput(connection, request.ModelId, output), stream);
        using var consumption = SdkHttpConsumption.Enter(Http, cancellationToken); cancellationToken = consumption.Token;
        var webSearch = new AnthropicWebSearch();
        // A valid server-only pause_turn continues in the same step: each request after it sends the paused content back
        // unchanged, and the step's one result holds every paused block and its usage.
        var paused = new PausedTurn(payload);
        var text = new StringBuilder();
        var usageDeltas = new UsageDeltas((capabilities.SupportsUsageDeltas != InferenceSupport.Unsupported));
        while (true)
        {
            using HttpRequestMessage httpRequest = CreateHttpRequest(connection, request, payload, stream);
            RequestTelemetry? timing = request.Telemetry?.Begin();
            timing?.Sent();
            using HttpResponseMessage response = await Http.SendAsync(
                httpRequest,
                HttpCompletionOption.ResponseHeadersRead,
                cancellationToken);
            string[] secrets = httpRequest.Headers.SelectMany(header => header.Value).ToArray();
            if (ObserveAccountUsage(response) is { } observed) { yield return consumption.Publish<LlmStreamEvent>(new AccountUsageObservedEvent(observed)); }
            await ProviderHttp.ThrowIfUnsuccessfulAsync(
                response,
                Transport,
                credential,
                "Anthropic Messages request",
                secrets,
                ErrorReading,
                cancellationToken);

            if (!stream)
            {
                string body = await SdkHttpConsumption.ReadAsStringAsync(response.Content, cancellationToken);
                timing?.CaptureReceipt();
                (List<LlmStreamEvent> completeEvents, bool pausedComplete) = ReadCompleteResponse(
                    body, response, connection, request, enforcement, credential, secrets, reasoningText, webSearch, paused);
                foreach (LlmStreamEvent completeEvent in completeEvents)
                {
                    timing?.ObserveAtReceipt(completeEvent);
                    yield return consumption.Publish<LlmStreamEvent>(completeEvent);
                }

                if (pausedComplete) continue;
                yield break;
            }

            await using Stream events = await SdkHttpConsumption.ReadAsStreamAsync(response.Content, cancellationToken);
            int? inputTokens = null;
            int? cachedTokens = null;
            int? cacheWriteTokens = null;
            int? outputTokens = null;
            int? webSearchRequests = null;
            string? responseId = null;
            string? observedModel = null;
            string? stopReason = null;
            string? containerId = null;
            string? refusalCategory = null;
            string? refusalExplanation = null;
            string? lastEvent = null;
            bool continued = false;
            var toolCalls = new Dictionary<int, AnthropicToolCallBuilder>();
            var streamedContent = new AnthropicContentStream();

            await foreach (string data in Sse.ReadDataPayloadsAsync(events, cancellationToken))
            {
                timing?.CaptureReceipt();
                lastEvent = data;
                JsonDocument document;
                try
                {
                    document = JsonDocument.Parse(data);
                }
                catch (JsonException exception)
                {
                    throw ProtocolException(
                        "Anthropic Messages returned a malformed stream event.",
                        response,
                        data,
                        credential,
                        exception, secrets);
                }

                using (document)
                {
                    JsonElement root = document.RootElement;
                    switch (LlmJson.GetString(root, "type"))
                    {
                        case "message_start":
                            if (LlmJson.GetObject(root, "message") is { } message)
                            {
                                responseId = LlmJson.GetString(message, "id");
                                observedModel = ObservedModel.Read(message, "model", Transport, connection,
                                    credential, response.RequestMessage, observedModel, secrets);
                                if (message.TryGetProperty("container", out _)) containerId = ReadContainer(message, connection.Transport);
                                inputTokens = ReadToken(message, "usage", "input_tokens") ?? inputTokens;
                                outputTokens = ReadToken(message, "usage", "output_tokens") ?? outputTokens;
                                cachedTokens = ReadToken(message, "usage", "cache_read_input_tokens") ?? cachedTokens;
                                cacheWriteTokens = ReadToken(message, "usage", "cache_creation_input_tokens") ?? cacheWriteTokens;
                                webSearchRequests = ReadSearches(message) ?? webSearchRequests;
                            }

                            if (usageDeltas.Next(paused.Usage(ResponseUsage(inputTokens, outputTokens, cachedTokens, cacheWriteTokens, webSearchRequests))) is { } initialUsage)
                            {
                                yield return consumption.Publish<LlmStreamEvent>(initialUsage);
                            }

                            break;
                        case "content_block_delta":
                            streamedContent.ObserveDelta(root);
                            if (LlmJson.GetObject(root, "delta") is { } delta
                                && LlmJson.GetString(delta, "type") == "text_delta")
                            {
                                string value = LlmJson.GetString(delta, "text") ?? string.Empty;
                                if (value.Length > 0)
                                {
                                    text.Append(value);
                                    timing?.ContentAtReceipt();
                                    yield return consumption.Publish<LlmStreamEvent>(new LlmTextDeltaEvent(value));
                                }
                            }
                            else if (LlmJson.GetObject(root, "delta") is { } thinkingDelta
                                && LlmJson.GetString(thinkingDelta, "type") == "thinking_delta"
                                && LlmJson.GetString(thinkingDelta, "thinking") is { Length: > 0 } thinking)
                            {
                                timing?.ContentAtReceipt();
                                if (reasoningText) { yield return consumption.Publish<LlmStreamEvent>(new LlmReasoningDeltaEvent(thinking, true)); }
                            }
                            else if (LlmJson.GetObject(root, "delta") is { } citationDelta
                                && LlmJson.GetString(citationDelta, "type") == "citations_delta"
                                && LlmJson.GetObject(citationDelta, "citation") is { } citation
                                && webSearch.Cite(citation) is { } cited)
                            {
                                yield return consumption.Publish<LlmStreamEvent>(cited);
                            }
                            else if (LlmJson.GetObject(root, "delta") is { } toolDelta
                                && LlmJson.GetString(toolDelta, "type") == "input_json_delta")
                            {
                                int? index = LlmJson.GetInt(root, "index");
                                string partialJson = LlmJson.GetString(toolDelta, "partial_json")
                                    ?? string.Empty;
                                if (partialJson.Length > 0) timing?.ContentAtReceipt();
                                if (index is not null
                                    && partialJson.Length > 0
                                    && toolCalls.TryGetValue(index.Value, out AnthropicToolCallBuilder? builder))
                                {
                                    builder.Arguments.Append(partialJson);
                                    yield return consumption.Publish<LlmStreamEvent>(new LlmToolCallArgumentsDeltaEvent(builder.Id, partialJson));
                                }
                            }

                            break;
                        case "content_block_start":
                            streamedContent.ObserveStart(root);
                            if (LlmJson.GetObject(root, "content_block") is { } thinkingBlock
                                && LlmJson.GetString(thinkingBlock, "type") == "thinking"
                                && LlmJson.GetString(thinkingBlock, "thinking") is { Length: > 0 })
                                timing?.ContentAtReceipt();
                            if (LlmJson.GetObject(root, "content_block") is { } initialBlock
                                && LlmJson.GetString(initialBlock, "type") == "text"
                                && LlmJson.GetString(initialBlock, "text") is { Length: > 0 } initialText)
                            {
                                text.Append(initialText);
                                timing?.ContentAtReceipt();
                                yield return consumption.Publish<LlmStreamEvent>(new LlmTextDeltaEvent(initialText));
                            }
                            if (LlmJson.GetObject(root, "content_block") is { } hostedBlock)
                            {
                                if (webSearch.Start(hostedBlock) is { } searching)
                                {
                                    timing?.ObserveAtReceipt(searching);
                                    yield return consumption.Publish<LlmStreamEvent>(searching);
                                }
                                if (webSearch.Complete(hostedBlock) is { } searched)
                                    yield return consumption.Publish<LlmStreamEvent>(searched);
                                if (LlmJson.GetString(hostedBlock, "type") == "text"
                                    && hostedBlock.TryGetProperty("citations", out JsonElement initialCitations)
                                    && initialCitations.ValueKind == JsonValueKind.Array)
                                {
                                    foreach (JsonElement initialCitation in initialCitations.EnumerateArray())
                                        if (webSearch.Cite(initialCitation) is { } initiallyCited)
                                            yield return consumption.Publish<LlmStreamEvent>(initiallyCited);
                                }
                            }
                            if (LlmJson.GetObject(root, "content_block") is { } contentBlock
                                && LlmJson.GetString(contentBlock, "type") == "tool_use"
                                && LlmJson.GetInt(root, "index") is int toolIndex
                                && LlmJson.GetString(contentBlock, "id") is { Length: > 0 } toolId
                                && LlmJson.GetString(contentBlock, "name") is { Length: > 0 } toolName)
                            {
                                var builder = new AnthropicToolCallBuilder(toolId, toolName);
                                if (contentBlock.TryGetProperty("input", out JsonElement initialInput)
                                    && initialInput.ValueKind == JsonValueKind.Object
                                    && initialInput.GetRawText() != "{}")
                                {
                                    builder.InitialArguments = initialInput.GetRawText();
                                }

                                toolCalls[toolIndex] = builder;
                                timing?.ContentAtReceipt();
                                yield return consumption.Publish<LlmStreamEvent>(new LlmToolCallStartedEvent(toolId, toolName, toolIndex));
                            }

                            break;
                        case "content_block_stop":
                            if (LlmJson.GetInt(root, "index") is int stoppedIndex
                                && streamedContent.ServerToolAt(stoppedIndex) is { } serverCall)
                                webSearch.Record(serverCall.Id, serverCall.Input);
                            if (LlmJson.GetInt(root, "index") is int completedIndex
                                && toolCalls.TryGetValue(completedIndex, out AnthropicToolCallBuilder? completedBuilder)
                                && !completedBuilder.Completed)
                            {
                                completedBuilder.Completed = true;
                                timing?.ContentAtReceipt();
                                yield return consumption.Publish<LlmStreamEvent>(new LlmToolCallCompletedEvent(completedBuilder.Build()));
                            }

                            break;
                        case "message_delta":
                            if (LlmJson.GetObject(root, "delta") is { } messageDelta)
                            {
                                stopReason = LlmJson.GetString(messageDelta, "stop_reason") ?? stopReason;
                                if (messageDelta.TryGetProperty("container", out _)) containerId = ReadContainer(messageDelta, connection.Transport);
                                ReadStopDetails(messageDelta, ref refusalCategory, ref refusalExplanation);
                            }

                            ReadStopDetails(root, ref refusalCategory, ref refusalExplanation);
                            outputTokens = ReadToken(root, "usage", "output_tokens") ?? outputTokens;
                            inputTokens = ReadToken(root, "usage", "input_tokens") ?? inputTokens;
                            cachedTokens = ReadToken(root, "usage", "cache_read_input_tokens") ?? cachedTokens;
                            cacheWriteTokens = ReadToken(root, "usage", "cache_creation_input_tokens") ?? cacheWriteTokens;
                            webSearchRequests = ReadSearches(root) ?? webSearchRequests;
                            if (usageDeltas.Next(paused.Usage(ResponseUsage(inputTokens, outputTokens, cachedTokens, cacheWriteTokens, webSearchRequests))) is { } runningUsage)
                            {
                                yield return consumption.Publish<LlmStreamEvent>(runningUsage);
                            }
                            if (string.Equals(stopReason, "refusal", StringComparison.Ordinal)
                                && refusalExplanation is { Length: > 0 } declined)
                            {
                                yield return consumption.Publish<LlmStreamEvent>(new LlmRefusalDeltaEvent(declined));
                            }

                            break;
                        case "error":
                            throw ProviderError(root, response, data, credential, secrets);
                        case "message_stop":
                            // A server-only pause continues; a pause that also holds client calls is refused below.
                            if (string.Equals(stopReason, "pause_turn", StringComparison.Ordinal) && toolCalls.Count == 0)
                            {
                                paused.Continue(streamedContent.BuildContent(), null, [],
                                    ResponseUsage(inputTokens, outputTokens, cachedTokens, cacheWriteTokens, webSearchRequests), containerId);
                                continued = true;
                                break;
                            }

                            LlmToolCall[] completedToolCalls = toolCalls
                                .OrderBy(pair => pair.Key)
                                .Select(pair => pair.Value.Build())
                                .ToArray();
                            foreach (AnthropicToolCallBuilder builder in toolCalls.Values.Where(value => !value.Completed))
                            {
                                builder.Completed = true;
                                yield return consumption.Publish<LlmStreamEvent>(new LlmToolCallCompletedEvent(builder.Build()));
                            }

                            yield return consumption.Publish<LlmStreamEvent>(new LlmChatCompletionEvent(BuildResult(
                                connection,
                                request,
                                enforcement,
                                text.ToString(),
                                stopReason,
                                refusalCategory,
                                refusalExplanation,
                                completedToolCalls,
                                paused.Usage(ResponseUsage(inputTokens, outputTokens, cachedTokens, cacheWriteTokens, webSearchRequests)),
                                responseId,
                                observedModel,
                                () => paused.Content(streamedContent.BuildContent()),
                                containerId ?? paused.ContainerId,
                                response,
                                lastEvent,
                                credential,
                                secrets) with { Citations = [.. webSearch.Citations] }));
                            yield break;
                    }
                }

                if (continued) break;
            }

            if (continued) continue;
            throw ProtocolException(
                "Anthropic Messages ended without a terminal event.",
                response,
                lastEvent ?? string.Empty,
                credential, extraSecrets: secrets);
        }
    }

    protected virtual LlmAccountUsageSnapshot? ObserveAccountUsage(HttpResponseMessage response) =>
        AnthropicRateLimitHeaders.Parse(response.Headers, DateTimeOffset.UtcNow);

    /// <summary>
    /// Maps a response that arrived as one Message object. A valid server-only pause returns its observations and true; the
    /// paused content is kept in <paramref name="paused"/> for the next request and the final result.
    /// </summary>
    private (List<LlmStreamEvent> Events, bool Paused) ReadCompleteResponse(
        string body,
        HttpResponseMessage response,
        LlmConnection connection,
        LlmChatRequest request,
        LlmStructuredOutputEnforcement? enforcement,
        LlmCredential? credential,
        IReadOnlyList<string> secrets,
        bool reasoningText,
        AnthropicWebSearch webSearch,
        PausedTurn paused)
    {
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(body);
        }
        catch (JsonException exception)
        {
            throw ProtocolException(
                "Anthropic Messages returned a malformed response.",
                response,
                body,
                credential,
                exception, secrets);
        }

        using (document)
        {
            JsonElement root = document.RootElement;
            string? type = root.ValueKind == JsonValueKind.Object ? LlmJson.GetString(root, "type") : null;
            if (type == "error")
            {
                throw ProviderError(root, response, body, credential, secrets);
            }

            if (type != "message"
                || !root.TryGetProperty("content", out JsonElement content)
                || content.ValueKind != JsonValueKind.Array)
            {
                throw ProtocolException("Anthropic Messages returned a malformed response.", response, body, credential, extraSecrets: secrets);
            }

            List<LlmStreamEvent> hosted = [.. webSearch.Observe(content)];
            var text = new StringBuilder();
            var reasoning = new List<LlmReasoningText>();
            var toolCalls = new List<LlmToolCall>();
            foreach (JsonElement block in content.EnumerateArray())
            {
                switch (LlmJson.GetString(block, "type"))
                {
                    case "text":
                        text.Append(LlmJson.GetString(block, "text"));
                        break;
                    case "thinking" when LlmJson.GetString(block, "thinking") is { Length: > 0 } thinking:
                        if (reasoningText)
                        { reasoning.Add(new LlmReasoningText(thinking, IsSummary: true)); }
                        break;
                    case "tool_use":
                        string id = LlmJson.GetString(block, "id") ?? string.Empty;
                        string name = LlmJson.GetString(block, "name") ?? string.Empty;
                        if (id.Length == 0 || name.Length == 0)
                        {
                            throw ProtocolException("Anthropic Messages returned an incomplete tool call.", response, body, credential, extraSecrets: secrets);
                        }

                        toolCalls.Add(new LlmToolCall(
                            id,
                            name,
                            block.TryGetProperty("input", out JsonElement input) && input.ValueKind == JsonValueKind.Object
                                ? input.GetRawText()
                                : "{}"));
                        break;
                }
            }

            int? inputTokens = ReadToken(root, "usage", "input_tokens");
            int? outputTokens = ReadToken(root, "usage", "output_tokens");
            int? cachedTokens = ReadToken(root, "usage", "cache_read_input_tokens");
            int? cacheWriteTokens = ReadToken(root, "usage", "cache_creation_input_tokens");
            int? webSearchRequests = ReadSearches(root);
            string? stopReason = LlmJson.GetString(root, "stop_reason");
            string? containerId = ReadContainer(root, connection.Transport);
            // A server-only pause continues; a pause that also holds client calls is refused by BuildResult.
            if (string.Equals(stopReason, "pause_turn", StringComparison.Ordinal) && toolCalls.Count == 0)
            {
                paused.Continue(content.GetArrayLength() == 0 ? null : JsonNode.Parse(content.GetRawText())!.AsArray(), text.ToString(),
                    reasoning, ResponseUsage(inputTokens, outputTokens, cachedTokens, cacheWriteTokens, webSearchRequests), containerId);
                return (hosted, true);
            }

            string? refusalCategory = null;
            string? refusalExplanation = null;
            ReadStopDetails(root, ref refusalCategory, ref refusalExplanation);
            JsonArray? finalContent = content.GetArrayLength() == 0 ? null : JsonNode.Parse(content.GetRawText())!.AsArray();
            LlmChatResult result = BuildResult(
                connection,
                request,
                enforcement,
                paused.Text + text,
                stopReason,
                refusalCategory,
                refusalExplanation,
                [.. toolCalls],
                paused.Usage(ResponseUsage(inputTokens, outputTokens, cachedTokens, cacheWriteTokens, webSearchRequests)),
                LlmJson.GetString(root, "id"),
                ObservedModel.Read(root, "model", Transport, connection, credential, response.RequestMessage, extraSecrets: secrets),
                () => paused.Content(finalContent),
                containerId ?? paused.ContainerId,
                response,
                body,
                credential,
                secrets) with { Citations = [.. webSearch.Citations] };
            return ([.. hosted, .. CompleteResponseEvents.From(result, [.. paused.Reasoning, .. reasoning])], false);
        }
    }

    /// <summary>
    /// The paused part of one step: its native content, text, reasoning and usage so far, and the assistant message each
    /// later request sends back unchanged. Anthropic continues a paused turn from the assistant content it is sent.
    /// </summary>
    private sealed class PausedTurn(JsonObject payload)
    {
        private readonly JsonArray content = [];
        private readonly StringBuilder text = new();
        private readonly List<LlmReasoningText> reasoning = [];
        private JsonObject? message;
        private LlmUsage? usage;

        internal string Text => this.text.ToString();

        internal IReadOnlyList<LlmReasoningText> Reasoning => this.reasoning;

        internal string? ContainerId { get; private set; }

        /// <summary>Keeps one paused response and puts its content, with any earlier paused content, back in the request.</summary>
        internal void Continue(JsonArray? paused, string? pausedText, IReadOnlyList<LlmReasoningText> pausedReasoning,
            LlmUsage? responseUsage, string? containerId)
        {
            if (paused is not null) foreach (JsonNode? block in paused) this.content.Add(block?.DeepClone());
            this.text.Append(pausedText);
            this.reasoning.AddRange(pausedReasoning);
            this.usage = UsageTotals.Add(this.usage, responseUsage, first: this.message is null);
            this.ContainerId = containerId ?? this.ContainerId;
            if (this.message is null)
            {
                this.message = new JsonObject { ["role"] = "assistant" };
                payload["messages"]!.AsArray().Add(this.message);
            }
            this.message["content"] = this.content.DeepClone();
            if (this.ContainerId is not null) payload["container"] = this.ContainerId;
        }

        /// <summary>The step's usage: the paused responses' usage plus the current response's.</summary>
        internal LlmUsage? Usage(LlmUsage? responseUsage) => UsageTotals.Add(this.usage, responseUsage, first: this.message is null);

        /// <summary>The step's native content: every paused block, then the final response's, or null when there is none.</summary>
        internal JsonArray? Content(JsonArray? final)
        {
            if (this.content.Count == 0) return final;
            JsonArray all = (JsonArray)this.content.DeepClone();
            if (final is not null) foreach (JsonNode? block in final) all.Add(block?.DeepClone());
            return all;
        }

    }

    private static LlmChatResult BuildResult(
        LlmConnection connection,
        LlmChatRequest request,
        LlmStructuredOutputEnforcement? enforcement,
        string text,
        string? stopReason,
        string? refusalCategory,
        string? refusalExplanation,
        LlmToolCall[] toolCalls,
        LlmUsage? usage,
        string? responseId,
        string? observedModel,
        Func<JsonArray?> buildContent,
        string? containerId,
        HttpResponseMessage response,
        string? rawFinal,
        LlmCredential? credential,
        IReadOnlyList<string> secrets)
    {
        bool refused = string.Equals(stopReason, "refusal", StringComparison.Ordinal);
        // A server-only pause continued in the same step before this result; one that also holds client calls is invalid.
        if (string.Equals(stopReason, "pause_turn", StringComparison.Ordinal) && toolCalls.Length > 0)
            throw new LlmProviderException("Anthropic returned pause_turn with pending client tools; a mixed client/server-tool reply must end with tool_use.",
                connection.Transport, response.StatusCode);
        bool incomplete = stopReason is "max_tokens" or "model_context_window_exceeded";
        bool requiresAction = string.Equals(stopReason, "tool_use", StringComparison.Ordinal)
            || stopReason is "end_turn" or "stop_sequence" && toolCalls.Length > 0;
        LlmCompletionStatus completionStatus = refused
            ? LlmCompletionStatus.Refused
            : incomplete
                ? LlmCompletionStatus.Incomplete
                : requiresAction
                    ? LlmCompletionStatus.RequiresAction
                    : stopReason is "end_turn" or "stop_sequence"
                        ? LlmCompletionStatus.Completed : LlmCompletionStatus.Unknown;
        LlmStructuredOutputValidation? validation = request.StructuredOutput is { } structured
            && enforcement is not null
            && !requiresAction
                ? refused
                    ? new LlmStructuredOutputValidation(
                        enforcement.Value,
                        false,
                        false,
                        ["Structured output was not evaluated because the provider refused the request."])
                    : StructuredOutput.Validate(text, structured, enforcement.Value)
                : null;
        return new LlmChatResult
        {
            Text = text,
            ModelId = observedModel,
            Refusal = refused ? refusalExplanation ?? string.Empty : null,
            RefusalCategory = refused ? refusalCategory : null,
            Status = completionStatus,
            FinishReason = stopReason,
            IncompleteReason = incomplete ? stopReason : null,
            Usage = usage,
            ProviderResponseId = responseId,
            ToolCalls = completionStatus is LlmCompletionStatus.RequiresAction or LlmCompletionStatus.Unknown ? toolCalls : [],
            ContinuationState = completionStatus is LlmCompletionStatus.Completed or LlmCompletionStatus.RequiresAction
                && buildContent() is { } content
                    ? AnthropicContinuation.WithContainer(ProviderContinuationStateCodec.Encode(connection, request.ModelId, content, codec: null), containerId) : null,
            StructuredOutput = validation,
            Diagnostics = new LlmProviderDiagnostics(
                (int)response.StatusCode,
                ProviderHttp.ReadRequestId(response, credential, secrets),
                rawFinal is null ? null : SecretRedactor.Sanitize(rawFinal, credential, secrets))
        };
    }

    private static string? ReadContainer(JsonElement root, LlmTransport transport)
    {
        if (!root.TryGetProperty("container", out JsonElement container) || container.ValueKind == JsonValueKind.Null) return null;
        if (container.ValueKind != JsonValueKind.Object || LlmJson.GetString(container, "id") is not { } id || string.IsNullOrWhiteSpace(id))
            throw new LlmProviderException("Anthropic returned an invalid code-execution container identity.", transport);
        return id;
    }

    private LlmProviderException ProviderError(
        JsonElement root,
        HttpResponseMessage response,
        string raw,
        LlmCredential? credential,
        IReadOnlyList<string> secrets)
    {
        JsonElement error = LlmJson.GetObject(root, "error") ?? root;
        string safe = SecretRedactor.Sanitize(raw, credential, secrets);
        (_, string? message, string? type, _) = ProviderHttp.ReadProviderError(safe);
        return new LlmProviderException(
            message ?? "Anthropic returned a stream error.",
            Transport,
            response.StatusCode,
            type,
            ProviderHttp.ReadRequestId(response, credential, secrets),
            sanitizedResponseBody: safe,
            isContextOverflow: LlmContextOverflow.Anthropic(LlmJson.GetString(error, "type"), LlmJson.GetString(error, "message")));
    }

    public override async Task<LlmModelListing> ListModelsAsync(
        LlmConnection connection,
        CancellationToken cancellationToken = default)
    {
        _ = GetCapabilities(connection);
        LlmCredential? credential = LlmCredential.Parse(connection.Credential);
        using var consumption = SdkHttpConsumption.Enter(Http, cancellationToken); cancellationToken = consumption.Token;
        var models = new List<LlmModel>();
        string? afterId = null;

        while (true)
        {
            string query = $"?limit={ModelPageSize}"
                + (afterId is null ? string.Empty : $"&after_id={Uri.EscapeDataString(afterId)}");
            using var request = new HttpRequestMessage(
                HttpMethod.Get,
                BuildApiUri(connection, $"models{query}"));
            ApplyAnthropicHeaders(request, connection, credential);
            using HttpResponseMessage response = await Http.SendAsync(request, cancellationToken);
            string[] secrets = request.Headers.SelectMany(header => header.Value).ToArray();
            await ProviderHttp.ThrowIfUnsuccessfulAsync(
                response,
                Transport,
                credential,
                "Anthropic model discovery",
                secrets,
                ErrorReading,
                cancellationToken);
            string body = await SdkHttpConsumption.ReadAsStringAsync(response.Content, cancellationToken);
            JsonDocument document;
            try
            {
                document = JsonDocument.Parse(body);
            }
            catch (JsonException exception)
            {
                throw ProtocolException(
                    "Anthropic model discovery returned invalid JSON.",
                    response,
                    body,
                    credential,
                    exception, secrets);
            }

            using (document)
            {
                JsonElement root = document.RootElement;
                if (!root.TryGetProperty("data", out JsonElement data)
                    || data.ValueKind != JsonValueKind.Array)
                {
                    break;
                }

                foreach (JsonElement entry in data.EnumerateArray())
                {
                    string id = LlmJson.GetString(entry, "id") ?? string.Empty;
                    if (id.Length == 0)
                    {
                        continue;
                    }
                    var model = new LlmModel(id, LlmJson.GetString(entry, "display_name") ?? id)
                    {
                        CatalogEntry = entry.Clone(),
                        MaxContextTokens = entry.TryGetProperty("max_input_tokens", out JsonElement input)
                            && input.ValueKind == JsonValueKind.Number && input.TryGetInt64(out long inputTokens) ? inputTokens : null,
                        MaxOutputTokens = entry.TryGetProperty("max_tokens", out JsonElement output)
                            && output.ValueKind == JsonValueKind.Number && output.TryGetInt64(out long outputTokens) ? outputTokens : null
                    };
                    // The listed capabilities come from this entry, as generation's do once the catalog is kept.
                    models.Add(model with { Capabilities = GetCapabilities(connection with { Catalog = [model] }, id) });
                }

                // Anthropic pages model discovery. Without this the list stops at the first page.
                bool hasMore = root.TryGetProperty("has_more", out JsonElement more)
                    && more.ValueKind == JsonValueKind.True;
                afterId = LlmJson.GetString(root, "last_id");
                if (!hasMore || string.IsNullOrEmpty(afterId))
                {
                    break;
                }
            }
        }

        return consumption.Publish(new LlmModelListing([.. models.OrderBy(model => model.DisplayName, StringComparer.OrdinalIgnoreCase)], false, []));
    }

    protected virtual HttpRequestMessage CreateHttpRequest(LlmConnection connection, LlmChatRequest request, JsonObject payload, bool stream)
    {
        var result = new HttpRequestMessage(HttpMethod.Post, BuildApiUri(connection, "messages")) { Content = RequestJson.Content(payload) };
        ApplyAnthropicHeaders(result, connection, LlmCredential.Parse(connection.Credential));
        return result;
    }

    protected virtual string ReasoningModelId(string modelId) => modelId;

    protected virtual JsonObject BuildPayload(
        LlmConnection connection,
        LlmChatRequest request,
        Func<LlmToolOutput, ProjectedToolOutput> projectToolOutput,
        bool stream)
    {
        var system = new JsonArray();
        if (!string.IsNullOrWhiteSpace(request.Instructions))
        {
            system.Add(item: new JsonObject { ["type"] = "text", ["text"] = request.Instructions });
        }

        var messages = new JsonArray();
        string? containerId = null;
        foreach (LlmChatMessage message in request.Messages)
        {
            if (message.ContinuationState is not null)
            {
                JsonArray retained = ProviderContinuationStateCodec.DecodeMessage(message, connection, request.ModelId, codec: null);
                containerId = AnthropicContinuation.ReadPayload(message.ContinuationState.Payload).ContainerId ?? containerId;
                messages.Add(item: new JsonObject
                {
                    ["role"] = "assistant",
                    ["content"] = retained
                });
            }
            else if (message.Role is "system" or "developer")
            {
                system.Add(item: new JsonObject { ["type"] = "text", ["text"] = message.Content });
            }
            else if (message.Role is "user" or "assistant" || message.ToolResults.Count > 0)
            {
                var content = new JsonArray();
                foreach (LlmToolResult result in ClientTools.Functions(message.ToolResults))
                {
                    ProjectedToolOutput projected = projectToolOutput(result.Output);
                    content.Add(item: new JsonObject
                    {
                        ["type"] = "tool_result",
                        ["tool_use_id"] = result.ToolCallId,
                        ["content"] = BuildToolResultContent(projected),
                        ["is_error"] = projected.IsError
                    });
                }

                if (message.Content.Length > 0)
                {
                    content.Add(item: new JsonObject { ["type"] = "text", ["text"] = message.Content });
                }

                foreach (LlmAttachment attachment in message.Attachments.Select(LlmAttachments.RequireBinary))
                {
                    content.Add(item: attachment.Kind switch
                    {
                        LlmBinaryKind.Image or LlmBinaryKind.Document =>
                            AnthropicAttachments.BuildContentBlock(attachment),
                        _ => throw new ArgumentOutOfRangeException(nameof(request))
                    });
                }

                foreach (LlmToolCall call in ClientTools.Functions(message.ToolCalls))
                {
                    content.Add(item: new JsonObject
                    {
                        ["type"] = "tool_use",
                        ["id"] = call.Id,
                        ["name"] = call.Name,
                        ["input"] = JsonNode.Parse(call.ArgumentsJson)
                    });
                }

                messages.Add(item: new JsonObject
                {
                    ["role"] = message.ToolResults.Count > 0 ? "user" : message.Role,
                    ["content"] = content
                });
            }
        }

        var payload = new JsonObject
        {
            ["model"] = request.ModelId,
            ["max_tokens"] = request.MaxOutputTokens ?? DefaultMaxOutputTokens,
            ["messages"] = messages,
            ["stream"] = stream
        };
        if (containerId is not null) payload["container"] = containerId;
        AnthropicReasoningFields fields = AnthropicModelProfiles.Fields(
            AnthropicModelProfiles.Resolve(
                ReasoningModelId(request.ModelId),
                ILlmCatalogCapabilities.EntryFor(connection, request.ModelId))
                with { ReasoningLevels = GetCapabilities(connection, request.ModelId).ReasoningLevels },
            request.ReasoningLevel,
            request.MaxOutputTokens ?? DefaultMaxOutputTokens,
            (GetCapabilities(connection, request.ModelId).SupportsReasoningText != InferenceSupport.Unsupported));
        if (fields.Thinking is { } thinking)
        {
            payload["thinking"] = thinking;
        }
        if (fields.OutputConfig is { } outputConfig)
        {
            if (payload["output_config"] is JsonObject existing)
            {
                // Keep fields another feature already wrote, such as a response format.
                foreach ((string name, JsonNode? value) in outputConfig.ToArray())
                {
                    outputConfig.Remove(name);
                    existing[name] = value;
                }
            }
            else
            {
                payload["output_config"] = outputConfig;
            }
        }
        if (fields.MaxTokens is int maxTokens)
        {
            payload["max_tokens"] = maxTokens;
        }
        LlmStructuredOutputEnforcement? enforcement = AnthropicSchemas.Enforcement(request, GetCapabilities(connection, request.ModelId));
        if (enforcement == LlmStructuredOutputEnforcement.ProviderJsonSchema)
        {
            JsonObject output = payload["output_config"]?.AsObject() ?? new JsonObject();
            output["format"] = new JsonObject
            {
                ["type"] = "json_schema",
                ["schema"] = JsonNode.Parse(request.StructuredOutput!.Schema.GetRawText())
            };
            if (payload["output_config"] is null) payload["output_config"] = output;
        }
        if (enforcement == LlmStructuredOutputEnforcement.LocalValidationOnly && request.StructuredOutput is { } local)
            system.Add(new JsonObject { ["type"] = "text", ["text"] = StructuredOutput.Guidance(local.Schema) });
        if (system.Count > 0)
        {
            payload["system"] = system;
        }

        if (request.Temperature is double temperature)
        {
            payload["temperature"] = temperature;
        }
        if (request.TopP is { } topP) { payload["top_p"] = topP; }
        if (request.TopK is { } topK) { payload["top_k"] = topK; }
        if (request.StopSequences.Count > 0) { payload["stop_sequences"] = new JsonArray([.. request.StopSequences.Select(stop => JsonValue.Create(stop))]); }

        JsonArray tools = AnthropicTools.Resolve(connection, request).Build(ClientTools.Functions(request.Tools));
        if (AnthropicWebSearch.Definition(request) is { } webSearch) tools.Add(webSearch);
        if (tools.Count > 0) payload["tools"] = tools;

        if (tools.Count > 0
            && (request.ToolChoice is not null || request.AllowParallelToolCalls is not null))
        {
            LlmToolChoice choice = request.ToolChoice ?? new LlmToolChoice();
            var mappedChoice = choice.Mode switch
            {
                LlmToolChoiceMode.Auto => new JsonObject { ["type"] = "auto" },
                LlmToolChoiceMode.None => new JsonObject { ["type"] = "none" },
                LlmToolChoiceMode.Required => new JsonObject { ["type"] = "any" },
                LlmToolChoiceMode.Specific => new JsonObject
                {
                    ["type"] = "tool",
                    ["name"] = choice.Name
                },
                _ => throw new ArgumentOutOfRangeException(nameof(request))
            };
            if (request.AllowParallelToolCalls is bool allowParallelToolCalls)
            {
                mappedChoice["disable_parallel_tool_use"] = !allowParallelToolCalls;
            }

            payload["tool_choice"] = mappedChoice;
        }

        AnthropicToolContinuation.Validate(payload);
        AnthropicPromptCache.Apply(payload, connection, request);
        RequestJson.ApplyProviderOptions(payload, connection, request, AnthropicTools.OptionName);
        return payload;
    }

    /// <summary>A single text part stays a string; anything richer is the ordered block list.</summary>
    private static JsonNode BuildToolResultContent(ProjectedToolOutput projected)
    {
        if (projected.Parts is [SentText only])
        {
            return JsonValue.Create(only.Text);
        }

        var content = new JsonArray();
        foreach (SentToolPart part in projected.Parts)
        {
            content.Add(item: part is SentText text
                ? new JsonObject { ["type"] = "text", ["text"] = text.Text }
                : AnthropicAttachments.BuildToolPart(part));
        }
        return content;
    }

    private static void ApplyAnthropicHeaders(
        HttpRequestMessage request,
        LlmConnection connection,
        LlmCredential? credential)
    {
        ProviderHttp.ApplyHeaders(request, connection, applyApiKeyAsBearer: false);
        request.Headers.TryAddWithoutValidation("anthropic-version", AnthropicVersion);
        if (!string.IsNullOrWhiteSpace(credential?.ApiKey))
        {
            if (!request.Headers.Contains("x-api-key"))
            {
                request.Headers.TryAddWithoutValidation("x-api-key", credential.ApiKey);
            }
        }
        else if (!request.Headers.Contains("x-api-key"))
        {
            throw new InvalidOperationException("Anthropic Messages requires an API key.");
        }

        request.Headers.Accept.Clear();
        request.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/json"));
    }

    private static Uri BuildApiUri(LlmConnection connection, string path)
    {
        string endpoint = connection.Endpoint.TrimEnd('/');
        return new Uri(
            endpoint.EndsWith("/v1", StringComparison.OrdinalIgnoreCase)
                ? $"{endpoint}/{path}"
                : $"{endpoint}/v1/{path}",
            UriKind.Absolute);
    }

    private static void ReadStopDetails(
        JsonElement element,
        ref string? category,
        ref string? explanation)
    {
        if (LlmJson.GetObject(element, "stop_details") is { } details)
        {
            category = LlmJson.GetString(details, "category") ?? category;
            explanation = LlmJson.GetString(details, "explanation") ?? explanation;
        }
    }

    private static LlmUsage? ResponseUsage(int? input, int? output, int? cached, int? written, int? searches)
    {
        LlmUsage? usage = AnthropicUsage.Create(input, output, cached, written);
        return searches is null ? usage : (usage ?? new LlmUsage(null, null, null)) with
        { HostedToolCalls = new Dictionary<LlmHostedToolKind, int> { [LlmHostedToolKind.WebSearch] = searches.Value } };
    }

    private static int? ReadSearches(JsonElement root) =>
        LlmJson.GetObject(root, "usage") is { } usage && LlmJson.GetObject(usage, "server_tool_use") is { } server
            ? LlmJson.GetInt(server, "web_search_requests") : null;

    private static int? ReadToken(JsonElement root, string objectName, string propertyName) =>
        LlmJson.GetObject(root, objectName) is { } usage
            ? LlmJson.GetInt(usage, propertyName)
            : null;

    private sealed class AnthropicToolCallBuilder(string id, string name)
    {
        public string Id { get; } = id;

        public string Name { get; } = name;

        public string? InitialArguments { get; set; }

        public StringBuilder Arguments { get; } = new();

        public bool Completed { get; set; }

        public LlmToolCall Build() => new(
            Id,
            Name,
            Arguments.Length > 0 ? Arguments.ToString() : InitialArguments ?? "{}");
    }
}
