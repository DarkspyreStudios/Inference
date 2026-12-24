using Darkspyre.Common.Telemetry;
using Darkspyre.Inference.Common;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Darkspyre.Inference.Common.LLM;
using Darkspyre.Inference.Common.Resources;
using Darkspyre.Inference.Connect.LLM.Internal;

namespace Darkspyre.Inference.Connect.LLM.Providers;

/// <summary>A stream idle limit and the provider code of the failure it raises.</summary>
internal readonly record struct ResponsesStreamIdle(TimeSpan After, string ProviderCode);

/// <summary>Shared Responses projection, streaming and retained-output mapping.</summary>
internal abstract class ResponsesLlmClientBase(HttpClient http) : LlmClientBase(http), ILlmContextEstimator, ILlmContinuationCodecSource
{
    public string? EstimateDiagnostic => null;

    /// <inheritdoc />
    protected override ProviderErrorReading ErrorReading => ProviderErrorReading.Responses;

    /// <summary>The codec that encodes and replays this provider's continuation state, or null when the client keeps the
    /// shared static rules of <see cref="ProviderContinuationStateCodec"/>. Default null.</summary>
    public virtual ILlmContinuationCodec? ContinuationCodec => null;

    /// <summary>Counts the tokens of encrypted state in the projected input and removes the fields it counted. Default 0.</summary>
    protected virtual long CountEncryptedState(JsonArray input) => 0;

    /// <summary>Whether the payload carries a reasoning object for a model with these capabilities. Default true.</summary>
    protected virtual bool SendsReasoning(LlmProviderCapabilities capabilities) => true;

    /// <summary>Reports reasoning-effort, reasoning-summaries and service-tier after the seven required names, each only
    /// where this payload may actually send it for the model. The payload writes temperature, top_p and
    /// max_output_tokens, so a kept value of those is reported as the normalization leaves it at each reasoning level;
    /// it writes no top_k or penalty, so those stay not sent.</summary>
    public override IReadOnlyList<LlmRequestSetting> DescribeRequestSettings(LlmConnection connection, string modelId)
    {
        List<LlmRequestSetting> settings = [.. base.DescribeRequestSettings(connection, modelId)];
        LlmProviderCapabilities capabilities = GetCapabilities(connection, modelId);
        string[] keptNames = [LlmRequestSettingNames.Temperature, LlmRequestSettingNames.TopP, LlmRequestSettingNames.MaxOutputTokens];
        foreach (string name in keptNames)
        {
            if (LlmModelValueDescriptions.Describe(connection, modelId, name, capabilities) is { } kept)
            {
                settings[settings.FindIndex(setting => setting.Name == name)] = kept;
            }
        }

        bool offersReasoning = SendsReasoning(capabilities)
            && capabilities.ReasoningLevels.Any(static level => level > LlmReasoningLevel.None);
        if (offersReasoning)
        {
            settings.Add(new(LlmRequestSettingNames.ReasoningEffort, null,
                LlmRequestSettingSource.VariesWithRequest, "reasoning level"));
        }

        if (offersReasoning && capabilities.SupportsReasoningText != InferenceSupport.Unsupported)
        {
            settings.Add(new(LlmRequestSettingNames.ReasoningSummaries, "auto",
                LlmRequestSettingSource.VariesWithRequest,
                ReasonsByDefault(connection, modelId)
                    ? "sent unless the reasoning level is none"
                    : "sent only when the session picks a level other than none"));
        }

        if (capabilities.ServiceTiers.Count > 0)
        {
            settings.Add(new(LlmRequestSettingNames.ServiceTier, null,
                LlmRequestSettingSource.VariesWithRequest, "service tier"));
        }

        return settings;
    }

    /// <summary>The terminal status a stream event's type gives when the response carries none. Default null.</summary>
    protected virtual string? TerminalStatusFromEvent(JsonElement eventRoot) => null;

    /// <summary>The local o200k estimate of the request; see <see cref="LocalEstimate"/>. A provider with its own
    /// tokenizer overrides it.</summary>
    public virtual ValueTask<ContextEstimate?> EstimateAsync(LlmConnection connection, LlmChatRequest request,
        IReadOnlyDictionary<InferenceResourceReference, InferenceResourceDescriptor?> resources,
        CancellationToken cancellationToken) =>
        ValueTask.FromResult<ContextEstimate?>(LocalEstimate(connection, request, resources));

    /// <summary>
    /// Validates the request and counts its Responses projection with the bundled o200k encoding, without I/O. Media and
    /// caller-owned resources are counted from their sizes.
    /// </summary>
    protected ContextEstimate LocalEstimate(LlmConnection connection, LlmChatRequest request,
        IReadOnlyDictionary<InferenceResourceReference, InferenceResourceDescriptor?> resources)
    {
        LlmProviderCapabilities capabilities = GetCapabilities(connection, request.ModelId);
        ValidateRequest(connection, request, capabilities);
        var enforcement = ResolveStructuredOutputEnforcement(connection, request, capabilities);
        // Attachments, binary tool parts and caller-owned resources are counted by AttachmentTokens and the resolved
        // descriptors; the tokenized projection leaves them out. Accounting never reads or uploads resource content.
        IReadOnlyList<LlmChatMessage> sent = request.Messages;
        request = request with { Resources = null, Messages = [.. sent.Select(WithoutMedia)] };
        JsonObject payload = BuildPayload(connection, request, enforcement, (capabilities.SupportsStreaming != InferenceSupport.Unsupported));
        RequestJson.ApplyProviderOptions(payload, connection, request);

        // The size is the request actually being sent, tokenized locally. A count the provider reported for an earlier
        // request describes that request, not this one, so none is used (Brandon, 2026-10-11).
        long media = checked(sent.Sum(MediaTokens) + ResourceSizes.Tokens(sent, sent, resources));
        // Tokenize the actual textual projection, including schemas/framing. This is an estimate:
        // server framing/current-model tokenization can differ from the bundled o200k encoding.
        var input = new JsonObject
        {
            ["input"] = payload["input"]?.DeepClone(),
            ["instructions"] = payload["instructions"]?.DeepClone(),
            ["tools"] = payload["tools"]?.DeepClone(),
            ["text"] = payload["text"]?.DeepClone()
        };
        long cipherTokens = CountEncryptedState((JsonArray)input["input"]!);
        return new ContextEstimate(checked(LocalTokenCount.Count(DecodedText(input)) + cipherTokens + media));
    }

    /// <summary>
    /// The projection's property names and string values, decoded, as the model reads them. Tokenizing the wire JSON
    /// instead counts its escapes: a tool result holding JSON sends each quote as an escape sequence the model never
    /// reads, so the wire count runs well above the server's (Brandon, 2026-10-12).
    /// </summary>
    internal static string DecodedText(JsonNode? node)
    {
        var text = new StringBuilder();
        Append(node);
        return text.ToString();

        void Append(JsonNode? current)
        {
            switch (current)
            {
                case JsonObject item:
                    foreach ((string name, JsonNode? value) in item)
                    {
                        text.Append(name).Append(' ');
                        Append(value);
                    }
                    break;
                case JsonArray items:
                    foreach (JsonNode? value in items) Append(value);
                    break;
                case JsonValue value:
                    text.Append(value.GetValueKind() == JsonValueKind.String ? value.GetValue<string>() : value.ToJsonString()).Append(' ');
                    break;
            }
        }
    }

    /// <summary>The message as the tokenizer counts it: without attachments, binary tool parts or resource parts.</summary>
    private static LlmChatMessage WithoutMedia(LlmChatMessage message) => message with
    {
        Attachments = [],
        ToolResults = [.. message.ToolResults.Select(result => result is LlmToolResult function
            ? function with { Output = function.Output with { Parts = [.. function.Output.Parts.Where(part => !IsMedia(part))] } }
            : result)]
    };

    private static bool IsMedia(LlmToolOutputPart part) =>
        part is LlmToolOutputBinary or LlmToolOutputResource { Data: not null } or LlmToolOutputSessionResource;

    /// <summary>The AttachmentTokens cost of a message's inline attachments and binary tool parts.</summary>
    private static long MediaTokens(LlmChatMessage message)
    {
        long tokens = 0;
        foreach (LlmAttachment attachment in message.Attachments.OfType<LlmAttachment>())
            tokens = checked(tokens + AttachmentTokens.Estimate(attachment.Kind, attachment.MediaType, attachment.Data.Span));
        foreach (LlmToolOutputPart part in message.ToolResults.OfType<LlmToolResult>().SelectMany(result => result.Output.Parts))
            tokens = checked(tokens + part switch
            {
                LlmToolOutputBinary binary => AttachmentTokens.Estimate(binary.Kind, binary.MediaType, binary.Data.Span),
                LlmToolOutputResource { Data: { } data } resource =>
                    AttachmentTokens.Estimate(resource.BodyKind!.Value, resource.MediaType, data.Span),
                _ => 0
            });
        return tokens;
    }

    /// <summary>Sends the request under native tool names and reports the calls under their logical names.</summary>
    public override async IAsyncEnumerable<LlmStreamEvent> StreamAsync(LlmConnection connection, LlmChatRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        LlmToolNames names = ToolNames(request);
        LlmToolCall Logical(LlmToolCall call) => call with { Name = names.Logical(call.Name) ?? call.Name };
        await foreach (LlmStreamEvent item in StreamCoreAsync(connection, request, cancellationToken).ConfigureAwait(false))
        {
            yield return item switch
            {
                LlmToolCallStartedEvent started => started with { Name = names.Logical(started.Name) ?? started.Name },
                LlmToolCallCompletedEvent completed => completed with { ToolCall = Logical(completed.ToolCall) },
                LlmChatCompletionEvent completion => completion with
                {
                    Result = completion.Result with
                    {
                        ToolCalls = [.. completion.Result.ToolCalls.Select(call => call is LlmToolCall function ? Logical(function) : call)]
                    }
                },
                _ => item
            };
        }
    }

    /// <summary>The request's tool names under the OpenAI function-name rule.</summary>
    private static LlmToolNames ToolNames(LlmChatRequest request) =>
        LlmToolNames.Create(request.Tools.OfType<LlmToolDefinition>().Select(tool => tool.Name), IsValidFunctionName);

    private static bool IsValidFunctionName(string name) =>
        name.Length is > 0 and <= 64 && name.All(character => char.IsAsciiLetterOrDigit(character) || character is '_' or '-');

    /// <summary>The managed agent abilities of every Responses client (DSA-919 5.9 Codex column).</summary>
    protected static LlmAgentCapabilities ManagedAbilities { get; } = ManagedAgentPolicy.Capabilities with
    {
        SupportsShellTools = InferenceSupport.Unsupported,
        SupportsNativeResume = InferenceSupport.Unsupported,
        SupportsExternalToolHandoff = InferenceSupport.Supported,
        SupportsFallbackModels = InferenceSupport.Unsupported,
        SupportsTurnCap = InferenceSupport.Supported
    };

    private async IAsyncEnumerable<LlmStreamEvent> StreamCoreAsync(LlmConnection connection, LlmChatRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        using var consumption = SdkHttpConsumption.Enter(Http, cancellationToken);
        cancellationToken = consumption.Token;
        void Fence() { cancellationToken.ThrowIfCancellationRequested(); consumption.Fence(); cancellationToken.ThrowIfCancellationRequested(); }
        Fence();
        request = ClientTools.Snapshot(request);
        LlmProviderCapabilities capabilities = GetCapabilities(connection, request.ModelId);
        ValidateRequest(connection, request, capabilities);
        LlmStructuredOutputEnforcement? enforcement = ResolveStructuredOutputEnforcement(connection, request, capabilities);
        bool resourceAdmitted = request.Resources is not null;

        LlmResourcePreparation? resources = null;
        IAsyncEnumerator<LlmStreamEvent>? iterator = null;
        Exception? failure = null;
        LlmChatCompletionEvent? terminal = null;
        try
        {
            try
            {
                if (request.Resources is not null)
                {
                    resources = await LlmResourcePreparation.PrepareInlineAsync(request, Fence, cancellationToken, includeSelection: false).ConfigureAwait(false);
                    ValidateRequest(connection, resources.Request, capabilities);
                    Fence();
                    request = resources.Request;
                }
                JsonObject payload = BuildPayload(connection, request, enforcement, (capabilities.SupportsStreaming != InferenceSupport.Unsupported), resources);
                RequestJson.ApplyProviderOptions(payload, connection, request);
                IReadOnlyList<string> mcpSecrets = await RemoteMcpAuthorization.ApplyAsync(payload, request.HostedTools, cancellationToken)
                    .ConfigureAwait(false);
                Fence();
                iterator = StreamResponseAsync(connection, request, payload, capabilities, enforcement, consumption, resources is not null,
                        mcpSecrets, cancellationToken)
                    .GetAsyncEnumerator(cancellationToken);
            }
            catch (Exception error)
            {
                failure = resources is null ? error : LlmResourcePreparation.AsResourceFailure(error, cancellationToken);
                ExceptionDispatchInfo.Capture(failure).Throw();
                throw;
            }
            while (true)
            {
                bool moved;
                try { moved = await iterator.MoveNextAsync().ConfigureAwait(false); Fence(); }
                catch (Exception error)
                {
                    failure = resources is null ? error : LlmResourcePreparation.AsResourceFailure(error, cancellationToken);
                    ExceptionDispatchInfo.Capture(failure).Throw();
                    throw;
                }
                if (!moved) break;
                if (resources is not null && iterator.Current is LlmChatCompletionEvent completion) terminal = completion;
                else yield return iterator.Current;
            }
        }
        finally
        {
            var cleanup = new List<Exception>();
            try { if (iterator is not null) await iterator.DisposeAsync().ConfigureAwait(false); }
            catch (Exception error) { cleanup.Add(resources is null ? error : LlmResourcePreparation.AsCleanupFailure(error, refusedOwner: iterator)); }
            try { if (resources is not null) await resources.DisposeAsync().ConfigureAwait(false); }
            catch (Exception error) { cleanup.Add(LlmResourcePreparation.AsResourceFailure(error, cancellationToken)); }
            if (cleanup.Count > 0)
            {
                if (failure is not null) cleanup.Insert(0, failure);
                if (cleanup.Count == 1) ExceptionDispatchInfo.Capture(cleanup[0]).Throw();
                ExceptionDispatchInfo.Capture(new AggregateException(cleanup)).Throw();
            }
        }
        try { Fence(); }
        catch (Exception error) when (resourceAdmitted)
        { ExceptionDispatchInfo.Capture(LlmResourcePreparation.AsResourceFailure(error, cancellationToken)).Throw(); throw; }
        if (terminal is not null) yield return terminal;
    }

    private async IAsyncEnumerable<LlmStreamEvent> StreamResponseAsync(LlmConnection connection, LlmChatRequest request,
        JsonObject payload, LlmProviderCapabilities capabilities, LlmStructuredOutputEnforcement? enforcement,
        SdkHttpConsumption.Operation consumption, bool resourceAdmitted, IReadOnlyList<string> payloadSecrets,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        HttpRequestMessage? httpRequest = null;
        HttpResponseMessage? response = null;
        Stream? stream = null;
        IAsyncEnumerator<LlmStreamEvent>? body = null;
        RequestTelemetry? timing = null;
        Exception? failure = null;
        try
        {
            LlmCredential? credential;
            string[] secrets;
            LlmStreamEvent? observation;
            LlmStreamEvent? versionObservation;
            try
            {
                httpRequest = new(HttpMethod.Post, BuildRequestUri(connection, request)) { Content = RequestJson.Content(payload) };
                ApplyRequestHeaders(httpRequest, connection, request);
                credential = LlmCredential.Parse(connection.Credential);
                timing = request.Telemetry?.Begin();
                timing?.Sent();
                response = await SendResponsesAsync(httpRequest, payload, connection, request, cancellationToken).ConfigureAwait(false);
                secrets = [.. httpRequest.Headers.SelectMany(header => header.Value), .. payloadSecrets,
                    .. AdditionalProtectedValues(connection)];
                observation = ObserveAccountUsage(response) is { } observed
                    ? consumption.Publish<LlmStreamEvent>(new AccountUsageObservedEvent(observed)) : null;
                versionObservation = ObserveModelListVersion(response) is { } version
                    ? consumption.Publish<LlmStreamEvent>(new ModelListVersionObservedEvent(version)) : null;
            }
            catch (Exception error) { failure = error; throw; }
            if (observation is not null) yield return observation;
            if (versionObservation is not null) yield return versionObservation;
            try
            {
                await ThrowIfUnsuccessfulAsync(response, credential, secrets, cancellationToken).ConfigureAwait(false);
                if ((capabilities.SupportsStreaming != InferenceSupport.Unsupported))
                    stream = await SdkHttpConsumption.ReadAsStreamAsync(response.Content, cancellationToken).ConfigureAwait(false);
                body = ReadResponseBodyAsync(connection, request, response, stream, capabilities, enforcement, credential, consumption, secrets, timing, cancellationToken)
                    .GetAsyncEnumerator(cancellationToken);
            }
            catch (Exception error) { failure = error; throw; }
            while (true)
            {
                bool moved;
                try { moved = await body.MoveNextAsync().ConfigureAwait(false); }
                catch (Exception error) { failure = error; throw; }
                if (!moved) break;
                yield return body.Current;
            }
        }
        finally
        {
            var cleanup = new List<Exception>();
            void Record(Exception error, object? refusedOwner = null) => cleanup.Add(resourceAdmitted
                ? LlmResourcePreparation.AsCleanupFailure(error, refusedOwner: refusedOwner) : error);
            bool bodyRefused = false;
            try { if (body is not null) await body.DisposeAsync().ConfigureAwait(false); }
            catch (Exception error) { bodyRefused = true; Record(error, (body, stream, response)); }
            bool streamRefused = false;
            try { if (!bodyRefused && stream is not null) await stream.DisposeAsync().ConfigureAwait(false); }
            catch (Exception error) { streamRefused = true; Record(error, (stream, response)); }
            // Response content owns the same stream; a refused release cannot be retried through its owner.
            if (!bodyRefused && !streamRefused)
            {
                try { response?.Dispose(); }
                catch (Exception error) { Record(error, response); }
            }
            try { httpRequest?.Dispose(); }
            catch (Exception error) { Record(error, httpRequest); }
            if (cleanup.Count > 0)
            {
                if (failure is not null) cleanup.Insert(0, failure);
                if (cleanup.Count == 1) ExceptionDispatchInfo.Capture(cleanup[0]).Throw();
                ExceptionDispatchInfo.Capture(new AggregateException(cleanup)).Throw();
            }
        }
    }

    /// <summary>Sends a Responses request and returns its response, whose content is the SSE body.</summary>
    protected virtual Task<HttpResponseMessage> SendResponsesAsync(HttpRequestMessage request, JsonObject payload,
        LlmConnection connection, LlmChatRequest chat, CancellationToken cancellationToken) =>
        Http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken);

    /// <summary>An account-usage reading carried by a stream event, or null.</summary>
    protected virtual LlmAccountUsageSnapshot? ObserveStreamUsage(string? type, JsonElement root) => null;

    /// <summary>The provider's current model-list version carried by a response, or null.</summary>
    protected virtual string? ObserveModelListVersion(HttpResponseMessage response) => null;

    /// <summary>The provider's current model-list version carried by a stream event, or null.</summary>
    protected virtual string? ObserveModelListVersion(string? type, JsonElement root) => null;

    /// <summary>How long the stream may stay silent before the step fails, and the provider code of that failure, or null
    /// for no limit. Default null.</summary>
    protected virtual ResponsesStreamIdle? StreamIdle(LlmConnection connection, string modelId) => null;

    /// <summary>The clock the stream idle timeout runs on.</summary>
    protected virtual TimeProvider StreamClock => TimeProvider.System;

    /// <summary>Whether a non-overflow stream error is classified as interrupted and eligible for replay.</summary>
    protected virtual bool RetriesStreamError(JsonElement errorEvent) =>
        // A gateway's bare error object whose code asks for a later attempt interrupts the stream; any other is final.
        LlmJson.GetString(errorEvent, "type") is null && LlmJson.GetObject(errorEvent, "error") is { } bare
            && LlmJson.GetInt(bare, "code") is 429 or 502 or 503 or 504;

    /// <summary>Observes an event before base handling; a returned exception ends the stream.</summary>
    protected virtual Exception? ObserveStreamEvent(string? type, JsonElement root, HttpResponseMessage response) => null;

    /// <summary>Observes the terminal response before completion; a returned exception ends the stream.</summary>
    protected virtual Exception? ObserveTerminalResponse(JsonElement terminalEvent, HttpResponseMessage response) => null;

    private async IAsyncEnumerable<string> ReadResponseDataAsync(Stream stream, HttpResponseMessage response, ResponsesStreamIdle? idle,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        using var timer = idle is null ? null : new CancellationTokenSource(Timeout.InfiniteTimeSpan, StreamClock);
        using var linked = timer is null ? null : CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, timer.Token);
        CancellationToken readToken = linked?.Token ?? cancellationToken;
        await using var data = Sse.ReadDataPayloadsAsync(stream, readToken).GetAsyncEnumerator(readToken);
        while (true)
        {
            bool moved;
            timer?.CancelAfter(idle!.Value.After);
            try { moved = await data.MoveNextAsync().ConfigureAwait(false); }
            catch (OperationCanceledException) when (timer?.IsCancellationRequested == true && !cancellationToken.IsCancellationRequested)
            {
                throw new LlmProviderException($"The model stopped responding after {(int)idle!.Value.After.TotalSeconds}s.",
                    Transport, response.StatusCode, idle.Value.ProviderCode);
            }
            catch (IOException error) when (!cancellationToken.IsCancellationRequested)
            {
                throw new LlmProviderException("The model response stream was interrupted.", Transport,
                    statusCode: response.StatusCode, innerException: error, isResponseStreamInterrupted: true);
            }
            if (!moved) yield break;
            yield return data.Current;
        }
    }

    private async IAsyncEnumerable<LlmStreamEvent> ReadResponseBodyAsync(LlmConnection connection, LlmChatRequest request,
        HttpResponseMessage response, Stream? stream, LlmProviderCapabilities capabilities, LlmStructuredOutputEnforcement? enforcement,
        LlmCredential? credential, SdkHttpConsumption.Operation consumption,
        IReadOnlyList<string> secrets, RequestTelemetry? timing, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        if ((capabilities.SupportsStreaming == InferenceSupport.Unsupported))
        {
            string body = await SdkHttpConsumption.ReadAsStringAsync(response.Content, cancellationToken);
            TelemetryStamp received = timing?.NeedsContent == true ? TelemetryStamp.Capture() : default;
            foreach (LlmStreamEvent completeEvent in await ReadCompleteResponseAsync(
                         body, response, request, enforcement, credential, connection, (capabilities.SupportsReasoningText != InferenceSupport.Unsupported),
                         secrets, cancellationToken).ConfigureAwait(false))
            {
                timing?.Observe(completeEvent, received);
                yield return consumption.Publish<LlmStreamEvent>(completeEvent);
            }

            yield break;
        }

        var text = new StringBuilder();
        var refusal = new StringBuilder();
        var toolCallStream = new OpenAiToolCallStream();
        ResponsesHostedToolObserver hosted = CreateHostedToolObserver(() =>
            ProtocolException($"{ResponseName} returned a malformed hosted-tool observation.", response, string.Empty, credential,
                extraSecrets: secrets));
        var completedOutput = new SortedDictionary<int, JsonElement>();
        bool completed = false;
        string? observedModel = null;

        await foreach (string data in ReadResponseDataAsync(stream!, response, StreamIdle(connection, request.ModelId), cancellationToken))
        {
            TelemetryStamp received = timing?.NeedsContent == true ? TelemetryStamp.Capture() : default;
            if (data == "[DONE]")
            {
                continue;
            }

            JsonDocument document;
            try
            {
                document = JsonDocument.Parse(data);
            }
            catch (JsonException exception)
            {
                throw ProtocolException(
                    $"{ResponseName} returned a malformed stream event.",
                    response,
                    data,
                    credential,
                    exception, secrets);
            }

            using (document)
            {
                JsonElement root = document.RootElement;
                string? type = LlmJson.GetString(root, "type");
                if (LlmJson.GetObject(root, "response") is { } modelResponse)
                    observedModel = ObservedModel.Read(modelResponse, "model", Transport, connection,
                        credential, response.RequestMessage, observedModel, secrets);
                if (ObserveStreamEvent(type, root, response) is { } eventFailure) throw eventFailure;
                if (ObserveStreamUsage(type, root) is { } usage)
                    yield return consumption.Publish<LlmStreamEvent>(new AccountUsageObservedEvent(usage));
                if (ObserveModelListVersion(type, root) is { } version)
                    yield return consumption.Publish<LlmStreamEvent>(new ModelListVersionObservedEvent(version));
                foreach (LlmStreamEvent observed in hosted.Observe(root))
                {
                    timing?.Observe(observed, received);
                    yield return consumption.Publish(observed);
                }
                switch (type)
                {
                    case "response.text.delta":
                    case "response.output_text.delta":
                        {
                            string delta = LlmJson.GetString(root, "delta") ?? string.Empty;
                            if (delta.Length > 0)
                            {
                                text.Append(delta);
                                timing?.Content(received);
                                yield return consumption.Publish<LlmStreamEvent>(new LlmTextDeltaEvent(delta));
                            }

                            break;
                        }

                    case "response.reasoning_summary_text.delta":
                    case "response.reasoning_text.delta":
                        if (LlmJson.GetString(root, "delta") is { Length: > 0 } reasoning)
                        {
                            timing?.Content(received);
                            if (capabilities.SupportsReasoningText != InferenceSupport.Unsupported)
                                yield return consumption.Publish<LlmStreamEvent>(new LlmReasoningDeltaEvent(reasoning,
                                    type == "response.reasoning_summary_text.delta"));
                        }
                        break;
                    case "response.refusal.delta":
                        {
                            string delta = LlmJson.GetString(root, "delta") ?? string.Empty;
                            if (delta.Length > 0)
                            {
                                refusal.Append(delta);
                                yield return consumption.Publish<LlmStreamEvent>(new LlmRefusalDeltaEvent(delta));
                            }

                            break;
                        }

                    case "response.output_item.added":
                        if (root.TryGetProperty("item", out JsonElement addedItem)
                            && LlmJson.GetString(addedItem, "type") == "function_call"
                            && (LlmJson.GetString(addedItem, "name") is { Length: > 0 }
                                || LlmJson.GetString(addedItem, "arguments") is { Length: > 0 }))
                            timing?.Content(received);
                        foreach (LlmStreamEvent toolEvent in toolCallStream.ObserveAdded(root))
                        {
                            timing?.Observe(toolEvent, received);
                            yield return consumption.Publish<LlmStreamEvent>(toolEvent);
                        }

                        break;

                    case "response.function_call_arguments.delta":
                        if (LlmJson.GetString(root, "delta") is { Length: > 0 }) timing?.Content(received);
                        foreach (LlmStreamEvent toolEvent in toolCallStream.ObserveArgumentsDelta(root))
                        {
                            timing?.Observe(toolEvent, received);
                            yield return consumption.Publish<LlmStreamEvent>(toolEvent);
                        }

                        break;

                    case "response.output_item.done":
                        if (root.TryGetProperty("item", out var outputItem))
                        {
                            int index = LlmJson.GetInt(root, "output_index") ?? completedOutput.Count;
                            completedOutput[index] = outputItem.Clone();
                        }
                        foreach (LlmStreamEvent toolEvent in toolCallStream.ObserveDone(root))
                        {
                            timing?.Observe(toolEvent, received);
                            yield return consumption.Publish<LlmStreamEvent>(toolEvent);
                        }

                        break;

                    case "response.completed":
                    case "response.incomplete":
                    case "response.failed":
                    case "response.cancelled":
                        {
                            if (ObserveTerminalResponse(root, response) is { } terminalFailure) throw terminalFailure;
                            JsonElement terminalOutput = CompleteOutput(root, completedOutput, Transport);
                            LlmChatResult result = BuildResult(
                                terminalOutput,
                                response,
                                data,
                                text.ToString(),
                                refusal.ToString(),
                                request.StructuredOutput,
                                enforcement,
                                credential,
                                connection,
                                request.ModelId,
                                observedModel,
                                secrets);
                            if (result.Text.Length > 0) timing?.Content(received);
                            foreach (LlmStreamEvent toolEvent in toolCallStream.CompleteMissing(result.ToolCalls,
                                         emitMissingArguments: false))
                            {
                                timing?.Observe(toolEvent, received);
                                yield return consumption.Publish<LlmStreamEvent>(toolEvent);
                            }

                            foreach (LlmStreamEvent toolEvent in await hosted.CompleteAsync(root, cancellationToken).ConfigureAwait(false))
                            {
                                timing?.Observe(toolEvent, received);
                                yield return consumption.Publish(toolEvent);
                            }
                            result = hosted.Decorate(result);

                            completed = true;
                            yield return consumption.Publish<LlmStreamEvent>(new LlmChatCompletionEvent(result));
                            break;
                        }

                    case "error":
                    // A gateway reports its error as a bare error object, with no event type.
                    case null when LlmJson.GetObject(root, "error") is not null:
                        throw StreamError(root, response, data, credential, secrets);
                }
            }

            if (completed)
            {
                yield break;
            }
        }

        throw new LlmProviderException("The model response stream was interrupted.", Transport,
            statusCode: response.StatusCode, isResponseStreamInterrupted: true);
    }

    /// <summary>
    /// Throws the provider failure for an unsuccessful Responses request. The default reads the error through
    /// <see cref="ProviderHttp"/>; a provider with its own error body overrides it.
    /// </summary>
    /// <param name="response">The provider response, read only when it is unsuccessful.</param>
    /// <param name="credential">The connection credential, redacted from the failure.</param>
    /// <param name="secrets">The request header values, redacted from the failure.</param>
    /// <param name="cancellationToken">Cancels reading the error body.</param>
    protected virtual Task ThrowIfUnsuccessfulAsync(HttpResponseMessage response, LlmCredential? credential,
        IReadOnlyList<string> secrets, CancellationToken cancellationToken) =>
        ProviderHttp.ThrowIfUnsuccessfulAsync(response, Transport, credential, "OpenAI Responses request", secrets, ErrorReading,
            cancellationToken);

    /// <summary>
    /// Maps the provider's terminal <c>status</c> to a completion status. A null result keeps the base mapping. A reply
    /// with a refusal is <see cref="LlmCompletionStatus.Refused"/> before this hook runs.
    /// </summary>
    /// <param name="status">The terminal response's <c>status</c>.</param>
    /// <param name="incompleteReason">The terminal response's <c>incomplete_details.reason</c>, or null.</param>
    protected virtual LlmCompletionStatus? MapCompletionStatus(string status, string? incompleteReason) => null;

    /// <summary>Account usage read from a response's headers. Default null.</summary>
    protected virtual LlmAccountUsageSnapshot? ObserveAccountUsage(HttpResponseMessage response) => null;

    /// <summary>The hosted-call observer; the default recognises the OpenAI Responses hosted item types. It reports the
    /// hosted calls and citations of one reply; the payload carries a hosted tool only when the request asks for it.</summary>
    protected virtual ResponsesHostedToolObserver CreateHostedToolObserver(Func<Exception> malformed) =>
        new ResponsesHostedToolsObserver(malformed);

    private const string ResponseName = "OpenAI Responses";

    protected virtual Uri BuildRequestUri(LlmConnection connection, LlmChatRequest request) =>
        ProviderHttp.BuildUri(connection, "responses");

    /// <summary>
    /// Maps a response that arrived as one Response object. Reasoning comes from the reasoning items in output order.
    /// </summary>
    private async Task<IReadOnlyList<LlmStreamEvent>> ReadCompleteResponseAsync(
        string body,
        HttpResponseMessage response,
        LlmChatRequest request,
        LlmStructuredOutputEnforcement? enforcement,
        LlmCredential? credential,
        LlmConnection connection,
        bool reasoningText, IReadOnlyList<string> secrets, CancellationToken token)
    {
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(body);
        }
        catch (JsonException exception)
        {
            throw ProtocolException(
                $"{ResponseName} returned a malformed response.",
                response,
                body,
                credential,
                exception, secrets);
        }

        using (document)
        {
            JsonElement root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                throw ProtocolException($"{ResponseName} returned a malformed response.", response,
                    body, credential, extraSecrets: secrets);
            }

            LlmChatResult result = BuildResult(
                root,
                response,
                body,
                string.Empty,
                string.Empty,
                request.StructuredOutput,
                enforcement,
                credential,
                connection,
                request.ModelId, extraSecrets: secrets);
            ResponsesHostedToolObserver hosted = CreateHostedToolObserver(() =>
                ProtocolException($"{ResponseName} returned a malformed hosted-tool observation.", response, string.Empty, credential,
                    extraSecrets: secrets));
            IReadOnlyList<LlmStreamEvent> hostedEvents = await hosted.CompleteAsync(root, token).ConfigureAwait(false);
            result = hosted.Decorate(result);
            var observed = CompleteResponseEvents.From(result, reasoningText ? ReadReasoning(root) : []).ToList();
            observed.InsertRange(observed.Count - 1, hostedEvents);
            return observed;
        }
    }

    private static List<LlmReasoningText> ReadReasoning(JsonElement root)
    {
        var reasoning = new List<LlmReasoningText>();
        if (!root.TryGetProperty("output", out JsonElement output) || output.ValueKind != JsonValueKind.Array)
        {
            return reasoning;
        }

        foreach (JsonElement item in output.EnumerateArray())
        {
            if (LlmJson.GetString(item, "type") != "reasoning")
            {
                continue;
            }

            AddReasoning(item, "summary", "summary_text", isSummary: true);
            AddReasoning(item, "content", "reasoning_text", isSummary: false);
        }

        return reasoning;

        void AddReasoning(JsonElement item, string property, string partType, bool isSummary)
        {
            if (!item.TryGetProperty(property, out JsonElement parts) || parts.ValueKind != JsonValueKind.Array)
            {
                return;
            }

            foreach (JsonElement part in parts.EnumerateArray())
            {
                if (LlmJson.GetString(part, "type") == partType && LlmJson.GetString(part, "text") is { } text)
                {
                    reasoning.Add(new LlmReasoningText(text, isSummary));
                }
            }
        }
    }

    protected virtual JsonObject BuildPayload(
        LlmConnection connection,
        LlmChatRequest request,
        LlmStructuredOutputEnforcement? enforcement,
        bool stream,
        LlmResourcePreparation? resources = null)
    {
        JsonArray input = OpenAiResponsesTools.BuildInput(
            request,
            connection,
            OpenAiResponsesTools.BuildMessage,
            output => ProjectToolOutput(connection, request.ModelId, output),
            ContinuationCodec);

        var payload = new JsonObject
        {
            ["model"] = request.ModelId,
            ["input"] = input,
            ["stream"] = stream,
            ["store"] = false
        };

        if (!string.IsNullOrWhiteSpace(request.Instructions))
        {
            payload["instructions"] = request.Instructions;
        }

        if (request.Temperature is double temperature)
        {
            payload["temperature"] = temperature;
        }
        if (request.TopP is { } topP) { payload["top_p"] = topP; }

        if (request.MaxOutputTokens is int maxOutputTokens)
        {
            payload["max_output_tokens"] = maxOutputTokens;
        }
        string? serviceTier = request.ServiceTier switch
        {
            LlmServiceTier.Economy => "flex",
            LlmServiceTier.Standard => "default",
            LlmServiceTier.Fast => "priority",
            _ => null
        };
        if (serviceTier is not null)
        {
            payload["service_tier"] = serviceTier;
        }

        LlmProviderCapabilities capabilities = GetCapabilities(connection, request.ModelId);
        if (SendsReasoning(capabilities))
        {
            if (request.ReasoningLevel is { } level)
            {
                payload["reasoning"] = new JsonObject { ["effort"] = LlmReasoningEffort.OpenAiWord(level) };
            }
            if ((capabilities.SupportsReasoningText != InferenceSupport.Unsupported)
                && request.ReasoningLevel != LlmReasoningLevel.None
                && (request.ReasoningLevel is not null || ReasonsByDefault(connection, request.ModelId)))
            {
                payload["reasoning"] ??= new JsonObject();
                payload["reasoning"]!["summary"] = "auto";
            }
        }

        // Stateless ordinary responses need their reasoning state just as tool responses do.
        // Primitive nodes avoid Add<T>'s dependency on default serializer metadata.
        payload["include"] = new JsonArray([(JsonNode?)"reasoning.encrypted_content",
            .. HostedIncludes(request.HostedTools).Select(entry => (JsonNode?)entry)]);
        if (request.Tools.Count > 0)
        {
            payload["tools"] = OpenAiResponsesTools.BuildTools(request.Tools);
        }

        if (request.ToolChoice is { } toolChoice)
        {
            payload["tool_choice"] = OpenAiResponsesTools.BuildToolChoice(toolChoice);
        }

        if (request.AllowParallelToolCalls is bool allowParallelToolCalls)
        {
            payload["parallel_tool_calls"] = allowParallelToolCalls;
        }

        if (request.StructuredOutput is { } structured
            && enforcement != LlmStructuredOutputEnforcement.LocalValidationOnly)
        {
            payload["text"] = BuildStructuredText(structured, enforcement!.Value);
        }

        if (request.ConversationKey is not null)
        {
            payload["prompt_cache_key"] = request.ConversationKey;
        }
        if (request.PromptCache is { } hint && capabilities.PromptCache == PromptCaching.OpenAi)
        {
            PromptCaching.RejectRawOption(connection, request, "prompt_cache_options");
            if (hint.Retention == LlmPromptCacheRetention.Extended)
                payload["prompt_cache_options"] = new JsonObject { ["ttl"] = "30m" };
        }
        LlmToolNames names = ToolNames(request);
        foreach (JsonObject tool in (payload["tools"] as JsonArray ?? []).OfType<JsonObject>()
            .Where(tool => tool["type"]?.GetValue<string>() == "function"))
        {
            tool["name"] = names.Native(tool["name"]!.GetValue<string>());
        }
        if (payload["tool_choice"] is JsonObject { } choice && choice["name"] is { } chosen)
        {
            choice["name"] = names.Native(chosen.GetValue<string>());
        }
        foreach (JsonObject call in ((JsonArray)payload["input"]!).OfType<JsonObject>()
            .Where(item => item["type"]?.GetValue<string>() == "function_call"))
        {
            call["name"] = names.Native(call["name"]!.GetValue<string>());
        }
        foreach (LlmHostedTool hosted in request.HostedTools)
        {
            if (payload["tools"] is not JsonArray tools) payload["tools"] = tools = [];
            tools.Add(WriteHostedTool(hosted));
        }
        return payload;
    }

    /// <summary>The wire entry of one hosted tool, in the OpenAI Responses shape. A provider overrides it for each
    /// tool whose wire differs. X search has no OpenAI shape; validation refuses it before the payload is built.</summary>
    protected virtual JsonObject WriteHostedTool(LlmHostedTool tool)
    {
        switch (tool)
        {
            case LlmImageGenerationTool image:
                var generation = new JsonObject { ["type"] = "image_generation" };
                if (image.Action != LlmImageGenerationAction.Auto)
                    generation["action"] = image.Action == LlmImageGenerationAction.Edit ? "edit" : "generate";
                return generation;
            case LlmWebSearchTool web:
                var search = new JsonObject { ["type"] = "web_search" };
                if (web.AllowedDomains is { Count: > 0 } domains)
                    search["filters"] = new JsonObject { ["allowed_domains"] = Strings(domains) };
                return search;
            case LlmCodeExecutionTool:
                return new JsonObject { ["type"] = "code_interpreter", ["container"] = new JsonObject { ["type"] = "auto" } };
            case LlmDocumentSearchTool document:
                var files = new JsonObject { ["type"] = "file_search", ["vector_store_ids"] = Strings(document.CollectionIds) };
                if (document.MaxResults is { } maximum) files["max_num_results"] = maximum;
                return files;
            case LlmRemoteMcpTool mcp:
                var remote = new JsonObject { ["type"] = "mcp", ["server_label"] = mcp.ServerLabel, ["server_url"] = mcp.ServerUrl };
                if (mcp.AllowedTools is { } allowed) remote["allowed_tools"] = Strings(allowed);
                if (mcp.Headers is { } headers)
                    remote["headers"] = new JsonObject(headers.Select(pair => KeyValuePair.Create<string, JsonNode?>(pair.Key, pair.Value)));
                remote["require_approval"] = "never";
                return remote;
            default:
                throw new NotSupportedException($"This route does not implement {HostedTools.Name(tool.Kind)}.");
        }
    }

    /// <summary>The include entries that return the hosted tools' sources, results and outputs: one for each of web
    /// search, document search and code execution present in <paramref name="tools"/>.</summary>
    protected virtual IReadOnlyList<string> HostedIncludes(IReadOnlyList<LlmHostedTool> tools)
    {
        var include = new List<string>();
        if (tools.OfType<LlmWebSearchTool>().Any()) include.Add("web_search_call.action.sources");
        if (tools.OfType<LlmDocumentSearchTool>().Any()) include.Add("file_search_call.results");
        if (tools.OfType<LlmCodeExecutionTool>().Any()) include.Add("code_interpreter_call.outputs");
        return include;
    }

    /// <summary>A JSON array of the strings, built from primitive nodes.</summary>
    protected static JsonArray Strings(IEnumerable<string> values) => new([.. values.Select(value => (JsonNode?)value)]);

    protected virtual LlmStructuredOutputEnforcement? ResolveStructuredOutputEnforcement(
        LlmConnection connection, LlmChatRequest request, LlmProviderCapabilities capabilities) =>
        request.StructuredOutput is { } output ? StructuredOutput.ResolveEnforcement(output, capabilities) : null;

    /// <summary>Whether the model reasons when the request names no level.</summary>
    protected abstract bool ReasonsByDefault(LlmConnection connection, string modelId);

    private static JsonElement CompleteOutput(JsonElement root, SortedDictionary<int, JsonElement> completedOutput,
        LlmTransport transport)
    {
        JsonElement response = root.TryGetProperty("response", out var nested) ? nested : root;
        if (completedOutput.Count == 0 || (response.TryGetProperty("output", out var output)
                && output.ValueKind == JsonValueKind.Array && output.GetArrayLength() > 0))
        {
            return root;
        }
        // Codex SSE may provide complete items only in output_item.done and an empty terminal
        // output array. Preserve those items in source order for tool completion and future replay.
        var node = JsonNode.Parse(root.GetRawText())!.AsObject();
        var target = node["response"] as JsonObject ?? node;
        target["output"] = new JsonArray([.. completedOutput.Values.Select(item => JsonNode.Parse(item.GetRawText()))]);
        return JsonElement.Parse(node.ToJsonString());
    }

    /// <summary>Transient adapter-owned authority redacted alongside ordinary credentials and request headers.</summary>
    protected virtual IEnumerable<string> AdditionalProtectedValues(LlmConnection connection) => [];

    protected virtual void ApplyRequestHeaders(
        HttpRequestMessage message, LlmConnection connection, LlmChatRequest request) =>
        ProviderHttp.ApplyHeaders(message, connection);

    private static JsonObject BuildStructuredText(
        LlmStructuredOutputRequest structured,
        LlmStructuredOutputEnforcement enforcement)
    {
        JsonObject format = enforcement switch
        {
            LlmStructuredOutputEnforcement.ProviderJsonSchema => new JsonObject
            {
                ["type"] = "json_schema",
                ["name"] = structured.Name,
                ["strict"] = false,
                ["schema"] = JsonNode.Parse(structured.Schema.GetRawText())
            },
            LlmStructuredOutputEnforcement.ProviderJsonObject => new JsonObject
            {
                ["type"] = "json_object"
            },
            LlmStructuredOutputEnforcement.LocalValidationOnly =>
                throw new ArgumentException("Local validation does not add a provider response format.", nameof(enforcement)),
            _ => throw new ArgumentOutOfRangeException(nameof(enforcement))
        };

        if (!string.IsNullOrWhiteSpace(structured.Description)
            && enforcement == LlmStructuredOutputEnforcement.ProviderJsonSchema)
        {
            format["description"] = structured.Description;
        }

        return new JsonObject { ["format"] = format };
    }

    private LlmChatResult BuildResult(
        JsonElement eventRoot,
        HttpResponseMessage response,
        string rawEvent,
        string streamedText,
        string streamedRefusal,
        LlmStructuredOutputRequest? structuredRequest,
        LlmStructuredOutputEnforcement? enforcement,
        LlmCredential? credential,
        LlmConnection connection,
        string modelId,
        string? observedModel = null,
        IEnumerable<string>? extraSecrets = null)
    {
        JsonElement terminal = LlmJson.GetObject(eventRoot, "response") ?? eventRoot;
        if (IsContextOverflow(terminal))
            throw StreamError(terminal, response, rawEvent, credential, extraSecrets);
        return BuildResultCore(eventRoot, response, rawEvent, streamedText, streamedRefusal,
            structuredRequest, enforcement, credential, connection, modelId, observedModel, extraSecrets);
    }

    private LlmChatResult BuildResultCore(
        JsonElement eventRoot,
        HttpResponseMessage response,
        string rawEvent,
        string streamedText,
        string streamedRefusal,
        LlmStructuredOutputRequest? structuredRequest,
        LlmStructuredOutputEnforcement? enforcement,
        LlmCredential? credential,
        LlmConnection connection,
        string modelId,
        string? observedModel,
        IEnumerable<string>? extraSecrets)
    {
        JsonElement responseRoot = eventRoot.TryGetProperty("response", out JsonElement nested)
            && nested.ValueKind == JsonValueKind.Object
                ? nested
                : eventRoot;

        (string finalText, string finalRefusal) = ReadOutput(responseRoot, connection.Transport);
        finalText = finalText.Length > 0 ? finalText : streamedText;
        finalRefusal = finalRefusal.Length > 0 ? finalRefusal : streamedRefusal;

        LlmClientToolCall[] toolCalls = OpenAiResponsesTools.ReadToolCalls(responseRoot, connection.Transport);

        string? providerStatus = LlmJson.GetString(responseRoot, "status");
        providerStatus ??= TerminalStatusFromEvent(eventRoot);
        string? incompleteReason = LlmJson.GetObject(responseRoot, "incomplete_details") is { } details
            ? LlmJson.GetString(details, "reason")
            : null;
        LlmCompletionStatus status = finalRefusal.Length > 0
            ? LlmCompletionStatus.Refused
            : providerStatus is not null && MapCompletionStatus(providerStatus, incompleteReason) is { } mapped
                ? mapped
                : providerStatus switch
                {
                    "incomplete" or "cancelled" => LlmCompletionStatus.Incomplete,
                    "failed" => LlmCompletionStatus.Failed,
                    "completed" => toolCalls.Length > 0 ? LlmCompletionStatus.RequiresAction : LlmCompletionStatus.Completed,
                    _ => LlmCompletionStatus.Unknown
                };

        LlmStructuredOutputValidation? validation = null;
        if (structuredRequest is not null
            && enforcement is not null
            && status != LlmCompletionStatus.RequiresAction)
        {
            validation = finalRefusal.Length > 0
                ? new LlmStructuredOutputValidation(
                    enforcement.Value,
                    false,
                    false,
                    ["Structured output was not evaluated because the provider refused the request."])
                : StructuredOutput.Validate(finalText, structuredRequest, enforcement.Value);
        }

        LlmUsage? usage = ReadUsage(responseRoot);
        JsonElement? failure = status == LlmCompletionStatus.Failed ? LlmJson.GetObject(responseRoot, "error") : null;
        return new LlmChatResult
        {
            ErrorCode = failure is { } coded ? LlmJson.GetString(coded, "code") : null,
            ErrorMessage = failure is { } failed && LlmJson.GetString(failed, "message") is { } failureMessage
                ? SecretRedactor.Sanitize(failureMessage, credential, extraSecrets ?? []) : null,
            Text = finalText,
            ModelId = ObservedModel.Read(responseRoot, "model", Transport, connection, credential,
                response.RequestMessage, observedModel, extraSecrets),
            Refusal = finalRefusal.Length == 0 ? null : finalRefusal,
            Status = status,
            FinishReason = status == LlmCompletionStatus.RequiresAction ? "tool_calls" : providerStatus,
            IncompleteReason = incompleteReason,
            Usage = usage,
            ProviderResponseId = LlmJson.GetString(responseRoot, "id"),
            ToolCalls = toolCalls,
            // The reported counts travel with the state, so later accounting can use them for this history.
            ContinuationState = status is LlmCompletionStatus.Failed or LlmCompletionStatus.Incomplete or LlmCompletionStatus.Unknown
                ? null
                : OpenAiResponsesTools.EncodeContinuationState(responseRoot, connection, modelId, ContinuationCodec) is { } state
                    ? state with { InputTokens = usage?.InputTokens, OutputTokens = usage?.OutputTokens }
                    : null,
            StructuredOutput = validation,
            Diagnostics = new LlmProviderDiagnostics(
                (int)response.StatusCode,
                ProviderHttp.ReadRequestId(response, credential, extraSecrets),
                SecretRedactor.Sanitize(rawEvent, credential, extraSecrets ?? []))
        };
    }

    private static (string Text, string Refusal) ReadOutput(JsonElement root, LlmTransport transport)
    {
        var text = new StringBuilder();
        var refusal = new StringBuilder();
        if (!root.TryGetProperty("output", out JsonElement output)
            || output.ValueKind != JsonValueKind.Array)
        {
            return (string.Empty, string.Empty);
        }

        foreach (JsonElement item in output.EnumerateArray())
        {
            if (!item.TryGetProperty("content", out JsonElement content)
                || content.ValueKind != JsonValueKind.Array)
            {
                continue;
            }

            foreach (JsonElement part in content.EnumerateArray())
            {
                switch (LlmJson.GetString(part, "type"))
                {
                    case "output_text":
                        text.Append(LlmJson.GetString(part, "text"));
                        break;
                    case "refusal":
                        refusal.Append(LlmJson.GetString(part, "refusal"));
                        break;
                }
            }
        }

        return (text.ToString(), refusal.ToString());
    }

    protected virtual LlmUsage? ReadUsage(JsonElement root)
    {
        if (LlmJson.GetObject(root, "usage") is not { } usage)
        {
            return null;
        }

        return new LlmUsage(
            LlmJson.GetInt(usage, "input_tokens"),
            LlmJson.GetInt(usage, "output_tokens"),
            LlmJson.GetInt(usage, "total_tokens"))
        {
            CachedInputTokens = LlmJson.GetObject(usage, "input_tokens_details") is { } inputDetails
                ? LlmJson.GetInt(inputDetails, "cached_tokens") : null,
            ReasoningOutputTokens = LlmJson.GetObject(usage, "output_tokens_details") is { } outputDetails
                ? LlmJson.GetInt(outputDetails, "reasoning_tokens") : null
        };
    }

    private LlmProviderException StreamError(
        JsonElement root,
        HttpResponseMessage response,
        string rawEvent,
        LlmCredential? credential, IEnumerable<string>? extraSecrets = null)
    {
        string safe = SecretRedactor.Sanitize(rawEvent, credential, extraSecrets);
        (string? code, string? message, _, _) = ProviderHttp.ReadProviderError(
            SecretRedactor.Sanitize(root.GetRawText(), credential, extraSecrets));
        return new LlmProviderException(
            message ?? "The provider returned a stream error.",
            Transport,
            response.StatusCode,
            code,
            ProviderHttp.ReadRequestId(response, credential, extraSecrets),
            sanitizedResponseBody: safe,
            isContextOverflow: IsContextOverflow(root),
            isResponseStreamInterrupted: !IsContextOverflow(root) && RetriesStreamError(root))
        {
            Usage = ReadUsage(root)
        };
    }

    /// <summary>
    /// A too-long refusal in an error object (every service the OpenAI API can point at, or Codex's code), or a response that
    /// ended incomplete with reason context_length_exceeded, as xAI reports it.
    /// </summary>
    private bool IsContextOverflow(JsonElement root)
    {
        if (LlmJson.GetObject(root, "incomplete_details") is { } incomplete
            && LlmJson.GetString(incomplete, "reason") == "context_length_exceeded")
            return true;
        JsonElement error = LlmJson.GetObject(root, "error") ?? root;
        return ErrorReading.IsContextOverflow(new(LlmJson.GetString(error, "code"), LlmJson.GetString(error, "type"),
            LlmJson.GetString(error, "message"), LlmJson.GetString(error, "param")));
    }
}
