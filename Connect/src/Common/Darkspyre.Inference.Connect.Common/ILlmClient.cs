using Darkspyre.Inference.Common.LLM;

namespace Darkspyre.Inference.Connect.LLM;

/// <summary>A storage-ignorant adapter for one provider wire protocol.</summary>
internal interface ILlmClient
{
    LlmTransport Transport { get; }

    /// <summary>Canonical provider name, defaults, and guided setup owned by this adapter.</summary>
    LlmProviderDefinition ProviderDefinition { get; }

    /// <summary>Canonical user-facing provider name.</summary>
    string DisplayName => ProviderDefinition.DisplayName;

    LlmProviderCapabilities GetCapabilities(LlmConnection connection, string? modelId = null);

    IAsyncEnumerable<LlmStreamEvent> StreamAsync(
        LlmConnection connection,
        LlmChatRequest request,
        CancellationToken cancellationToken = default);

    Task<LlmModelListing> ListModelsAsync(
        LlmConnection connection,
        CancellationToken cancellationToken = default);

    /// <summary>The request settings this client applies to <paramref name="modelId"/>'s agent turns on this connection
    /// when the turn sets no sampling or output cap: the seven required names first, then any other it sends.</summary>
    /// <gotcha>A description, not a capture: it reads only the connection and the client's own rules, and calls no
    /// provider.</gotcha>
    IReadOnlyList<LlmRequestSetting> DescribeRequestSettings(LlmConnection connection, string modelId);
}

/// <summary>The selected adapter's own-reservation release capability.</summary>
internal interface ILlmModelReservationClient
{
    /// <summary>Releases only the admitted caller's hold and reports the actual public model state.</summary>
    Task<LlmModelReleaseResult> ReleaseModelAsync(LlmConnection connection, string modelId,
        CancellationToken cancellationToken);
}
