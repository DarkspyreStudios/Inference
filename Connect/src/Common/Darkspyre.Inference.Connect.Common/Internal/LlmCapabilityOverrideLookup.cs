using Darkspyre.Inference.Common;
namespace Darkspyre.Inference.Connect.LLM.Internal;

/// <summary>Resolves explicit overrides and identifies values supplied by the host.</summary>
internal static class LlmCapabilityOverrideLookup
{
    public static LlmProviderCapabilities Apply(LlmProviderCapabilities defaults, LlmConnection connection,
        string? modelId, bool usageDeltasImplemented = false)
    {
        LlmProviderCapabilities capabilities = defaults.Apply(connection.CapabilityOverrides);
        if (modelId is not null && connection.ModelCapabilityOverrides.TryGetValue(modelId, out var modelOverrides))
        {
            capabilities = capabilities.Apply(modelOverrides);
        }
        if ((capabilities.SupportsUsageDeltas != InferenceSupport.Unsupported) && (defaults.SupportsUsageDeltas == InferenceSupport.Unsupported) && !usageDeltasImplemented)
        {
            throw new NotSupportedException("This adapter does not implement running usage observations.");
        }
        if ((capabilities.SupportsReasoningText != InferenceSupport.Unsupported) && (defaults.SupportsReasoningText == InferenceSupport.Unsupported))
        {
            throw new NotSupportedException("This adapter does not implement public reasoning text.");
        }
        return capabilities;
    }

    /// <summary>Fills only unset request values from the model's kept values on this connection.</summary>
    internal static LlmChatRequest WithModelDefaults(LlmChatRequest request, LlmConnection connection)
    {
        if (!connection.ModelCapabilityOverrides.TryGetValue(request.ModelId, out LlmCapabilityOverrides? values))
            return request;
        return request with
        {
            Temperature = request.Temperature ?? values.Temperature,
            TopP = request.TopP ?? values.TopP,
            TopK = request.TopK ?? values.TopK,
            PresencePenalty = request.PresencePenalty ?? values.PresencePenalty,
            FrequencyPenalty = request.FrequencyPenalty ?? values.FrequencyPenalty,
            MaxOutputTokens = request.MaxOutputTokens ?? values.MaxOutputTokens,
        };
    }

    /// <summary>The context length set for the model on this connection, or null.</summary>
    internal static long? ContextLength(LlmConnection connection, string modelId) =>
        connection.ModelCapabilityOverrides.TryGetValue(modelId, out LlmCapabilityOverrides? overrides)
            ? overrides.MaxContextTokens : null;

    /// <summary>The thinking cap set for the model on this connection, or null.</summary>
    internal static int? ThinkingTokenBudget(LlmConnection connection, string modelId) =>
        connection.ModelCapabilityOverrides.TryGetValue(modelId, out LlmCapabilityOverrides? overrides)
            ? overrides.ThinkingTokenBudget : null;

    /// <summary>True when the connection override or the model's override sets the selected value.</summary>
    public static bool Overrides(LlmConnection connection, string? modelId, Func<LlmCapabilityOverrides, object?> selector) =>
        (connection.CapabilityOverrides is { } overrides && selector(overrides) is not null)
        || (modelId is not null
            && connection.ModelCapabilityOverrides.TryGetValue(modelId, out LlmCapabilityOverrides? modelOverrides)
            && selector(modelOverrides) is not null);
}
