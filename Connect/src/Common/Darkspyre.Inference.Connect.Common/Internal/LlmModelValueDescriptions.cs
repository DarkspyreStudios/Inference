using System.Globalization;
using Darkspyre.Inference.Common.LLM;

namespace Darkspyre.Inference.Connect.LLM.Internal;

/// <summary>
/// Describes one of a model's six kept request values (temperature, top-p, top-k, the two penalties and maximum output
/// tokens) by running it through the normalization every request takes, at each reasoning level a request can reach.
/// </summary>
internal static class LlmModelValueDescriptions
{
    /// <summary>
    /// The setting as the model's kept value makes it, or null when the model keeps no such value or no reachable request
    /// carries it, so the description the client already has stands. Model means every reachable request carries the
    /// value; VariesWithRequest means only requests at some reasoning levels do, and its note names those levels.
    /// </summary>
    /// <param name="connection">The connection that holds the model's overrides.</param>
    /// <param name="modelId">The model.</param>
    /// <param name="name">One of the six <see cref="LlmRequestSettingNames"/> the kept values map to.</param>
    /// <param name="capabilities">The model's capabilities on this connection.</param>
    /// <param name="carried">Decides, for a request that still holds the value after normalization, whether the client's
    /// payload carries it: true to carry it, false when the client refuses or drops it, null when that request cannot be
    /// made at all and says nothing. Omitted, every request that holds the value carries it.</param>
    internal static LlmRequestSetting? Describe(LlmConnection connection, string modelId, string name,
        LlmProviderCapabilities capabilities, Func<LlmChatRequest, bool?>? carried = null)
    {
        if (!connection.ModelCapabilityOverrides.TryGetValue(modelId, out LlmCapabilityOverrides? kept)) return null;
        (double? value, Func<LlmChatRequest, LlmChatRequest> set, Func<LlmChatRequest, bool> holds) = Select(kept, name);
        if (value is not { } known) return null;

        var sentLevels = new HashSet<LlmReasoningLevel?>();
        bool dropped = false;
        LlmReasoningLevel?[] levels = [null, .. Enum.GetValues<LlmReasoningLevel>().Select(level => (LlmReasoningLevel?)level)];
        foreach (LlmReasoningLevel? level in levels)
        {
            LlmChatRequest normalized = LlmRequestNormalizer.Normalize(
                connection, set(new LlmChatRequest { ModelId = modelId, ReasoningLevel = level }), capabilities);
            bool? sent = holds(normalized) ? carried is null ? true : carried(normalized) : false;
            if (sent is true) sentLevels.Add(normalized.ReasoningLevel);
            else if (sent is false) dropped = true;
        }

        if (sentLevels.Count == 0) return null;
        string text = known.ToString(CultureInfo.InvariantCulture);
        return !dropped
            ? new(name, text, LlmRequestSettingSource.Model)
            : new(name, text, LlmRequestSettingSource.VariesWithRequest,
                "sent only at reasoning level " + string.Join(", ", sentLevels.Select(
                    level => level is { } named ? named.ToString().ToLowerInvariant() : "unset")));
    }

    /// <summary>The kept value of <paramref name="name"/>, a function that puts it on a request and one that tells
    /// whether a request holds it.</summary>
    private static (double? Value, Func<LlmChatRequest, LlmChatRequest> Set, Func<LlmChatRequest, bool> Holds) Select(
        LlmCapabilityOverrides kept, string name) => name switch
    {
        LlmRequestSettingNames.Temperature => (kept.Temperature, r => r with { Temperature = kept.Temperature }, r => r.Temperature is not null),
        LlmRequestSettingNames.TopP => (kept.TopP, r => r with { TopP = kept.TopP }, r => r.TopP is not null),
        LlmRequestSettingNames.TopK => (kept.TopK, r => r with { TopK = kept.TopK }, r => r.TopK is not null),
        LlmRequestSettingNames.PresencePenalty => (kept.PresencePenalty, r => r with { PresencePenalty = kept.PresencePenalty }, r => r.PresencePenalty is not null),
        LlmRequestSettingNames.FrequencyPenalty => (kept.FrequencyPenalty, r => r with { FrequencyPenalty = kept.FrequencyPenalty }, r => r.FrequencyPenalty is not null),
        LlmRequestSettingNames.MaxOutputTokens => (kept.MaxOutputTokens, r => r with { MaxOutputTokens = kept.MaxOutputTokens }, r => r.MaxOutputTokens is not null),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Not a kept request value.")
    };
}
