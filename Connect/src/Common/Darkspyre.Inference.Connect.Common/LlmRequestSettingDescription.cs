using Darkspyre.Inference.Common;

namespace Darkspyre.Inference.Connect.LLM;

/// <summary>Where a request setting an agent client applies to a model's turns comes from.</summary>
public enum LlmRequestSettingSource
{
    /// <summary>The client sends nothing for it, so the provider's own default applies.</summary>
    NotSent,

    /// <summary>Set on the connection for this model.</summary>
    Model,

    /// <summary>Saved explicitly on the connection for all its models.</summary>
    Connection,

    /// <summary>The client's own default when nothing is saved, including a default it derives from the endpoint.</summary>
    ClientDefault,

    /// <summary>The client sends a value that follows the session's per-turn choice, such as its reasoning level.</summary>
    VariesWithRequest,
}

/// <summary>One request setting an agent client applies to a model's turns. Never a secret.</summary>
/// <param name="Name">The setting's semantic name, one of <see cref="LlmRequestSettingNames"/>; wire names stay in the
/// client.</param>
/// <param name="Value">The value applied, in invariant culture; null for NotSent and VariesWithRequest.</param>
/// <param name="Source">Where the value comes from.</param>
/// <param name="Note">What the value follows when <paramref name="Source"/> is VariesWithRequest, such as
/// "reasoning level"; otherwise null.</param>
public sealed record LlmRequestSetting(string Name, string? Value, LlmRequestSettingSource Source, string? Note = null);

/// <summary>The semantic names of request settings.</summary>
public static class LlmRequestSettingNames
{
    /// <summary>Reasoning thinking token budget.</summary>
    public const string ThinkingBudget = "thinking-budget";

    /// <summary>Temperature.</summary>
    public const string Temperature = "temperature";

    /// <summary>Nucleus sampling top-p.</summary>
    public const string TopP = "top-p";

    /// <summary>Top-k sampling.</summary>
    public const string TopK = "top-k";

    /// <summary>Presence penalty.</summary>
    public const string PresencePenalty = "presence-penalty";

    /// <summary>Frequency penalty.</summary>
    public const string FrequencyPenalty = "frequency-penalty";

    /// <summary>Maximum output tokens.</summary>
    public const string MaxOutputTokens = "max-output-tokens";

    /// <summary>Reasoning effort level.</summary>
    public const string ReasoningEffort = "reasoning-effort";

    /// <summary>Service tier.</summary>
    public const string ServiceTier = "service-tier";

    /// <summary>Prompt cache key.</summary>
    public const string PromptCacheKey = "prompt-cache-key";

    /// <summary>Output limit field name.</summary>
    public const string OutputLimitField = "output-limit-field";

    /// <summary>Whether the client sends reasoning summaries.</summary>
    public const string ReasoningSummaries = "reasoning-summaries";

    /// <summary>The seven settings every description lists, in this order (DSA-1467 comment 20747).</summary>
    public static readonly IReadOnlyList<string> Required =
        [ThinkingBudget, Temperature, TopP, TopK, PresencePenalty, FrequencyPenalty, MaxOutputTokens];
}