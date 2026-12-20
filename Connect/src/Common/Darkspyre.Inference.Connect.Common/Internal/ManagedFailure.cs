using Darkspyre.Inference.Common;
using Darkspyre.Inference.Common.Resources;

namespace Darkspyre.Inference.Connect.LLM.Internal;

/// <summary>Builds the provider-neutral identifying facts of one managed failure.</summary>
internal static class ManagedFailure
{
    /// <summary>The diagnostic for the chosen kind, including any provider facts the error carries.</summary>
    internal static LlmAgentFailureDiagnostic Of(LlmAgentFailureKind kind, Exception? error)
    {
        LlmProviderException? provider = null;
        InferenceFailureCode? code = null;
        for (Exception? current = error; current is not null; current = current.InnerException)
        {
            if (current is InferenceException inference) code = inference.Code;
            else if (current is InferenceResourceOperationException resource && code is null) code = resource.Code;
            if (current is LlmProviderException fact) provider ??= fact;
        }
        return new(kind, (int?)provider?.StatusCode, Label(provider?.ProviderCode), Label(provider?.RequestId))
        {
            Limit = provider?.Limit,
            InferenceCode = code
        };
    }

    /// <summary>The diagnostic for a catch-all failure, using the run's fixed local kind when it has one.</summary>
    internal static LlmAgentFailureDiagnostic OfUnclassified(Exception error, LlmAgentFailureKind? local)
    {
        ArgumentNullException.ThrowIfNull(error);
        LlmAgentFailureKind kind = local ?? LlmAgentFailureKind.Other;
        for (Exception? current = error; current is not null; current = current.InnerException)
        {
            if (current is CompactionFailedException) kind = LlmAgentFailureKind.CompactionFailed;
            if (current is LlmProviderException provider && kind == LlmAgentFailureKind.Other)
                kind = provider.IsResponseStreamInterrupted ? LlmAgentFailureKind.StreamInterrupted : LlmAgentFailureKind.ProviderError;
        }
        return Of(kind, error);
    }

    /// <summary>The unchanged value when it is a short identifier, otherwise null.</summary>
    internal static string? Label(string? value)
    {
        // L14: provider codes and request ids cross this one identifier boundary. Keep at most 128 ASCII identifier
        // characters unchanged; drop anything else so provider prose, bodies and headers cannot enter the diagnostic.
        if (value is not { Length: > 0 and <= 128 }) return null;
        foreach (char character in value)
            if (character is not (>= 'a' and <= 'z' or >= 'A' and <= 'Z' or >= '0' and <= '9' or '_' or '-' or '.' or ':'))
                return null;
        return value;
    }
}
