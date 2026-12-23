namespace Darkspyre.Inference.Connect.LLM.Internal;

/// <summary>Builds the provider-neutral identifying facts of one managed failure.</summary>
internal static class ManagedFailure
{
    /// <summary>The diagnostic for the chosen kind, including any provider facts the error carries.</summary>
    internal static LlmAgentFailureDiagnostic Of(LlmAgentFailureKind kind, Exception? error)
    {
        Exception? observed = error is null ? null : ManagedAgentSession.Unwrapped(error);
        if (observed is CompactionFailedException { InnerException: { } inner })
            observed = ManagedAgentSession.Unwrapped(inner);
        return observed is LlmProviderException provider
            ? new(kind, (int?)provider.StatusCode, Label(provider.ProviderCode), Label(provider.RequestId)) { Limit = provider.Limit }
            : new(kind, null, null, null);
    }

    /// <summary>The diagnostic for a thrown error, looking through an inference wrapper for its provider fact and code.</summary>
    internal static LlmAgentFailureDiagnostic FromException(Exception error)
    {
        Exception observed = ManagedAgentSession.Unwrapped(error);
        Darkspyre.Inference.Common.InferenceFailureCode? code = observed is Darkspyre.Inference.Common.InferenceException inference
            ? inference.Code : null;
        Exception? inner = observed switch
        {
            Darkspyre.Inference.Common.InferenceException { InnerException: { } wrapped } => ManagedAgentSession.Unwrapped(wrapped),
            CompactionFailedException { InnerException: { } wrapped } => ManagedAgentSession.Unwrapped(wrapped),
            _ => null,
        };
        LlmAgentFailureDiagnostic diagnostic = inner is LlmProviderException provider
            ? Of(provider.IsResponseStreamInterrupted ? LlmAgentFailureKind.StreamInterrupted : LlmAgentFailureKind.ProviderError, provider)
            : observed is LlmProviderException direct
                ? Of(direct.IsResponseStreamInterrupted ? LlmAgentFailureKind.StreamInterrupted : LlmAgentFailureKind.ProviderError, direct)
                : new(LlmAgentFailureKind.Other, null, null, null);
        return code is { } value ? diagnostic with { InferenceCode = value } : diagnostic;
    }

    /// <summary>The diagnostic for a catch-all failure, using the run's fixed local kind when it has one.</summary>
    internal static LlmAgentFailureDiagnostic OfUnclassified(Exception error, LlmAgentFailureKind? local)
    {
        Darkspyre.Inference.Common.InferenceFailureCode? code = null;
        Exception observed = ManagedAgentSession.Unwrapped(error);
        if (observed is Darkspyre.Inference.Common.InferenceException inference)
        {
            code = inference.Code;
            if (inference.InnerException is { } wrapped) observed = ManagedAgentSession.Unwrapped(wrapped);
        }
        if (observed is CompactionFailedException { InnerException: { } inner })
            observed = ManagedAgentSession.Unwrapped(inner);
        LlmAgentFailureDiagnostic diagnostic = observed is LlmProviderException provider
            ? Of(provider.IsResponseStreamInterrupted ? LlmAgentFailureKind.StreamInterrupted : LlmAgentFailureKind.ProviderError, provider)
            : new(local ?? LlmAgentFailureKind.Other, null, null, null);
        return code is { } value ? diagnostic with { InferenceCode = value } : diagnostic;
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
