using System.Net;
using System.Text.Json;
using System.Text.RegularExpressions;
using Darkspyre.Inference.Common;
using Darkspyre.Inference.Connect.LLM.Internal;

namespace Darkspyre.Inference.Connect.LLM.Providers;

/// <summary>The xAI HTTP failure policy of the Grok client, authenticator, catalog and embeddings.</summary>
internal static class XaiErrorClassifier
{
    private const string InvalidTokenMessage = "The OAuth2 access token could not be validated";

    internal static Task ThrowIfUnsuccessfulAsync(
        HttpResponseMessage response,
        LlmCredential? credential,
        IEnumerable<string> additionalSecrets,
        CancellationToken cancellationToken,
        bool diagnosticBody = true) =>
        ThrowIfUnsuccessfulCoreAsync(response, credential, additionalSecrets,
            diagnosticBody, "Provider rejected the request.", cancellationToken);

    private static async Task ThrowIfUnsuccessfulCoreAsync(HttpResponseMessage response, LlmCredential? credential,
        IEnumerable<string> additionalSecrets, bool diagnosticBody, string diagnosticMessage,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(response);
        cancellationToken.ThrowIfCancellationRequested();
        if (response.IsSuccessStatusCode) return;

        string body = await SdkHttpConsumption.ReadAsStringAsync(response.Content, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        string sanitizedBody = SecretRedactor.Sanitize(body, credential, additionalSecrets);
        string? requestId = ProviderHttp.ReadRequestId(response, credential, additionalSecrets);
        TimeSpan? retryAfter = response.Headers.RetryAfter?.Delta;
        (string? code, string? message, _) = ReadError(body);
        (string? safeCode, string? safeMessage, bool fromJson) = ReadError(sanitizedBody);
        string safe = diagnosticBody ? sanitizedBody
            : fromJson && !string.IsNullOrWhiteSpace(safeMessage) ? safeMessage : diagnosticMessage;
        bool? shouldRetry = response.Headers.TryGetValues("x-should-retry", out IEnumerable<string>? values)
            && bool.TryParse(values.FirstOrDefault(), out bool retry) ? retry : null;
        bool outOfCredits = response.StatusCode == HttpStatusCode.PaymentRequired
            || response.StatusCode == HttpStatusCode.TooManyRequests
                && (body.Contains("subscription:free-usage-exhausted", StringComparison.Ordinal) || body.Contains("spending-limit", StringComparison.Ordinal))
            || response.StatusCode == HttpStatusCode.Forbidden && body.Contains("run out of credits", StringComparison.OrdinalIgnoreCase);
        LlmLimitFact? limit = Limit(response.StatusCode, body, retryAfter, response.Headers.Date ?? DateTimeOffset.UtcNow);
        string entitlementMessage = Regex.Replace(safeMessage ?? sanitizedBody, @"\[WKE=[^\]]*\]", string.Empty,
            RegexOptions.CultureInvariant, TimeSpan.FromSeconds(1)).Trim().TrimEnd('.').TrimEnd();
        throw Classify(response.StatusCode, code, message, safe, requestId: requestId, retryAfter: retryAfter,
            diagnosticCode: safeCode, shouldRetry: shouldRetry, outOfCredits: outOfCredits, entitlementMessage: entitlementMessage,
            limit: limit);
    }

    internal static Exception HttpSendFailure(Exception original, LlmCredential? credential, string[] secrets)
    {
        string Safe(string value) => SecretRedactor.Sanitize(value, credential, secrets);
        var evidence = new SendEvidence(original);
        return original switch
        {
            AggregateException aggregate => new AggregateException("Grok HTTP request failed.",
                aggregate.InnerExceptions.Select(error => HttpSendFailure(error, credential, secrets))),
            OperationCanceledException canceled => new OperationCanceledException("Grok HTTP request was interrupted.", evidence, canceled.CancellationToken),
            InferenceException inference => new InferenceException(inference.Code, Safe(inference.Message),
                inference.InnerException is { } cause ? HttpSendFailure(cause, credential, secrets) : evidence),
            LlmProviderException provider => new LlmProviderException(Safe(provider.Message), LlmTransport.XaiResponses,
                provider.StatusCode, provider.ProviderCode is { } code ? Safe(code) : null,
                provider.RequestId is { } id ? Safe(id) : null, provider.RetryAfter,
                provider.SanitizedResponseBody is { } body ? Safe(body) : null, evidence, provider.IsContextOverflow)
                { Limit = provider.Limit },
            _ => new LlmProviderException(Safe(original.Message), LlmTransport.XaiResponses,
                (original as HttpRequestException)?.StatusCode, innerException: evidence)
        };
    }

    private sealed class SendEvidence(Exception original) : Exception("Grok HTTP send failed.")
    {
        internal Exception Original { get; } = original;
    }

    /// <summary>Classifies a limit refusal from the provider's explicit wording; a bare 429 is rate throttling.</summary>
    private static LlmLimitFact? Limit(HttpStatusCode status, string body, TimeSpan? retryAfter, DateTimeOffset observedAt)
    {
        bool Contains(string marker) => body.Contains(marker, StringComparison.OrdinalIgnoreCase);
        LlmLimitKind? kind = status switch
        {
            HttpStatusCode.TooManyRequests => Contains("daily") ? LlmLimitKind.DailyUsage
                : Contains("weekly") ? LlmLimitKind.WeeklyUsage
                : Contains("spending-limit") || Contains("spending") ? LlmLimitKind.Spending
                : Contains("run out of credits") ? LlmLimitKind.Credits
                : Contains("subscription:free-usage-exhausted") ? LlmLimitKind.Usage
                : LlmLimitKind.Rate,
            HttpStatusCode.PaymentRequired => Contains("spending") ? LlmLimitKind.Spending : LlmLimitKind.Credits,
            HttpStatusCode.Forbidden when Contains("run out of credits") => LlmLimitKind.Credits,
            _ => null,
        };
        // A retry delay is a quota reset only for a period quota, never for rate throttling.
        return kind is { } value and not LlmLimitKind.Rate
            ? new(value, retryAfter is { } delay ? observedAt + delay : null) : kind is LlmLimitKind.Rate ? new(LlmLimitKind.Rate, null) : null;
    }

    private static Exception Classify(HttpStatusCode status, string? code, string? message, string safe,
        Exception? evidence = null, string? requestId = null, TimeSpan? retryAfter = null, string? diagnosticCode = null,
        bool? shouldRetry = null, bool outOfCredits = false, string? entitlementMessage = null, LlmLimitFact? limit = null)
    {
        bool requiresSignIn = status == HttpStatusCode.Unauthorized
            || (status == HttpStatusCode.Forbidden
                && string.Equals(message?.Trim(), InvalidTokenMessage, StringComparison.Ordinal))
            || (status == HttpStatusCode.BadRequest && (code is "invalid_grant" or "invalid_token"
                || code is null && message is "invalid_grant" or "invalid_token"));
        if (requiresSignIn)
        {
            return new InferenceException(InferenceFailureCode.AuthenticationRequired,
                "Grok authorization is no longer valid; sign in again.",
                Failure(status, "xai_authentication_required", safe, evidence, requestId, retryAfter, shouldRetry: shouldRetry));
        }

        if (outOfCredits)
        {
            return EntitlementFailure(status, entitlementMessage!, evidence, requestId, retryAfter, shouldRetry, limit);
        }

        return Failure(status, diagnosticCode, safe, evidence, requestId, retryAfter, LlmContextOverflow.Responses(code), shouldRetry, limit);
    }

    private static InferenceException EntitlementFailure(HttpStatusCode status, string safe, Exception? evidence = null,
        string? requestId = null, TimeSpan? retryAfter = null, bool? shouldRetry = null, LlmLimitFact? limit = null) =>
        new(InferenceFailureCode.AccessDenied,
            $"Grok requires an eligible subscription or available credits: {safe}",
            Failure(status, "xai_entitlement_required", safe, evidence, requestId, retryAfter, shouldRetry: shouldRetry, limit: limit));

    private static LlmProviderException Failure(HttpStatusCode status, string? code, string safe, Exception? evidence = null,
        string? requestId = null, TimeSpan? retryAfter = null, bool isContextOverflow = false, bool? shouldRetry = null,
        LlmLimitFact? limit = null) =>
        new($"Grok request failed ({(int)status}): {safe}", LlmTransport.XaiResponses,
            status, code, requestId, retryAfter, sanitizedResponseBody: safe, innerException: evidence,
            isContextOverflow: isContextOverflow)
        { ShouldRetry = shouldRetry, Limit = limit };

    private static (string? Code, string? Message, bool FromJson) ReadError(string body)
    {
        try
        {
            using JsonDocument document = JsonDocument.Parse(body);
            JsonElement root = document.RootElement;
            JsonElement error = LlmJson.GetObject(root, "error") ?? root;
            return (LlmJson.GetString(error, "code"),
                LlmJson.GetString(error, "message") ?? LlmJson.GetString(root, "error_description")
                ?? LlmJson.GetString(root, "error"), true);
        }
        catch (JsonException)
        {
            return (null, body, false);
        }
    }
}
