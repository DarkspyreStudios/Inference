using System.Diagnostics;
using Darkspyre.Common.Telemetry;
using Darkspyre.Inference.Common.LLM;

namespace Darkspyre.Inference.Connect.LLM;

/// <summary>Allocates request correlation for one turn without carrying ownership.</summary>
internal sealed class TurnTelemetry(ITelemetryIngress? ingress, TelemetryCarrier turn)
{
    private int ordinal = -1;
    private RequestTelemetry? current;

    internal static TurnTelemetry? Create(LlmAgentCallerServices? services, LlmAgentTurnRequest request) =>
        request.TurnTelemetry ?? (request.Telemetry is { } carrier ? new(services?.Telemetry, carrier) : null);

    internal RequestTelemetry Begin()
    {
        TelemetryCarrier carrier = turn with { RequestId = Guid.NewGuid(), RequestOrdinal = Interlocked.Increment(ref this.ordinal) };
        RequestTelemetry request = new(ingress, carrier);
        Volatile.Write(ref this.current, request);
        return request;
    }

    internal TelemetryCarrier? Current => Volatile.Read(ref this.current)?.Carrier;
}

/// <summary>The immutable time at which a CLI output line was received.</summary>
internal sealed record RequestReceipt(TelemetryStamp Stamp);

/// <summary>Records one physical provider request and its first decoded generated content.</summary>
internal sealed class RequestTelemetry(ITelemetryIngress? ingress, TelemetryCarrier carrier)
{
    private readonly string span = ActivitySpanId.CreateRandom().ToHexString();
    private int content;
    private TelemetryStamp receipt;

    internal TelemetryCarrier Carrier { get; } = carrier;
    internal bool NeedsContent => ingress is not null && Volatile.Read(ref this.content) == 0;

    internal void Sent()
    {
        if (ingress is not null) this.Write(TurnTimingStage.InitialRequestSent, TelemetryOperation.ProviderRequest, TelemetryStamp.Capture());
    }

    internal RequestReceipt? CaptureLine() => this.NeedsContent ? new(TelemetryStamp.Capture()) : null;

    internal void ContentAt(RequestReceipt? line)
    {
        if (line is not null && this.NeedsContent) this.Content(line.Stamp);
    }

    internal LlmAgentEvent Generated(LlmAgentEvent item, RequestReceipt? line)
    {
        if (IsGenerated(item)) this.ContentAt(line);
        return this.AttachGenerated(item);
    }

    internal LlmAgentEvent AttachGenerated(LlmAgentEvent item) =>
        IsGenerated(item) ? item with { Telemetry = this.Carrier } : item;

    private static bool IsGenerated(LlmAgentEvent item) =>
        item is LlmAgentTextDeltaEvent { Delta.Length: > 0 }
            or LlmAgentReasoningDeltaEvent { Delta.Length: > 0 }
            or LlmAgentToolEvent or LlmAgentHostedToolCallStartedEvent
            or LlmAgentMessageCompletedEvent { Text.Length: > 0 }
            or LlmAgentStructuredOutputSnapshotEvent;

    internal void CaptureReceipt()
    {
        if (this.NeedsContent) this.receipt = TelemetryStamp.Capture();
    }

    internal void ContentAtReceipt()
    {
        if (this.NeedsContent) this.Content(this.receipt);
    }

    internal void ObserveAtReceipt(LlmStreamEvent item)
    {
        if (this.NeedsContent) this.Observe(item, this.receipt);
    }

    internal void ObserveNow(LlmStreamEvent item)
    {
        if (this.NeedsContent) this.Observe(item, TelemetryStamp.Capture());
    }

    internal void Observe(LlmStreamEvent item, TelemetryStamp stamp)
    {
        if (item is LlmTextDeltaEvent { Delta.Length: > 0 } or LlmReasoningDeltaEvent { Delta.Length: > 0 }
            or LlmToolCallStartedEvent or LlmToolCallArgumentsDeltaEvent { Delta.Length: > 0 } or LlmToolCallCompletedEvent
            or LlmHostedToolCallStartedEvent or LlmShellCallEvent or LlmStructuredOutputSnapshotEvent
            or LlmCompletionEvent { Result.Text.Length: > 0 } or LlmCompletionEvent { Result.ToolCalls.Count: > 0 })
            this.Content(stamp);
    }

    internal void Content(TelemetryStamp stamp)
    {
        if (Interlocked.Exchange(ref this.content, 1) == 0) this.Write(TurnTimingStage.FirstProviderContent, TelemetryOperation.ProviderContent, stamp);
    }

    private void Write(TurnTimingStage stage, TelemetryOperation operation, TelemetryStamp stamp)
    {
        if (ingress is null) return;
        TelemetryContext context = new(Guid.Empty, null, null, null, null, this.Carrier.RequestId, this.Carrier.RequestOrdinal,
            this.Carrier.TraceId, this.span, this.Carrier.ParentSpanId, this.Carrier.ScopeId);
        _ = ingress.TryWrite(new(context, TelemetryComponent.Inference, operation, TelemetryCode.Started, stamp, TimingStage: stage));
    }
}
