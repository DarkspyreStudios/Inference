using Darkspyre.Inference.Common.LLM;

namespace Darkspyre.Inference.Connect.LLM.Internal;

/// <summary>Private model-list version evidence consumed by the Connect facade.</summary>
internal sealed record ModelListVersionObservedEvent(string Version) : LlmStreamEvent;
