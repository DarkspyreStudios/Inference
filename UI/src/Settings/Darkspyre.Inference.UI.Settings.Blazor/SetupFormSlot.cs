using Microsoft.AspNetCore.Components;

namespace Darkspyre.Inference.UI.Settings.Blazor;

/// <summary>Host content placed in a form group: at its start, or at its end.</summary>
/// <param name="GroupId">The identifier of the group that holds the slot.</param>
/// <param name="AtStart">True places the content before the group's fields, false after them.</param>
/// <param name="Content">The host's content.</param>
public sealed record SetupFormSlot(string GroupId, bool AtStart, RenderFragment Content);
