using Avalonia;
using Avalonia.Controls;

namespace Darkspyre.Inference.UI.Settings.Avalonia;

/// <summary>The interaction host of the Avalonia setup editor: the shared host contract, the window's clipboard and its layered editing surface.</summary>
public interface IAvaloniaSettingsInteractionHost : IInferenceSettingsInteractionHost
{
    /// <summary>Writes <paramref name="text"/> to the clipboard of the window that shows <paramref name="source"/> and
    /// tells the person the result with the host's transient notice. A clipboard failure is reported to the person, not thrown.</summary>
    Task CopyToClipboardAsync(Visual source, string text);

    /// <summary>Shows <paramref name="content"/> in the host's layered editing surface, titled <paramref name="title"/>,
    /// and completes when the person closes it. <paramref name="source"/> is the control the person pressed, which places the surface in its window.
    /// The content applies its edits as they are made, so the surface returns no result. Cancelling <paramref name="cancellationToken"/> closes it.</summary>
    Task ShowSheetAsync(Visual source, string title, Control content, CancellationToken cancellationToken);
}
