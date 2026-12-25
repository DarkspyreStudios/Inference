namespace Darkspyre.Inference.UI.Settings;

/// <summary>The host's switches for the models table's On column: read for named models, set for the rows a change names.</summary>
/// <param name="Read">Reads the switches of the named models; null when none is known.</param>
/// <param name="Set">Turns the named models on or off; returns what the person is told when the change was not written, or null.</param>
public sealed record ModelSwitches(
    Func<IReadOnlyList<string>, CancellationToken, Task<ModelSwitchReading?>> Read,
    Func<IReadOnlyList<string>, bool, CancellationToken, Task<string?>> Set);

/// <summary>A connection's state and the named model switches.</summary>
/// <param name="ConnectionOn">True when the connection is on.</param>
/// <param name="Models">The named models and their switch states.</param>
public sealed record ModelSwitchReading(bool ConnectionOn, IReadOnlyDictionary<string, ModelSwitchState> Models);

/// <summary>One model's switch state.</summary>
/// <param name="On">True when the model's switch is on.</param>
/// <param name="Effective">False when the model or its connection is off, so its On shows faded.</param>
public sealed record ModelSwitchState(bool On, bool Effective);

/// <summary>How a setup notice reads.</summary>
public enum SetupNoticeLevel
{
    /// <summary>The action passed.</summary>
    Success,
    /// <summary>The change was not made, or needs the person's attention.</summary>
    Warning,
}

/// <summary>A passing action result or a switch message for the host to show as a toast.</summary>
/// <param name="Title">The notice's title, such as the action's display name.</param>
/// <param name="Message">The notice's text.</param>
/// <param name="Level">How the notice reads.</param>
public sealed record SetupNotice(string Title, string Message, SetupNoticeLevel Level);
