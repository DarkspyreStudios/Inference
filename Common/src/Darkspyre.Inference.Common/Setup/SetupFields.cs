using Darkspyre.Inference.Common;
namespace Darkspyre.Inference.Common.Setup;

/// <summary>The kind of path picker a text field offers.</summary>
public enum SetupPathSelectionKind { /** <summary>Picks a file.</summary> */ File, /** <summary>Picks a folder.</summary> */ Folder }

/// <summary>Identity and presentation state shared by every setup field.</summary>
/// <param name="Id">Identifier of the field within its settings object.</param>
/// <param name="DisplayName">Label shown to the user.</param>
public sealed record SetupFieldDescription(string Id, string DisplayName)
{
    /// <summary>Explanatory text shown with the field, or empty when there is none.</summary>
    public string HelpText { get; init; } = string.Empty;
    /// <summary>True when the field must have a value.</summary>
    public bool IsRequired { get; init; }
    /// <summary>True when the field shows its value but rejects edits.</summary>
    public bool IsReadOnly { get; init; }
    /// <summary>False hides the field and makes it reject edits.</summary>
    public bool IsVisible { get; init; } = true;
    /// <summary>False disables the field and makes it reject edits.</summary>
    public bool IsEnabled { get; init; } = true;
}

/// <summary>One typed field of a settings object. Its edit changes only that object; never a configuration bag.</summary>
public abstract class SetupField(SetupFieldDescription description)
{
    /// <summary>Identity and presentation state of this field.</summary>
    public SetupFieldDescription Description { get; } = description;
}

/// <summary>A setup field that holds one value of type <typeparamref name="T"/>.</summary>
/// <typeparam name="T">The value type.</typeparam>
/// <param name="description">Identity and presentation state of the field.</param>
/// <param name="value">The current value.</param>
/// <param name="defaultValue">The value the field has when the user sets none.</param>
/// <param name="edit">Applies a new value and returns the edit result.</param>
public abstract class SetupValueField<T>(
    SetupFieldDescription description, T value, T defaultValue, Func<T, SetupEditResult> edit)
    : SetupField(description)
{
    /// <summary>The current value.</summary>
    public T Value { get; } = value;
    /// <summary>The value the field has when the user sets none.</summary>
    public T DefaultValue { get; } = defaultValue;
    /// <summary>Applies <paramref name="value"/> through the edit callback, or returns an invalid result when the field is read-only, disabled or hidden.</summary>
    public SetupEditResult SetValue(T value) => Description.IsReadOnly || !Description.IsEnabled || !Description.IsVisible
        ? new(SetupEditState.Invalid, [new("field-unavailable", "This field cannot be edited.", Description.Id)])
        : edit(value);
}

/// <summary>A text field, optionally length-limited or backed by a path picker.</summary>
/// <param name="description">Identity and presentation state of the field.</param>
/// <param name="value">The current text.</param>
/// <param name="defaultValue">The text the field has when the user sets none.</param>
/// <param name="edit">Applies a new text and returns the edit result.</param>
/// <param name="maximumLength">Most characters allowed, or null for no limit.</param>
/// <param name="pathSelection">The path picker the field offers, or null when the text is not a path.</param>
public sealed class SetupTextField(
    SetupFieldDescription description, string value, string defaultValue, Func<string, SetupEditResult> edit,
    int? maximumLength = null, SetupPathSelectionKind? pathSelection = null) : SetupValueField<string>(description, value, defaultValue, edit)
{
    /// <summary>Most characters allowed, or null for no limit.</summary>
    public int? MaximumLength { get; } = maximumLength;
    /// <summary>The path picker the field offers, or null when the text is not a path.</summary>
    public SetupPathSelectionKind? PathSelection { get; } = pathSelection;
}

/// <summary>A field that holds a URI, or null when none is set.</summary>
/// <param name="description">Identity and presentation state of the field.</param>
/// <param name="value">The current URI.</param>
/// <param name="defaultValue">The URI the field has when the user sets none.</param>
/// <param name="edit">Applies a new URI and returns the edit result.</param>
public sealed class SetupUriField(
    SetupFieldDescription description, Uri? value, Uri? defaultValue, Func<Uri?, SetupEditResult> edit)
    : SetupValueField<Uri?>(description, value, defaultValue, edit);

/// <summary>A reference to an executable to run.</summary>
/// <param name="Value">The command name or path of the executable.</param>
public sealed record SetupExecutableReference(string Value);

/// <summary>A field that names an executable to run.</summary>
/// <param name="description">Identity and presentation state of the field.</param>
/// <param name="value">The current executable.</param>
/// <param name="defaultValue">The executable the field has when the user sets none.</param>
/// <param name="edit">Applies a new executable and returns the edit result.</param>
public sealed class SetupExecutableField(
    SetupFieldDescription description, SetupExecutableReference value, SetupExecutableReference defaultValue,
    Func<SetupExecutableReference, SetupEditResult> edit)
    : SetupValueField<SetupExecutableReference>(description, value, defaultValue, edit);

/// <summary>An integer field with optional bounds.</summary>
/// <param name="description">Identity and presentation state of the field.</param>
/// <param name="value">The current value, or null when unset.</param>
/// <param name="defaultValue">The value the field has when the user sets none.</param>
/// <param name="edit">Applies a new value and returns the edit result.</param>
/// <param name="minimum">Smallest allowed value, or null for no lower bound.</param>
/// <param name="maximum">Largest allowed value, or null for no upper bound.</param>
public sealed class SetupIntegerField(
    SetupFieldDescription description, long? value, long? defaultValue, Func<long?, SetupEditResult> edit,
    long? minimum = null, long? maximum = null)
    : SetupValueField<long?>(description, value, defaultValue, edit)
{
    /// <summary>Smallest allowed value, or null for no lower bound.</summary>
    public long? Minimum { get; } = minimum;
    /// <summary>Largest allowed value, or null for no upper bound.</summary>
    public long? Maximum { get; } = maximum;
}

/// <summary>A decimal field with optional bounds and a step.</summary>
/// <param name="description">Identity and presentation state of the field.</param>
/// <param name="value">The current value, or null when unset.</param>
/// <param name="defaultValue">The value the field has when the user sets none.</param>
/// <param name="edit">Applies a new value and returns the edit result.</param>
/// <param name="minimum">Smallest allowed value, or null for no lower bound.</param>
/// <param name="maximum">Largest allowed value, or null for no upper bound.</param>
/// <param name="step">Increment between values the editor offers.</param>
public sealed class SetupDecimalField(
    SetupFieldDescription description, decimal? value, decimal? defaultValue, Func<decimal?, SetupEditResult> edit,
    decimal? minimum = null, decimal? maximum = null, decimal step = 1)
    : SetupValueField<decimal?>(description, value, defaultValue, edit)
{
    /// <summary>Smallest allowed value, or null for no lower bound.</summary>
    public decimal? Minimum { get; } = minimum;
    /// <summary>Largest allowed value, or null for no upper bound.</summary>
    public decimal? Maximum { get; } = maximum;
    /// <summary>Increment between values the editor offers.</summary>
    public decimal Step { get; } = step;
}

/// <summary>An on or off field.</summary>
/// <param name="description">Identity and presentation state of the field.</param>
/// <param name="value">The current value.</param>
/// <param name="defaultValue">The value the field has when the user sets none.</param>
/// <param name="edit">Applies a new value and returns the edit result.</param>
public sealed class SetupBooleanField(
    SetupFieldDescription description, bool value, bool defaultValue, Func<bool, SetupEditResult> edit)
    : SetupValueField<bool>(description, value, defaultValue, edit);

/// <summary>How an edit changes a stored secret.</summary>
public enum SetupSecretEditKind { /** <summary>Leaves the stored secret unchanged.</summary> */ Keep, /** <summary>Stores a new secret.</summary> */ Replace, /** <summary>Removes the stored secret.</summary> */ Clear }

/// <summary>One-way secret input. Never place this value in diagnostics or logs.</summary>
public sealed class SetupSecretEdit
{
    private SetupSecretEdit(SetupSecretEditKind kind, string? value) { Kind = kind; Value = value; }
    /// <summary>The change this edit makes to the stored secret.</summary>
    public SetupSecretEditKind Kind { get; }
    /// <summary>The new secret for a replace edit, or null for keep and clear.</summary>
    public string? Value { get; }
    /// <summary>An edit that leaves the stored secret unchanged.</summary>
    public static SetupSecretEdit Keep { get; } = new(SetupSecretEditKind.Keep, null);
    /// <summary>An edit that removes the stored secret.</summary>
    public static SetupSecretEdit Clear { get; } = new(SetupSecretEditKind.Clear, null);
    /// <summary>Creates an edit that stores <paramref name="value"/> as the new secret.</summary>
    public static SetupSecretEdit Replace(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        return new(SetupSecretEditKind.Replace, value);
    }

    /// <inheritdoc />
    public override string ToString() => Kind.ToString();
}

/// <summary>A field for a secret. It reports whether a secret is stored and never exposes the stored value.</summary>
/// <param name="description">Identity and presentation state of the field.</param>
/// <param name="hasValue">True when a secret is stored.</param>
/// <param name="change">The pending change to the stored secret.</param>
/// <param name="edit">Applies a secret edit and returns the edit result.</param>
public sealed class SetupSecretField(
    SetupFieldDescription description, bool hasValue, SetupSecretEditKind change,
    Func<SetupSecretEdit, SetupEditResult> edit) : SetupField(description)
{
    /// <summary>True when a secret is stored.</summary>
    public bool HasValue { get; } = hasValue;
    /// <summary>The pending change to the stored secret.</summary>
    public SetupSecretEditKind Change { get; } = change;
    /// <summary>Applies <paramref name="value"/> through the edit callback, or returns an invalid result when the field is read-only, disabled or hidden.</summary>
    public SetupEditResult SetValue(SetupSecretEdit value)
    {
        ArgumentNullException.ThrowIfNull(value);
        return Description.IsReadOnly || !Description.IsEnabled || !Description.IsVisible
            ? new(SetupEditState.Invalid, [new("field-unavailable", "This field cannot be edited.", Description.Id)])
            : edit(value);
    }
}

/// <summary>Whether a model's files are in the local store.</summary>
public enum SetupInstallState
{
    /// <summary>Every file is present and the engine can load the model.</summary>
    Installed,
    /// <summary>The store holds no install record for the model.</summary>
    NotDownloaded,
    /// <summary>The store holds the model's install record, but a file it names is absent or shorter or longer than recorded.</summary>
    FilesMissing,
    /// <summary>The store holds the model's files, but this release of the engine no longer loads it.</summary>
    NotSupported
}

/// <summary>The install facts a choice shows as its chip.</summary>
/// <param name="State">The option's install state: Installed, NotDownloaded or NotSupported.</param>
/// <param name="Size">The option's total download size in bytes.</param>
public sealed record SetupChoiceInstall(SetupInstallState State, long Size);

/// <summary>One option a choice field offers.</summary>
/// <param name="Value">The value stored when the option is chosen.</param>
/// <param name="DisplayName">Label shown to the user.</param>
/// <param name="Description">Optional text that describes the option.</param>
/// <param name="Install">The option's install chip, or null for an option that has no local files.</param>
public sealed record SetupChoice(string Value, string DisplayName, string? Description = null, SetupChoiceInstall? Install = null)
{
    /// <summary>Short facts drawn as chips, such as "200K context", "Images", "Thinking".</summary>
    public IReadOnlyList<string> Tags { get; init; } = [];
}

/// <summary>A request for one page of a choice field's options.</summary>
/// <param name="Search">Search text that filters the options; empty matches every option.</param>
/// <param name="Continuation">Token from the previous page's <see cref="SetupChoicePage.Continuation"/>, or null for the first page.</param>
/// <param name="PageSize">Most options to return.</param>
/// <param name="Refresh">True asks the source to read its options again; false serves what it already holds.</param>
public sealed record SetupChoiceQuery(string Search = "", string? Continuation = null, int PageSize = 50, bool Refresh = false);
/// <summary>Outcome of a choice query.</summary>
public enum SetupChoiceState { /** <summary>The query returned its page.</summary> */ Completed, /** <summary>The field is not an enabled, visible choice field.</summary> */ Unavailable, /** <summary>The choices could not be retrieved.</summary> */ Failed, /** <summary>The caller cancelled the query.</summary> */ Cancelled }
/// <summary>One page of a choice field's options.</summary>
/// <param name="Choices">The options on this page.</param>
/// <param name="Continuation">Token that requests the next page, or null on the last page.</param>
/// <param name="State">Outcome of the query.</param>
/// <param name="Issues">Problems found while querying, or null when there are none.</param>
public sealed record SetupChoicePage(
    IReadOnlyList<SetupChoice> Choices, string? Continuation = null,
    SetupChoiceState State = SetupChoiceState.Completed, IReadOnlyList<SetupIssue>? Issues = null);

/// <summary>Choice-source behavior, independent of any UI framework or manual-entry permission.</summary>
/// <param name="SupportsSearch">Whether the source filters options by a search term.</param>
/// <param name="SupportsPaging">Whether the source returns options in pages.</param>
/// <param name="SupportsRefresh">Whether the source can reload its options.</param>
public sealed record SetupChoiceCapabilities(InferenceSupport SupportsSearch = InferenceSupport.Unknown, InferenceSupport SupportsPaging = InferenceSupport.Unknown, InferenceSupport SupportsRefresh = InferenceSupport.Unknown)
{
    /// <summary>Capabilities of a fixed option list with no search, paging or refresh.</summary>
    public static SetupChoiceCapabilities Bounded { get; } = new(InferenceSupport.Unsupported, InferenceSupport.Unsupported, InferenceSupport.Unsupported);
    /// <summary>Capabilities of a source that supports search, paging and refresh.</summary>
    public static SetupChoiceCapabilities Searchable { get; } = new(InferenceSupport.Supported, InferenceSupport.Supported, InferenceSupport.Supported);
}

/// <summary>A choice field. Its choices come from <see cref="IInferenceSettingsManager.QueryChoicesAsync"/>.</summary>
public sealed class SetupChoiceField(
    SetupFieldDescription description, string value, string defaultValue, Func<string, SetupEditResult> edit,
    bool allowsManualEntry,
    SetupSideEffect choiceSideEffects = SetupSideEffect.None,
    SetupChoiceCapabilities? capabilities = null,
    bool showValue = true)
    : SetupValueField<string>(description, value, defaultValue, edit)
{
    /// <summary>True when the user may enter a value that is not among the choices.</summary>
    public bool AllowsManualEntry { get; } = allowsManualEntry;
    /// <summary>Side effects of querying the choices, such as network use or potential billing.</summary>
    public SetupSideEffect ChoiceSideEffects { get; } = choiceSideEffects;
    /// <summary>What the choice source supports.</summary>
    public SetupChoiceCapabilities Capabilities { get; } = capabilities ?? SetupChoiceCapabilities.Bounded;
    /// <summary>False when the field holds a value the editor must not render as the selected choice, such as a model
    /// whose files are not installed. The value still saves and validates; a status field shows it instead.</summary>
    public bool ShowValue { get; } = showValue;
}

/// <summary>The selected model's install state, shown as a status card.</summary>
/// <param name="State">Whether the model's files are in the store.</param>
/// <param name="Name">The model's name.</param>
/// <param name="Location">The model store folder, as the user set it.</param>
/// <param name="FileCount">How many files the model has.</param>
/// <param name="Size">The model's total size in bytes.</param>
/// <param name="License">The model's licence.</param>
/// <param name="MissingFile">For <see cref="SetupInstallState.FilesMissing"/>, the relative path of the first absent or wrong-length file; otherwise null.</param>
/// <param name="UnsupportedReason">For <see cref="SetupInstallState.NotSupported"/>, why the engine no longer loads the
/// model; otherwise null.</param>
/// <param name="Actions">The card's buttons, in display order. They run through the settings manager like any other action.</param>
public sealed record SetupInstallStatus(SetupInstallState State, string Name, string Location, int FileCount, long Size,
    string License, string? MissingFile, string? UnsupportedReason, IReadOnlyList<SetupActionDescriptor> Actions);

/// <summary>A read-only field that shows a model's install state and the actions that change it.</summary>
/// <param name="description">Identity and presentation state of the field. The label names the card for assistive technology.</param>
/// <param name="status">The install state the card shows.</param>
public sealed class SetupInstallStatusField(SetupFieldDescription description, SetupInstallStatus status) : SetupField(description)
{
    /// <summary>The install state the card shows.</summary>
    public SetupInstallStatus Status { get; } = status;
}

/// <summary>One row of a repeatable group.</summary>
/// <param name="Id">Identifier of the row within its group.</param>
/// <param name="Fields">The fields in the row.</param>
public sealed record SetupFieldRow(string Id, IReadOnlyList<SetupField> Fields);

/// <summary>A field that holds a variable number of rows of fields.</summary>
/// <param name="description">Identity and presentation state of the field.</param>
/// <param name="rows">The current rows.</param>
/// <param name="add">Adds a row and returns the edit result.</param>
/// <param name="remove">Removes the row with the given identifier and returns the edit result.</param>
public sealed class SetupRepeatableGroupField(
    SetupFieldDescription description, IReadOnlyList<SetupFieldRow> rows,
    Func<SetupEditResult> add, Func<string, SetupEditResult> remove) : SetupField(description)
{
    /// <summary>The current rows.</summary>
    public IReadOnlyList<SetupFieldRow> Rows { get; } = rows;
    /// <summary>Adds a row, or returns an invalid result when the group is read-only, disabled or hidden.</summary>
    public SetupEditResult Add() => CanEdit ? add() : Unavailable;
    /// <summary>Removes the row <paramref name="rowId"/>, or returns an invalid result when the group is read-only, disabled or hidden.</summary>
    public SetupEditResult Remove(string rowId) => CanEdit ? remove(rowId) : Unavailable;
    private bool CanEdit => !Description.IsReadOnly && Description.IsEnabled && Description.IsVisible;
    private SetupEditResult Unavailable => new(SetupEditState.Invalid,
        [new("field-unavailable", "This group cannot be edited.", Description.Id)]);
}

/// <summary>How far a table's model-list read has come.</summary>
public enum SetupModelListingState
{
    /// <summary>The list has not been read.</summary>
    NotLoaded,
    /// <summary>The list is being read.</summary>
    Loading,
    /// <summary>The list was read.</summary>
    Loaded,
    /// <summary>The list could not be read.</summary>
    Failed
}

/// <summary>The state of the model list a table shows.</summary>
/// <param name="State">How far the read has come.</param>
/// <param name="Message">The failure's message, or null when the list loaded or has not been read.</param>
public sealed record SetupModelListing(SetupModelListingState State, string? Message);

/// <summary>One model of a table.</summary>
/// <param name="ModelId">The model's identifier.</param>
/// <param name="DisplayName">The name shown to the user.</param>
/// <param name="Listed">False for a model kept only because it has a saved value or is the default.</param>
/// <param name="IsDefault">True for the row whose identifier is the connection's model.</param>
/// <param name="ContextLimit">The row's context-limit choice.</param>
/// <param name="ThinkingCap">The row's thinking-cap choice.</param>
/// <param name="Values">The six kept request values (temperature, top-p, top-k, the two penalties and maximum output tokens), each null when unset. The context length and thinking cap are read from their choices.</param>
/// <param name="Switches">The row's support switches by switch name, each Default when unset; empty when the model offers no capability controls.</param>
/// <param name="ReasoningLevels">The kebab-case names of the levels the model offers in place of the catalog's, or null when the catalog's levels apply.</param>
public sealed record SetupModelRow(string ModelId, string DisplayName, bool Listed, bool IsDefault,
    SetupLimitChoice ContextLimit, SetupLimitChoice ThinkingCap,
    IReadOnlyDictionary<SetupModelValue, double?> Values,
    IReadOnlyDictionary<string, SetupSupport> Switches,
    IReadOnlyList<string>? ReasoningLevels);

/// <summary>A number a model's row keeps.</summary>
public enum SetupModelValue
{
    /// <summary>The model's context length in tokens.</summary>
    ContextLength,
    /// <summary>The most tokens the model may think per request.</summary>
    ThinkingCap,
    /// <summary>The temperature a request carries when the caller sets none.</summary>
    Temperature,
    /// <summary>The top_p a request carries when the caller sets none.</summary>
    TopP,
    /// <summary>The top_k a request carries when the caller sets none.</summary>
    TopK,
    /// <summary>The presence penalty a request carries when the caller sets none.</summary>
    PresencePenalty,
    /// <summary>The frequency penalty a request carries when the caller sets none.</summary>
    FrequencyPenalty,
    /// <summary>The output token cap a request carries when the caller sets none.</summary>
    MaxOutputTokens
}

/// <summary>A model's override of one support switch.</summary>
public enum SetupSupport
{
    /// <summary>No override: the adapter's own value applies.</summary>
    Default,
    /// <summary>The model is treated as supporting the capability.</summary>
    Supported,
    /// <summary>The model is treated as not supporting the capability.</summary>
    Unsupported
}

/// <summary>One change to one cell of a model's row, as text.</summary>
/// <param name="ModelId">The model whose row changes.</param>
/// <param name="Cell">The cell's name: <c>default</c>, <c>context-length</c>, <c>thinking-cap</c>, <c>temperature</c>,
/// <c>top-p</c>, <c>top-k</c>, <c>presence-penalty</c>, <c>frequency-penalty</c>, <c>max-output-tokens</c>, a
/// <c>supports-</c> switch name or <c>reasoning-levels</c>.</param>
/// <param name="Value">The new value as text, or null to clear the cell. A number is invariant-culture text; a switch is
/// <c>default</c>, <c>supported</c> or <c>unsupported</c>; <c>reasoning-levels</c> is <c>default</c> for the catalog's levels,
/// the empty text for none, or comma-separated level names; <c>default</c> is <c>true</c>.</param>
public sealed record SetupModelEdit(string ModelId, string Cell, string? Value);

/// <summary>A row's dropdown: the selected value, the first entry's label and the options after it.</summary>
/// <param name="Value">The selected value, or null when the first entry is selected.</param>
/// <param name="DefaultLabel">The first entry's label.</param>
/// <param name="Options">The options after the first entry.</param>
public sealed record SetupLimitChoice(long? Value, string DefaultLabel, IReadOnlyList<SetupLimitOption> Options);

/// <summary>One option of a row's dropdown.</summary>
/// <param name="Value">The value stored when the option is chosen.</param>
/// <param name="Label">The label shown to the user.</param>
public sealed record SetupLimitOption(long Value, string Label);

/// <summary>A connection's models as one table of choices and request values.</summary>
/// <param name="description">Identity and presentation state of the field.</param>
/// <param name="listing">The state of the model list the table shows.</param>
/// <param name="rows">The rows in display order.</param>
/// <param name="showsContextLimit">True when rows show a context-limit dropdown.</param>
/// <param name="showsThinkingCap">True when rows show a thinking-cap dropdown.</param>
/// <param name="setDefault">Makes one model the connection's model.</param>
/// <param name="setValue">Sets or clears one number of one model; null clears it.</param>
/// <param name="setSwitch">Sets or clears one support switch of one model, by switch name.</param>
/// <param name="setReasoningLevels">Replaces one model's reasoning levels by kebab-case name; null selects the catalog's levels and an empty list offers none.</param>
/// <param name="apply">Applies a batch of cell edits all or nothing, with the same checks as the setters above.</param>
public sealed class SetupModelTableField(
    SetupFieldDescription description, SetupModelListing listing, IReadOnlyList<SetupModelRow> rows,
    bool showsContextLimit, bool showsThinkingCap,
    Func<string, SetupEditResult> setDefault,
    Func<string, SetupModelValue, double?, SetupEditResult> setValue,
    Func<string, string, SetupSupport, SetupEditResult> setSwitch,
    Func<string, IReadOnlyList<string>?, SetupEditResult> setReasoningLevels,
    Func<IReadOnlyList<SetupModelEdit>, SetupEditResult> apply) : SetupField(description)
{
    /// <summary>The state of the model list the table shows.</summary>
    public SetupModelListing Listing { get; } = listing;
    /// <summary>The rows in display order.</summary>
    public IReadOnlyList<SetupModelRow> Rows { get; } = rows;
    /// <summary>True when rows show a context-limit dropdown.</summary>
    public bool ShowsContextLimit { get; } = showsContextLimit;
    /// <summary>True when rows show a thinking-cap dropdown.</summary>
    public bool ShowsThinkingCap { get; } = showsThinkingCap;
    /// <summary>Makes <paramref name="modelId"/> the connection's model, or returns an invalid result when the field is read-only, disabled or hidden.</summary>
    public SetupEditResult SetDefault(string modelId) => CanEdit ? setDefault(modelId) : Unavailable;
    /// <summary>Sets or clears one number of <paramref name="modelId"/>, or returns an invalid result when the value is out of range or the field is read-only, disabled or hidden.</summary>
    public SetupEditResult SetValue(string modelId, SetupModelValue name, double? value) => CanEdit ? setValue(modelId, name, value) : Unavailable;
    /// <summary>Sets or clears one support switch of <paramref name="modelId"/>, or returns an invalid result when the switch is unknown or the field is read-only, disabled or hidden.</summary>
    public SetupEditResult SetSwitch(string modelId, string switchName, SetupSupport value) => CanEdit ? setSwitch(modelId, switchName, value) : Unavailable;
    /// <summary>Replaces the reasoning levels of <paramref name="modelId"/>, or returns an invalid result when a name is unknown or the field is read-only, disabled or hidden.</summary>
    public SetupEditResult SetReasoningLevels(string modelId, IReadOnlyList<string>? levels) => CanEdit ? setReasoningLevels(modelId, levels) : Unavailable;
    /// <summary>Applies <paramref name="edits"/> in order, all or nothing: the first edit that is refused restores the
    /// table's state from before the call, including edits made earlier and not yet saved, and its result is returned. A
    /// refusal also comes from an unknown cell or a value that is not text of the cell's kind. An exception from an edit
    /// restores the state the same way and propagates. Returns an invalid result when the field is read-only, disabled or hidden.</summary>
    public SetupEditResult Apply(IReadOnlyList<SetupModelEdit> edits) => CanEdit ? apply(edits) : Unavailable;
    private bool CanEdit => !Description.IsReadOnly && Description.IsEnabled && Description.IsVisible;
    private SetupEditResult Unavailable => new(SetupEditState.Invalid,
        [new("field-unavailable", "This field cannot be edited.", Description.Id)]);
}
