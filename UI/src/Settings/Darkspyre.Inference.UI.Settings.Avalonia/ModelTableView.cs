using Darkspyre.Inference.Common;
using Darkspyre.Inference.Common.Setup;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Layout;
using Avalonia.Threading;

namespace Darkspyre.Inference.UI.Settings.Avalonia;

/// <summary>
/// A connection's models as one table: a Default checkbox, an On switch, the context-limit and thinking-cap
/// dropdowns and an Advanced button of every row, with Turn all on and off, Refresh list and a filter. The Advanced
/// button shows a <see cref="ModelAdvancedPanel"/> in the host's sheet. A Model ID box with Use model makes a typed ID
/// the default, and typed text not yet used is pending input; Cancel loading ends the model-list loads in flight. The
/// table owns every cell the field refused, keyed
/// by model and cell (a number's text, or the cell of a dropdown, switch, level set or the Default choice, with the
/// refusal's message; a refused choice control keeps showing the stored value), so it survives the sheet closing and
/// returns when the sheet opens again; every such cell is reported to the editor as
/// pending input on the table's own field, which blocks Save, and its row's Advanced button is marked. Only an accepted
/// edit of a cell removes it. A model that leaves the field while it holds such a cell stays as an unlisted row, from its
/// last values, until no cell is held. Rows are keyed by model id; a row's
/// controls are created once and updated in place, and the rows are rebuilt only when the sequence of model ids
/// changes. The table reads no model list on its own: the editor loads it when attached, and Refresh list asks for a
/// fresh one.
/// </summary>
[System.Diagnostics.CodeAnalysis.SuppressMessage("Design", "CA1001", Justification = "A control is never disposed: the editor calls Release when the field leaves it or the editor closes, which cancels the table's work.")]
internal sealed class ModelTableView : UserControl
{
    private readonly InferenceSettings settings;
    private readonly IInferenceSettingsManager manager;
    private readonly IAvaloniaSettingsInteractionHost host;
    private readonly ModelSwitches? switches;
    private readonly Action<SetupNotice>? notice;
    private readonly Func<SetupEditResult, Task> edited;
    private readonly Func<SetupEditorInputState.Input> input;
    private readonly SetupEditorInputState inputs;
    private readonly Dictionary<(string ModelId, string Cell), PendingCell> pending = [];
    private readonly Dictionary<string, SetupModelRow> retained = new(StringComparer.Ordinal);
    private SetupModelTableField field;
    private ModelAdvancedPanel? advanced;
    private readonly WrapPanel heading = new() { ItemSpacing = 12, LineSpacing = 6 };
    private readonly TextBox filter;
    private readonly StackPanel headerHost = new();
    private readonly StackPanel rowsPanel = new() { Spacing = 4 };
    private readonly TextBlock status;
    private readonly TextBlock connectionNote = SetupFieldInput.Text("This connection is off. Turn it on in the Connections list to change its models.", "inference-settings-help");
    private readonly Button turnOn;
    private readonly Button turnOff;
    private readonly Button refresh;
    private readonly Button cancelLoading;
    private readonly TextBox typed;
    private readonly Button useTyped;
    private readonly Dictionary<string, ModelRowView> rows = new(StringComparer.Ordinal);
    private readonly List<string> rowOrder = [];
    private readonly CancellationTokenSource lifetime = new();
    private CancellationTokenSource? switchCancellation;
    private SetupModelListingState listed = SetupModelListingState.NotLoaded;
    private ModelSwitchReading? switchReading;
    private string columnShape = string.Empty;
    private bool syncing;
    private bool unavailable;
    private bool refreshing;
    private bool released;

    internal ModelTableView(SetupModelTableField field, InferenceSettings settings, IInferenceSettingsManager manager,
        IAvaloniaSettingsInteractionHost host, ModelSwitches? switches, Action<SetupNotice>? notice, Func<SetupEditResult, Task> edited, Func<SetupEditorInputState.Input> input,
        SetupEditorInputState inputs)
    {
        this.inputs = inputs;
        this.field = field;
        this.settings = settings;
        this.manager = manager;
        this.host = host;
        this.switches = switches;
        this.notice = notice;
        this.edited = edited;
        this.input = input;
        global::Avalonia.Automation.AutomationProperties.SetName(this, field.Description.DisplayName);
        this.turnOn = InferenceSettingsEditor.Button("Turn all on", "outline", () => this.SetShownAsync(true));
        this.turnOff = InferenceSettingsEditor.Button("Turn all off", "outline", () => this.SetShownAsync(false));
        this.refresh = InferenceSettingsEditor.Button("Refresh list", "ghost", this.RefreshAsync);
        this.status = SetupFieldInput.Text(string.Empty, "inference-settings-status");
        this.cancelLoading = InferenceSettingsEditor.Button("Cancel loading", "ghost", () =>
        {
            this.inputs.CancelModelLists();
            return Task.CompletedTask;
        });
        this.heading.Children.Add(this.turnOn);
        this.heading.Children.Add(this.turnOff);
        this.heading.Children.Add(this.refresh);
        this.heading.Children.Add(this.cancelLoading);
        this.heading.Children.Add(this.status);
        this.heading.Children.Add(this.connectionNote);
        this.filter = new TextBox { PlaceholderText = "Filter models" };
        global::Avalonia.Automation.AutomationProperties.SetName(this.filter, "Filter models");
        this.filter.TextChanged += (_, _) => this.ApplyFilter();
        this.typed = new TextBox { PlaceholderText = "Model ID" };
        global::Avalonia.Automation.AutomationProperties.SetName(this.typed, "Model ID");
        this.typed.TextChanged += (_, _) => _ = this.HoldTypedAsync();
        this.typed.KeyDown += (_, args) =>
        {
            if (args.Key != global::Avalonia.Input.Key.Enter) return;
            args.Handled = true;
            _ = this.UseTypedAsync();
        };
        this.useTyped = InferenceSettingsEditor.Button("Use model", "outline", this.UseTypedAsync);
        DockPanel typedRow = new();
        DockPanel.SetDock(this.useTyped, Dock.Right);
        typedRow.Children.Add(this.useTyped);
        typedRow.Children.Add(this.typed);
        typedRow.Classes.Add("inference-settings-choice-search");
        StackPanel layout = new() { Spacing = 12 };
        layout.Classes.Add("inference-settings-model-table");
        layout.Children.Add(this.heading);
        layout.Children.Add(typedRow);
        layout.Children.Add(this.filter);
        layout.Children.Add(this.headerHost);
        layout.Children.Add(this.rowsPanel);
        this.Content = layout;
        this.columnShape = this.Shape();
        this.BuildHeader();
        this.RebuildRows();
        this.UpdateStatus();
        this.UpdateControls();
    }

    /// <summary>Redraws the table for its latest <paramref name="current"/> field; <paramref name="isUnavailable"/> makes every control unavailable.</summary>
    internal void Update(SetupModelTableField current, bool isUnavailable)
    {
        this.SyncRetained(current);
        this.field = current;
        this.unavailable = isUnavailable;
        this.advanced?.Update(current, isUnavailable);
        if (this.Shape() != this.columnShape)
        {
            this.columnShape = this.Shape();
            this.rows.Clear();
            this.rowOrder.Clear();
            this.BuildHeader();
            this.RebuildRows();
        }
        bool loadFinished = current.Listing.State is SetupModelListingState.Loaded or SetupModelListingState.Failed
            && this.listed is not (SetupModelListingState.Loaded or SetupModelListingState.Failed);
        this.listed = current.Listing.State;
        IReadOnlyList<SetupModelRow> shown = this.Rows;
        string[] ids = [.. shown.Select(row => row.ModelId)];
        if (!ids.SequenceEqual(this.rowOrder)) this.RebuildRows();
        else foreach (SetupModelRow row in shown) this.UpdateRow(this.rows[row.ModelId], row);
        if (loadFinished && !this.refreshing) _ = this.ReadSwitchesAsync();
        this.ApplySwitches();
        this.ApplyFilter();
        this.UpdateStatus();
        this.UpdateControls();
    }

    /// <summary>Stops the table's work, as when it leaves the editor or the editor closes.</summary>
    internal void Release()
    {
        if (this.released) return;
        this.released = true;
        this.pending.Clear();
        this.retained.Clear();
        this.advanced = null;
        this.lifetime.Cancel();
        this.switchCancellation?.Cancel();
    }

    private string Shape() => (this.switches is null ? string.Empty : "On")
        + (this.field.ShowsContextLimit ? "Context" : string.Empty)
        + (this.field.ShowsThinkingCap ? "Thinking" : string.Empty);

    // One column per shown kind: the Default checkbox, the model name, then the On switch and the two dropdowns as shown, and the Advanced button.
    private List<(string Heading, GridLength Width)> Columns =>
    [
        ("Default", GridLength.Auto),
        ("Model", new GridLength(1, GridUnitType.Star)),
        .. this.switches is null ? [] : new[] { ("On", GridLength.Auto) },
        .. this.field.ShowsContextLimit ? new[] { ("Context limit", GridLength.Auto) } : [],
        .. this.field.ShowsThinkingCap ? new[] { ("Thinking cap", GridLength.Auto) } : [],
        ("Advanced", GridLength.Auto),
    ];

    private void BuildHeader()
    {
        this.headerHost.Children.Clear();
        List<(string Heading, GridLength Width)> columns = this.Columns;
        Grid line = new() { ColumnSpacing = 12 };
        foreach ((string heading, GridLength width) in columns) line.ColumnDefinitions.Add(new ColumnDefinition { Width = width });
        for (int index = 0; index < columns.Count; index++)
        {
            TextBlock label = SetupFieldInput.Text(columns[index].Heading, "inference-settings-table-head");
            Grid.SetColumn(label, index);
            line.Children.Add(label);
        }
        this.headerHost.Children.Add(line);
    }

    private ModelRowView BuildRow(SetupModelRow model)
    {
        Grid line = new() { ColumnSpacing = 12 };
        foreach ((string heading, GridLength width) in this.Columns) line.ColumnDefinitions.Add(new ColumnDefinition { Width = width });
        int column = 0;
        CheckBox defaultBox = new() { IsChecked = model.IsDefault, VerticalAlignment = VerticalAlignment.Center };
        Grid.SetColumn(defaultBox, column++);
        StackPanel nameColumn = new() { Spacing = 2 };
        TextBlock name = SetupFieldInput.Text(model.DisplayName);
        TextBlock notListed = SetupFieldInput.Text("Not listed by the endpoint", "inference-settings-help");
        notListed.IsVisible = !model.Listed;
        nameColumn.Children.Add(name);
        nameColumn.Children.Add(notListed);
        Grid.SetColumn(nameColumn, column++);
        ToggleSwitch? toggle = null;
        if (this.switches is not null)
        {
            toggle = new ToggleSwitch { OnContent = null, OffContent = null, VerticalAlignment = VerticalAlignment.Center };
            Grid.SetColumn(toggle, column++);
        }
        ComboBox? context = this.field.ShowsContextLimit ? new ComboBox { MinWidth = 148, VerticalAlignment = VerticalAlignment.Center } : null;
        if (context is not null) Grid.SetColumn(context, column++);
        ComboBox? thinking = this.field.ShowsThinkingCap ? new ComboBox { MinWidth = 148, VerticalAlignment = VerticalAlignment.Center } : null;
        if (thinking is not null) Grid.SetColumn(thinking, column++);
        Button advancedButton = InferenceSettingsEditor.Button("Advanced…", "ghost", () => this.ShowAdvancedAsync(model.ModelId));
        advancedButton.VerticalAlignment = VerticalAlignment.Center;
        Grid.SetColumn(advancedButton, column);
        line.Children.Add(defaultBox);
        line.Children.Add(nameColumn);
        if (toggle is not null) line.Children.Add(toggle);
        if (context is not null) line.Children.Add(context);
        if (thinking is not null) line.Children.Add(thinking);
        line.Children.Add(advancedButton);
        string modelId = model.ModelId;
        global::Avalonia.Automation.AutomationProperties.SetName(defaultBox, model.DisplayName + " default");
        defaultBox.IsCheckedChanged += (_, _) => this.OnDefaultChanged(modelId, defaultBox);
        if (toggle is not null)
        {
            global::Avalonia.Automation.AutomationProperties.SetName(toggle, model.DisplayName);
            toggle.IsCheckedChanged += (_, _) =>
            {
                if (!this.syncing && toggle.IsChecked != this.RowSwitch(modelId).On) _ = this.SetAsync([modelId], toggle.IsChecked == true);
            };
        }
        if (context is not null) this.WireLimitChoices(context, modelId, context: true);
        if (thinking is not null) this.WireLimitChoices(thinking, modelId, context: false);
        ModelRowView row = new() { ModelId = modelId, Line = line, Default = defaultBox, Name = name, NotListed = notListed, Toggle = toggle, Context = context, Thinking = thinking, Advanced = advancedButton };
        this.UpdateRow(row, model);
        return row;
    }

    private void UpdateRow(ModelRowView row, SetupModelRow model)
    {
        this.syncing = true;
        try
        {
            row.Name.Text = model.DisplayName;
            row.NotListed.IsVisible = !model.Listed;
            row.Default.IsChecked = model.IsDefault;
            global::Avalonia.Automation.AutomationProperties.SetName(row.Default, model.DisplayName + " default");
            if (row.Toggle is not null) global::Avalonia.Automation.AutomationProperties.SetName(row.Toggle, model.DisplayName);
            this.MarkAdvanced(row, model.DisplayName);
            this.UpdateLimitChoices(row.Context, model.ContextLimit, "Context limit", this.PendingFor(model.ModelId, CellKey(SetupModelValue.ContextLength)) is not null);
            this.UpdateLimitChoices(row.Thinking, model.ThinkingCap, "Thinking cap", this.PendingFor(model.ModelId, CellKey(SetupModelValue.ThinkingCap)) is not null);
            this.ApplySwitchState(row);
        }
        finally { this.syncing = false; }
    }

    private void RebuildRows()
    {
        this.rowsPanel.Children.Clear();
        Dictionary<string, ModelRowView> kept = new(StringComparer.Ordinal);
        foreach (ModelRowView row in this.rows.Values) kept[row.ModelId] = row;
        this.rows.Clear();
        this.rowOrder.Clear();
        foreach (SetupModelRow model in this.Rows)
        {
            ModelRowView row = kept.TryGetValue(model.ModelId, out ModelRowView? existing) ? existing : this.BuildRow(model);
            if (existing is not null) this.UpdateRow(row, model);
            this.rowsPanel.Children.Add(row.Line);
            this.rows[row.ModelId] = row;
            this.rowOrder.Add(row.ModelId);
        }
    }

    private void WireLimitChoices(ComboBox combo, string modelId, bool context)
    {
        combo.SelectionChanged += (_, _) =>
        {
            if (this.syncing || combo.SelectedItem is not LimitOptionItem picked) return;
            _ = this.SetLimitAsync(modelId, context, picked.Value);
        };
    }

    // The dropdown's first entry is the choice's default label; choosing it stores no value.
    // While a choice is refused the dropdown shows the stored value as its placeholder, with nothing selected, so choosing
    // the stored value is a selection change like any other and clears the refusal.
    private void UpdateLimitChoices(ComboBox? combo, SetupLimitChoice choice, string name, bool refused)
    {
        if (combo is null) return;
        List<LimitOptionItem> items = [new(null, choice.DefaultLabel), .. choice.Options.Select(option => new LimitOptionItem(option.Value, option.Label))];
        if (combo.ItemsSource is not List<LimitOptionItem> current || !current.SequenceEqual(items)) combo.ItemsSource = items;
        LimitOptionItem selected = items.FirstOrDefault(item => item.Value == choice.Value) ?? items[0];
        combo.PlaceholderText = refused ? selected.Label : null;
        LimitOptionItem? shown = refused ? null : selected;
        if (!ReferenceEquals(combo.SelectedItem, shown)) combo.SelectedItem = shown;
        combo.IsEnabled = !this.unavailable;
        global::Avalonia.Automation.AutomationProperties.SetName(combo, name);
    }

    private async Task SetLimitAsync(string modelId, bool context, long? value)
    {
        if (this.unavailable || this.released) return;
        SetupModelValue cell = context ? SetupModelValue.ContextLength : SetupModelValue.ThinkingCap;
        SetupEditResult result = this.field.SetValue(modelId, cell, value);
        string subject = (this.RowFor(modelId)?.DisplayName ?? modelId) + (context ? " context limit" : " thinking cap");
        await this.EditCellAsync(modelId, CellKey(cell), string.Empty, subject, result);
    }

    // Shows the model's Advanced panel in the host's sheet and returns when the person closes it.
    private async Task ShowAdvancedAsync(string modelId)
    {
        if (this.released || this.advanced is not null) return;
        SetupModelRow? model = this.RowFor(modelId);
        if (model is null || !this.rows.TryGetValue(modelId, out ModelRowView? row)) return;
        ModelAdvancedPanel panel = new(this.field, modelId, this.unavailable, this);
        this.advanced = panel;
        try { await this.host.ShowSheetAsync(row.Advanced, "Advanced: " + model.DisplayName, panel, this.lifetime.Token); }
        catch (OperationCanceledException) { }
        catch (Exception error)
        {
            this.notice?.Invoke(new SetupNotice("Advanced settings", $"The host could not show the sheet ({error.GetType().Name}): {error.Message}", SetupNoticeLevel.Warning));
        }
        finally { this.advanced = null; }
        // A retained row stays while its sheet is open; once the sheet is closed with nothing held, the table redraws without it.
        if (!this.released && this.retained.ContainsKey(modelId) && !this.pending.Keys.Any(key => key.ModelId == modelId))
            await this.edited(SetupEditResult.Applied);
    }

    private void OnDefaultChanged(string modelId, CheckBox box)
    {
        if (this.syncing) return;
        if (box.IsChecked != true)
        {
            // A click on the checked row's box is ignored, so one default remains.
            this.syncing = true;
            try { box.IsChecked = true; }
            finally { this.syncing = false; }
            // With a Default choice refused, a click on the stored default accepts it again, which clears the refusal.
            if (this.pending.Keys.Any(key => key.Cell == DefaultKey) && this.RowFor(modelId) is { IsDefault: true } && !this.unavailable && !this.released)
                _ = this.EditCellAsync(modelId, DefaultKey, string.Empty, (this.RowFor(modelId)?.DisplayName ?? modelId) + " default", this.field.SetDefault(modelId));
            return;
        }
        if (!this.unavailable && !this.released)
            _ = this.EditCellAsync(modelId, DefaultKey, string.Empty, (this.RowFor(modelId)?.DisplayName ?? modelId) + " default", this.field.SetDefault(modelId));
    }

    // Text in the Model ID box that is not in use yet is pending input, so Save never drops it unnoticed.
    private Task HoldTypedAsync()
    {
        bool holds = !string.IsNullOrWhiteSpace(this.typed.Text);
        if (this.released || holds == this.pending.ContainsKey(TypedCell)) return Task.CompletedTask;
        if (holds)
        {
            const string message = "Press Use model, or clear the Model ID box.";
            this.pending[TypedCell] = new PendingCell(string.Empty, message, new SetupIssue("input-unapplied", message, this.field.Description.Id));
        }
        else this.pending.Remove(TypedCell);
        return this.PublishAsync(SetupEditResult.Applied);
    }

    // Makes the typed ID the connection's default model. The field lists it as a row the endpoint does not list.
    private async Task UseTypedAsync()
    {
        string id = this.typed.Text?.Trim() ?? string.Empty;
        if (id.Length == 0 || this.unavailable || this.released) return;
        SetupEditResult result = this.field.SetDefault(id);
        if (result.State == SetupEditState.Applied)
        {
            this.pending.Remove(TypedCell);
            this.typed.Text = string.Empty;
        }
        await this.EditCellAsync(id, DefaultKey, string.Empty, id + " default", result);
    }

    /// <summary>The key of a number or limit cell in the pending map.</summary>
    internal static string CellKey(SetupModelValue value) => value.ToString();

    /// <summary>The key of a support switch's cell in the pending map.</summary>
    internal static string SwitchKey(string switchName) => "switch:" + switchName;

    /// <summary>The key of the reasoning levels' cell in the pending map.</summary>
    internal const string LevelsKey = "levels";

    // The Default choice is one cell for the whole table: the entry is keyed by the model whose default was refused.
    private const string DefaultKey = "default";

    // The Model ID box belongs to no row, so its entry has no model id.
    private static readonly (string ModelId, string Cell) TypedCell = (string.Empty, "typed");

    /// <summary>The rows shown: the field's, and each retained model that holds a refused cell, in the field's order by name.</summary>
    private IReadOnlyList<SetupModelRow> Rows => this.retained.Count == 0 ? this.field.Rows
        : [.. this.field.Rows.Concat(this.retained.Values.Where(kept => this.field.Rows.All(row => row.ModelId != kept.ModelId)))
            .OrderBy(row => row.DisplayName, StringComparer.Ordinal)];

    /// <summary>The shown row of <paramref name="modelId"/>, or null when the table shows none.</summary>
    internal SetupModelRow? RowFor(string modelId) => this.Rows.FirstOrDefault(row => row.ModelId == modelId);

    /// <summary>What the field last refused in <paramref name="cell"/> of <paramref name="modelId"/>, or null when the cell holds nothing.</summary>
    internal PendingCell? PendingFor(string modelId, string cell) =>
        this.pending.TryGetValue((modelId, cell), out PendingCell? held) ? held : null;

    /// <summary>
    /// Reports an edit of one cell. An applied result removes only that cell's entry; a refused one keeps the attempted
    /// <paramref name="text"/> (a number cell's text; empty for a choice) with the result's message.
    /// <paramref name="subject"/> names the cell in the message the editor shows. Every other cell's entry stays, so a
    /// successful edit never hides another cell's error. An accepted Default removes every refused Default, since they are
    /// one choice.
    /// </summary>
    internal Task EditCellAsync(string modelId, string cell, string text, string subject, SetupEditResult result)
    {
        if (this.released) return Task.CompletedTask;
        if (result.State == SetupEditState.Applied)
        {
            if (cell == DefaultKey)
                foreach ((string ModelId, string Cell) key in this.pending.Keys.Where(key => key.Cell == DefaultKey).ToArray()) this.pending.Remove(key);
            else this.pending.Remove((modelId, cell));
        }
        else
        {
            string message = result.Issues.Count > 0 ? result.Issues[0].Message : "The edit was not applied.";
            this.pending[(modelId, cell)] = new PendingCell(text, message,
                new SetupIssue("input-invalid", subject + ": " + message, this.field.Description.Id));
        }
        return this.PublishAsync(result);
    }

    // The table's one entry in the editor's input state holds every pending cell: Save is blocked while any is held, and
    // the issues are the cells' own.
    private Task PublishAsync(SetupEditResult result)
    {
        this.WriteInput();
        this.MarkRows();
        return this.edited(result);
    }

    private void WriteInput()
    {
        SetupEditorInputState.Input state = this.input();
        state.Pending = this.pending.Count > 0;
        state.Issues = [.. this.pending.Values.Select(held => held.Issue)];
    }

    // A model that leaves the field while it holds a refused cell stays as a row from its last values, so the cell is
    // never hidden and its sheet can reopen. It goes once no cell is held (or the field lists it again) and its sheet is closed.
    private void SyncRetained(SetupModelTableField current)
    {
        HashSet<string> present = [.. current.Rows.Select(row => row.ModelId)];
        foreach (string id in this.pending.Keys.Select(key => key.ModelId).Distinct().Where(id => id.Length > 0 && !present.Contains(id) && !this.retained.ContainsKey(id)).ToArray())
        {
            SetupModelRow last = this.field.Rows.FirstOrDefault(row => row.ModelId == id)
                ?? new SetupModelRow(id, id, false, false, new SetupLimitChoice(null, "Default", []), new SetupLimitChoice(null, "No cap", []),
                    new Dictionary<SetupModelValue, double?>(), new Dictionary<string, SetupSupport>(), null);
            this.retained[id] = last with { Listed = false, IsDefault = false };
        }
        foreach (string id in this.retained.Keys.ToArray())
        {
            bool held = this.pending.Keys.Any(key => key.ModelId == id);
            if (present.Contains(id) || !held && this.advanced?.ModelId != id) this.retained.Remove(id);
        }
    }

    private void MarkRows()
    {
        foreach (SetupModelRow model in this.Rows)
            if (this.rows.TryGetValue(model.ModelId, out ModelRowView? row)) this.MarkAdvanced(row, model.DisplayName);
    }

    // A row with unapplied text shows its Advanced button marked and says so to assistive technology.
    private void MarkAdvanced(ModelRowView row, string displayName)
    {
        bool held = this.pending.Keys.Any(key => key.ModelId == row.ModelId);
        row.Advanced.Classes.Set("unapplied", held);
        global::Avalonia.Controls.ToolTip.SetTip(row.Advanced, held ? "This model has a value the field refused. Correct it to clear it." : null);
        global::Avalonia.Automation.AutomationProperties.SetName(row.Advanced,
            displayName + (held ? " advanced settings, has unapplied input" : " advanced settings"));
    }

    /// <summary>What a cell holds that the field did not accept, with the field's message and the issue the editor shows.</summary>
    /// <param name="Text">The text left in a number cell; empty for a choice cell, which keeps showing its stored value.</param>
    /// <param name="Message">The refusal's message, shown with the cell.</param>
    /// <param name="Issue">The issue reported on the table's field.</param>
    internal sealed record PendingCell(string Text, string Message, SetupIssue Issue);

    private ModelSwitchState RowSwitch(string modelId) =>
        this.switchReading?.Models is { } states && states.TryGetValue(modelId, out ModelSwitchState? state) ? state : new ModelSwitchState(false, false);

    private void ApplySwitchState(ModelRowView row)
    {
        if (row.Toggle is null) return;
        if (this.switchReading?.Models is { } states && states.TryGetValue(row.ModelId, out ModelSwitchState? state))
        {
            row.Toggle.IsChecked = state.On;
            row.Toggle.IsEnabled = !this.unavailable && this.switchReading?.ConnectionOn == true;
            row.Line.Classes.Set("switched-off", state.On && !state.Effective);
        }
        else
        {
            // A row the switch result omits shows its toggle unavailable.
            row.Toggle.IsChecked = false;
            row.Toggle.IsEnabled = false;
            row.Line.Classes.Remove("switched-off");
        }
    }

    private void ApplySwitches()
    {
        this.syncing = true;
        try
        {
            foreach (ModelRowView row in this.rows.Values) this.ApplySwitchState(row);
        }
        finally { this.syncing = false; }
    }

    private async Task ReadSwitchesAsync()
    {
        if (this.released || this.switches is not { } switches) return;
        this.switchCancellation?.Cancel();
        CancellationTokenSource cancellation = new();
        this.switchCancellation = cancellation;
        try
        {
            List<string> ids = [.. this.Rows.Select(row => row.ModelId)];
            ModelSwitchReading? reading = await switches.Read(ids, cancellation.Token);
            if (this.released || !ReferenceEquals(this.switchCancellation, cancellation)) return;
            this.switchReading = reading;
            if (!this.released) Dispatcher.UIThread.Post(() =>
            {
                this.ApplySwitches();
                this.UpdateControls();
            });
        }
        catch (OperationCanceledException) { }
        catch (Exception) { /* A failed switch read keeps the last known states; the next load or Set reads again. */ }
        finally
        {
            if (ReferenceEquals(this.switchCancellation, cancellation)) this.switchCancellation = null;
        }
    }

    private async Task SetAsync(List<string> modelIds, bool on)
    {
        if (this.unavailable || this.released || this.switchReading?.ConnectionOn != true || this.switches is not { } switches || modelIds.Count == 0) return;
        string? message = await switches.Set(modelIds, on, this.lifetime.Token);
        if (this.released) return;
        if (message is not null) this.notice?.Invoke(new SetupNotice("Model switches", message, SetupNoticeLevel.Warning));
        await this.ReadSwitchesAsync();
    }

    private async Task SetShownAsync(bool on)
    {
        string text = this.filter.Text ?? string.Empty;
        List<string> ids = [.. this.Rows
            .Where(row => text.Length == 0 || row.DisplayName.Contains(text, StringComparison.OrdinalIgnoreCase) || row.ModelId.Contains(text, StringComparison.OrdinalIgnoreCase))
            .Select(row => row.ModelId)];
        await this.SetAsync(ids, on);
    }

    private async Task RefreshAsync()
    {
        if (this.unavailable || this.released) return;
        this.refreshing = true;
        try
        {
            using var cancellation = CancellationTokenSource.CreateLinkedTokenSource(this.lifetime.Token, this.inputs.ModelListToken);
            Task<SetupEditResult> loading = this.manager.LoadModelsAsync(this.settings, refresh: true, cancellation.Token);
            if (!this.released) await this.edited(SetupEditResult.Applied);
            SetupEditResult result = await loading;
            if (!this.released) await this.edited(result);
        }
        // A cancelled load leaves the last list; the redraw drops its loading status.
        catch (OperationCanceledException) { if (!this.released) await this.edited(SetupEditResult.Applied); }
        catch (Exception) { /* The listing keeps its state; the status line shows what the load reported. */ }
        finally { this.refreshing = false; }
        if (!this.released) await this.ReadSwitchesAsync();
    }

    private void ApplyFilter()
    {
        string text = this.filter.Text ?? string.Empty;
        foreach (ModelRowView row in this.rows.Values)
        {
            SetupModelRow? model = this.RowFor(row.ModelId);
            row.Line.IsVisible = model is null || text.Length == 0
                || model.DisplayName.Contains(text, StringComparison.OrdinalIgnoreCase) || model.ModelId.Contains(text, StringComparison.OrdinalIgnoreCase);
        }
    }

    private void UpdateStatus()
    {
        string? text = this.field.Listing.State switch
        {
            SetupModelListingState.Loading => "Loading models",
            SetupModelListingState.Failed => this.field.Listing.Message,
            _ => null,
        };
        this.status.Text = text ?? string.Empty;
        this.status.IsVisible = text is not null;
    }

    private void UpdateControls()
    {
        this.connectionNote.IsVisible = this.switchReading is { ConnectionOn: false };
        this.turnOn.IsEnabled = !this.unavailable && this.switchReading?.ConnectionOn == true;
        this.turnOff.IsEnabled = !this.unavailable && this.switchReading?.ConnectionOn == true;
        this.refresh.IsEnabled = !this.unavailable;
        this.cancelLoading.IsVisible = this.field.Listing.State == SetupModelListingState.Loading;
        this.typed.IsEnabled = !this.unavailable;
        this.useTyped.IsEnabled = !this.unavailable;
        this.filter.IsEnabled = !this.unavailable;
        foreach (ModelRowView row in this.rows.Values) row.Default.IsEnabled = !this.unavailable;
    }

    // One dropdown entry: its stored value, or null for the first entry, and its label.
    private sealed record LimitOptionItem(long? Value, string Label)
    {
        public override string ToString() => Label;
    }

    private sealed class ModelRowView
    {
        internal required string ModelId { get; init; }
        internal required Grid Line { get; init; }
        internal required CheckBox Default { get; init; }
        internal required TextBlock Name { get; init; }
        internal required TextBlock NotListed { get; init; }
        internal required ToggleSwitch? Toggle { get; init; }
        internal required ComboBox? Context { get; init; }
        internal required ComboBox? Thinking { get; init; }
        internal required Button Advanced { get; init; }
    }
}