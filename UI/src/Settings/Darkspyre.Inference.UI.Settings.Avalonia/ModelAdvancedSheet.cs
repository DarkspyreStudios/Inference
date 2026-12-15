using System.Globalization;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Layout;
using Avalonia.Threading;
using Darkspyre.Inference.Common.LLM;
using Darkspyre.Inference.Common.Setup;

namespace Darkspyre.Inference.UI.Settings.Avalonia;

/// <summary>
/// The Advanced sheet of one model row, a layered surface over the models table: the six kept request values as number
/// boxes, the support switches as Default, Supported or Unsupported dropdowns and the reasoning levels as checkboxes with
/// "Use the model's levels". Every edit is applied to the field as it is made, like the row's own dropdowns, so the
/// editor's unsaved-change state follows it. A number is applied when its box loses focus or Enter is pressed; a value the
/// field refuses shows its message under the box and keeps the sheet open until it is corrected. The sheet reads its model
/// from each redraw of the table, closes when the row leaves it, and disables its controls while the table is unavailable.
/// </summary>
internal sealed class ModelAdvancedSheet : Grid
{
    // The six kept values in the order the sheet shows them; Whole marks the values stored as whole numbers.
    private static readonly (SetupModelValue Value, string Label, bool Whole)[] Numbers =
    [
        (SetupModelValue.Temperature, "Temperature", false),
        (SetupModelValue.TopP, "top_p", false),
        (SetupModelValue.TopK, "top_k", true),
        (SetupModelValue.PresencePenalty, "Presence penalty", false),
        (SetupModelValue.FrequencyPenalty, "Frequency penalty", false),
        (SetupModelValue.MaxOutputTokens, "Maximum output tokens", true),
    ];

    // The support switches' names, as the field names them, and their labels.
    private static readonly (string Name, string Label)[] Switches =
    [
        ("supports-streaming", "Streaming"),
        ("supports-streaming-usage", "Streaming usage"),
        ("supports-usage-deltas", "Usage deltas"),
        ("supports-reasoning-text", "Reasoning text"),
        ("supports-model-listing", "Model listing"),
        ("supports-account-usage", "Account usage"),
        ("supports-json-schema", "JSON schema"),
        ("supports-json-object", "JSON object"),
        ("supports-temperature", "Temperature"),
        ("supports-top-p", "top_p"),
        ("supports-top-k", "top_k"),
        ("supports-seed", "Seed"),
        ("supports-presence-penalty", "Presence penalty"),
        ("supports-frequency-penalty", "Frequency penalty"),
        ("supports-tool-use", "Tool use"),
        ("supports-agent-sessions", "Agent sessions"),
        ("supports-agent-tool-use", "Agent tool use"),
        ("supports-agent-turn-instructions", "Agent turn instructions"),
        ("supports-prompt-images", "Prompt images"),
        ("supports-prompt-documents", "Prompt documents"),
        ("supports-tool-result-images", "Tool result images"),
        ("supports-tool-result-documents", "Tool result documents"),
        ("supports-service-tiers", "Service tiers"),
    ];

    // Each level's name as the field stores it (kebab case) and its label.
    private static readonly (LlmReasoningLevel Level, string Name, string Label)[] Levels =
    [
        (LlmReasoningLevel.None, "none", "None (reasoning off)"),
        (LlmReasoningLevel.Minimal, "minimal", "Minimal"),
        (LlmReasoningLevel.Low, "low", "Low"),
        (LlmReasoningLevel.Medium, "medium", "Medium"),
        (LlmReasoningLevel.High, "high", "High"),
        (LlmReasoningLevel.ExtraHigh, "extra-high", "Extra high"),
        (LlmReasoningLevel.Maximum, "maximum", "Maximum"),
    ];

    private static readonly SetupSupport[] SupportChoices = [SetupSupport.Default, SetupSupport.Supported, SetupSupport.Unsupported];

    private readonly Func<SetupEditResult, Task> apply;
    private readonly Action<bool> shown;
    private readonly Border card = new() { Focusable = true };
    private readonly TextBlock title = SetupFieldInput.Text(string.Empty, "inference-settings-sheet-title");
    private readonly TextBlock status = SetupFieldInput.Text(string.Empty, "inference-settings-field-error");
    private readonly Button done;
    private readonly Dictionary<SetupModelValue, NumberEntry> numbers = [];
    private readonly Dictionary<string, ComboBox> switchBoxes = new(StringComparer.Ordinal);
    private readonly CheckBox useCatalogLevels = new() { Content = "Use the model's levels" };
    private readonly Dictionary<string, CheckBox> levelBoxes = new(StringComparer.Ordinal);
    private SetupModelTableField field;
    private string? modelId;
    private string displayName = string.Empty;
    private bool unavailable;
    private bool syncing;

    /// <summary>Creates the closed sheet.</summary>
    /// <param name="field">The table field whose rows the sheet edits.</param>
    /// <param name="apply">Reports an applied edit to the editor, which redraws the table.</param>
    /// <param name="shown">Told when the sheet opens or closes, so the table can make its own controls unreachable behind it.</param>
    internal ModelAdvancedSheet(SetupModelTableField field, Func<SetupEditResult, Task> apply, Action<bool> shown)
    {
        this.field = field;
        this.apply = apply;
        this.shown = shown;
        this.IsVisible = false;
        this.Classes.Add("inference-settings-sheet-scrim");
        this.done = InferenceSettingsEditor.Button("Done", "default", () =>
        {
            this.TryClose();
            return Task.CompletedTask;
        });
        this.card.Classes.Add("inference-settings-sheet");
        global::Avalonia.Automation.AutomationProperties.SetItemStatus(this.card, "modal");
        this.card.Child = this.BuildContent();
        this.card.KeyDown += (_, args) =>
        {
            if (args.Key != Key.Escape) return;
            args.Handled = true;
            this.TryClose();
        };
        this.Children.Add(this.card);
        // A press on the scrim, outside the card, asks to close like Escape.
        this.PointerPressed += (_, args) =>
        {
            if (!ReferenceEquals(args.Source, this)) return;
            args.Handled = true;
            this.TryClose();
        };
    }

    /// <summary>The id of the model the sheet shows, or null while it is closed.</summary>
    internal string? ModelId => this.modelId;

    /// <summary>Opens the sheet for <paramref name="id"/>, below <paramref name="top"/> pixels of the table so it sits at the row.</summary>
    internal void Open(string id, double top)
    {
        if (this.field.Rows.All(row => row.ModelId != id)) return;
        this.modelId = id;
        this.card.Margin = new global::Avalonia.Thickness(0, Math.Max(0, top), 0, 0);
        this.SetError(null);
        foreach (NumberEntry entry in this.numbers.Values) entry.Invalid = false;
        this.Show();
        this.IsVisible = true;
        this.shown(true);
        Dispatcher.UIThread.Post(() =>
        {
            this.card.Focus();
            this.card.BringIntoView();
        });
    }

    /// <summary>Redraws the sheet for the table's latest <paramref name="current"/> field, or closes it when its model has left the table.</summary>
    internal void Update(SetupModelTableField current, bool isUnavailable)
    {
        this.field = current;
        this.unavailable = isUnavailable;
        if (this.modelId is null) return;
        if (current.Rows.All(row => row.ModelId != this.modelId)) this.Close();
        else this.Show();
    }

    /// <summary>Closes the sheet without asking, as when its table leaves the editor.</summary>
    internal void Close()
    {
        if (this.modelId is null) return;
        this.modelId = null;
        this.IsVisible = false;
        this.shown(false);
    }

    // Closes unless a number still holds a value the field refused: the sheet then stays open with its message showing.
    private void TryClose()
    {
        if (this.numbers.Values.Any(entry => entry.Invalid)) return;
        this.Close();
    }

    private DockPanel BuildContent()
    {
        Button close = new() { Content = "✕" };
        close.Classes.Add("ghost");
        close.Click += (_, _) => this.TryClose();
        global::Avalonia.Automation.AutomationProperties.SetName(close, "Close");
        StackPanel heading = new() { Spacing = 4 };
        heading.Children.Add(this.title);
        heading.Children.Add(SetupFieldInput.Text("Values and switches this model carries. Each change applies to the connection's draft; Save keeps it.", "inference-settings-help"));
        DockPanel top = new() { LastChildFill = true };
        DockPanel.SetDock(close, Dock.Right);
        top.Children.Add(close);
        top.Children.Add(heading);

        StackPanel body = new() { Spacing = 16 };
        body.Children.Add(this.BuildNumbers());
        body.Children.Add(this.BuildSwitches());
        body.Children.Add(this.BuildLevels());
        body.Children.Add(this.status);

        this.done.HorizontalAlignment = HorizontalAlignment.Right;
        DockPanel layout = new() { LastChildFill = true };
        DockPanel.SetDock(top, Dock.Top);
        DockPanel.SetDock(this.done, Dock.Bottom);
        layout.Children.Add(top);
        layout.Children.Add(this.done);
        layout.Children.Add(new ScrollViewer
        {
            Content = body,
            MaxHeight = 460,
            Margin = new global::Avalonia.Thickness(0, 12),
            HorizontalScrollBarVisibility = global::Avalonia.Controls.Primitives.ScrollBarVisibility.Disabled,
        });
        return layout;
    }

    private StackPanel BuildNumbers()
    {
        StackPanel section = Section("Request values", "A request that sets none carries these. Leave a box empty to carry none.");
        Grid grid = Pairs();
        foreach ((SetupModelValue value, string label, bool whole) in Numbers)
        {
            NumberEntry entry = new(label);
            this.numbers[value] = entry;
            entry.Box.LostFocus += async (_, _) => await this.CommitAsync(value, whole);
            entry.Box.KeyDown += async (_, args) =>
            {
                if (args.Key != Key.Enter) return;
                args.Handled = true;
                await this.CommitAsync(value, whole);
            };
            AddPair(grid, label, entry.Panel);
        }
        section.Children.Add(grid);
        return section;
    }

    private StackPanel BuildSwitches()
    {
        StackPanel section = Section("Support", "Default follows what the provider reports. Supported or Unsupported overrides it for this model.");
        Grid grid = Pairs();
        foreach ((string name, string label) in Switches)
        {
            ComboBox box = new() { ItemsSource = SupportChoices, MinWidth = 160, HorizontalAlignment = HorizontalAlignment.Left };
            string switchName = name;
            box.SelectionChanged += async (_, _) =>
            {
                if (this.syncing || this.modelId is not { } id || box.SelectedItem is not SetupSupport picked) return;
                await this.ApplyAsync(this.field.SetSwitch(id, switchName, picked));
            };
            this.switchBoxes[name] = box;
            AddPair(grid, label, box);
        }
        section.Children.Add(grid);
        return section;
    }

    private StackPanel BuildLevels()
    {
        StackPanel section = Section("Reasoning levels", "With the model's levels unticked, only the ticked levels are offered; none ticked offers no level.");
        this.useCatalogLevels.IsCheckedChanged += async (_, _) =>
        {
            if (this.syncing || this.modelId is not { } id) return;
            await this.ApplyAsync(this.field.SetReasoningLevels(id, this.useCatalogLevels.IsChecked == true ? null : []));
        };
        section.Children.Add(this.useCatalogLevels);
        WrapPanel levels = new() { ItemSpacing = 12, LineSpacing = 4 };
        foreach ((LlmReasoningLevel _, string name, string label) in Levels)
        {
            CheckBox box = new() { Content = label };
            box.IsCheckedChanged += async (_, _) =>
            {
                if (this.syncing || this.modelId is not { } id) return;
                List<string> picked = [.. Levels.Where(level => this.levelBoxes[level.Name].IsChecked == true).Select(level => level.Name)];
                await this.ApplyAsync(this.field.SetReasoningLevels(id, picked));
            };
            this.levelBoxes[name] = box;
            levels.Children.Add(box);
        }
        section.Children.Add(levels);
        return section;
    }

    // Reads every control from the shown model's row. A number that holds typed or refused text keeps it.
    private void Show()
    {
        SetupModelRow? row = this.field.Rows.FirstOrDefault(item => item.ModelId == this.modelId);
        if (row is null) return;
        this.displayName = row.DisplayName;
        this.title.Text = "Advanced: " + row.DisplayName;
        global::Avalonia.Automation.AutomationProperties.SetName(this.card, "Advanced settings of " + row.DisplayName);
        this.syncing = true;
        try
        {
            foreach ((SetupModelValue value, string label, bool whole) in Numbers)
            {
                NumberEntry entry = this.numbers[value];
                string stored = row.Values.TryGetValue(value, out double? kept) && kept is { } number ? FormatNumber(number) : string.Empty;
                entry.Committed = stored;
                if (!entry.Invalid && !entry.Box.IsFocused) entry.Box.Text = stored;
                entry.Box.IsReadOnly = this.unavailable;
                global::Avalonia.Automation.AutomationProperties.SetName(entry.Box, this.displayName + " " + label);
            }
            foreach ((string name, string label) in Switches)
            {
                ComboBox box = this.switchBoxes[name];
                box.SelectedItem = row.Switches.TryGetValue(name, out SetupSupport support) ? support : SetupSupport.Default;
                box.IsEnabled = !this.unavailable;
                global::Avalonia.Automation.AutomationProperties.SetName(box, this.displayName + " " + label + " support");
            }
            bool catalog = row.ReasoningLevels is null;
            this.useCatalogLevels.IsChecked = catalog;
            this.useCatalogLevels.IsEnabled = !this.unavailable;
            global::Avalonia.Automation.AutomationProperties.SetName(this.useCatalogLevels, this.displayName + " use the model's levels");
            foreach ((LlmReasoningLevel _, string name, string label) in Levels)
            {
                CheckBox box = this.levelBoxes[name];
                box.IsChecked = row.ReasoningLevels?.Contains(name, StringComparer.OrdinalIgnoreCase) == true;
                box.IsEnabled = !this.unavailable && !catalog;
                global::Avalonia.Automation.AutomationProperties.SetName(box, this.displayName + " level " + label);
            }
            this.done.IsEnabled = true;
        }
        finally { this.syncing = false; }
    }

    // Applies a number box's text: empty keeps no value, otherwise the field validates the range and refuses with its message.
    private async Task CommitAsync(SetupModelValue name, bool whole)
    {
        if (this.syncing || this.unavailable || this.modelId is not { } id) return;
        NumberEntry entry = this.numbers[name];
        string text = (entry.Box.Text ?? string.Empty).Trim();
        if (!entry.Invalid && text == entry.Committed) return;
        double? value = null;
        if (text.Length > 0)
        {
            if (!TryParse(text, whole, out double parsed))
            {
                entry.Refuse(whole ? "Enter a whole number." : "Enter a number.");
                return;
            }
            value = parsed;
        }
        SetupEditResult result = this.field.SetValue(id, name, value);
        if (result.State != SetupEditState.Applied)
        {
            entry.Refuse(Message(result));
            return;
        }
        entry.Accept(text);
        await this.apply(result);
    }

    // An applied edit goes to the editor; a refused one shows its message and the controls return to the stored values.
    private async Task ApplyAsync(SetupEditResult result)
    {
        if (result.State == SetupEditState.Applied)
        {
            this.SetError(null);
            await this.apply(result);
            return;
        }
        this.SetError(Message(result));
        this.Show();
    }

    private void SetError(string? message)
    {
        this.status.Text = message ?? string.Empty;
        this.status.IsVisible = message is not null;
    }

    private static string Message(SetupEditResult result) =>
        result.Issues.Count > 0 ? result.Issues[0].Message : "The edit was not applied.";

    // A whole value must be written without a fraction; a decimal one accepts a sign and a point, never an exponent or a group separator.
    private static bool TryParse(string text, bool whole, out double value)
    {
        if (whole)
        {
            bool parsed = long.TryParse(text, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long integer);
            value = integer;
            return parsed;
        }
        return double.TryParse(text, NumberStyles.AllowLeadingSign | NumberStyles.AllowDecimalPoint, CultureInfo.InvariantCulture, out value)
            && double.IsFinite(value);
    }

    private static string FormatNumber(double value) => value.ToString("R", CultureInfo.InvariantCulture);

    private static StackPanel Section(string heading, string help)
    {
        StackPanel section = new() { Spacing = 8 };
        section.Children.Add(SetupFieldInput.Text(heading, "inference-settings-sheet-section"));
        section.Children.Add(SetupFieldInput.Text(help, "inference-settings-help"));
        return section;
    }

    private static Grid Pairs() => new()
    {
        ColumnSpacing = 12,
        RowSpacing = 6,
        ColumnDefinitions = [new ColumnDefinition(GridLength.Star), new ColumnDefinition(GridLength.Auto)],
    };

    private static void AddPair(Grid grid, string label, Control input)
    {
        int row = grid.RowDefinitions.Count;
        grid.RowDefinitions.Add(new RowDefinition(GridLength.Auto));
        TextBlock name = SetupFieldInput.Text(label);
        name.VerticalAlignment = VerticalAlignment.Center;
        Grid.SetRow(name, row);
        Grid.SetRow(input, row);
        Grid.SetColumn(input, 1);
        grid.Children.Add(name);
        grid.Children.Add(input);
    }

    // One number box with the message of a refused value under it.
    private sealed class NumberEntry
    {
        private readonly TextBlock error = SetupFieldInput.Text(string.Empty, "inference-settings-field-error");

        internal NumberEntry(string label)
        {
            this.Box = new TextBox { MinWidth = 160, PlaceholderText = "Not set" };
            global::Avalonia.Automation.AutomationProperties.SetName(this.Box, label);
            this.error.IsVisible = false;
            this.Panel = new StackPanel { Spacing = 2 };
            this.Panel.Children.Add(this.Box);
            this.Panel.Children.Add(this.error);
        }

        internal TextBox Box { get; }
        internal StackPanel Panel { get; }
        // The value the field holds, as text; an unchanged box applies nothing.
        internal string Committed { get; set; } = string.Empty;
        // True while the box holds text the field refused.
        internal bool Invalid { get; set; }

        internal void Refuse(string message)
        {
            this.Invalid = true;
            this.error.Text = message;
            this.error.IsVisible = true;
            this.Box.Classes.Set("invalid", true);
        }

        internal void Accept(string text)
        {
            this.Invalid = false;
            this.Committed = text;
            this.error.IsVisible = false;
            this.Box.Classes.Set("invalid", false);
        }
    }
}
