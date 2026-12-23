using System.Globalization;
using Avalonia.Controls;
using Avalonia.Layout;
using Darkspyre.Inference.Common.LLM;
using Darkspyre.Inference.Common.Setup;

namespace Darkspyre.Inference.UI.Settings.Avalonia;

/// <summary>
/// The content of one model row's Advanced sheet: the six kept request values as number boxes, the support switches as
/// Default, Supported or Unsupported dropdowns and the reasoning levels as checkboxes with "Use the model's levels".
/// A row whose Switches are empty offers no capability controls: its panel shows only the number cells.
/// The control is plain content; the host's layered surface (<see cref="IAvaloniaSettingsInteractionHost.ShowSheetAsync"/>)
/// supplies the title, scrolling and every way to close it. Every edit is applied to the field as it is made, like the row's
/// own dropdowns, so the editor's unsaved-change state follows it. A number applies on each change when it parses; a value
/// the field refuses, or text that is no number, shows its message under the box; the table keeps that text per cell,
/// reports it to the editor as pending input, and returns it when a new panel opens. The panel redraws from each redraw of the table and
/// makes every control unavailable while the table is, or when its row has left the table.
/// </summary>
internal sealed class ModelAdvancedPanel : UserControl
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
        ("supports-image-generation-tool", "Image generation tool"),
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

    private readonly ModelTableView owner;
    private readonly StackPanel switchesSection;
    private readonly StackPanel levelsSection;
    private readonly TextBlock status = SetupFieldInput.Text(string.Empty, "inference-settings-field-error");
    private readonly Dictionary<SetupModelValue, NumberEntry> numbers = [];
    private readonly Dictionary<string, ComboBox> switchBoxes = new(StringComparer.Ordinal);
    private readonly CheckBox useCatalogLevels = new() { Content = "Use the model's levels" };
    private readonly Dictionary<string, CheckBox> levelBoxes = new(StringComparer.Ordinal);
    private SetupModelTableField field;
    private readonly string modelId;
    private string displayName = string.Empty;
    private bool unavailable;
    private bool syncing;

    /// <summary>Creates the panel for <paramref name="modelId"/> and shows its row.</summary>
    /// <param name="field">The table field whose row the panel edits.</param>
    /// <param name="modelId">The model the panel shows.</param>
    /// <param name="isUnavailable">True makes every control unavailable.</param>
    /// <param name="owner">The table, which keeps every cell the field refused while the sheet is closed and reports each edit to the editor.</param>
    internal ModelAdvancedPanel(SetupModelTableField field, string modelId, bool isUnavailable, ModelTableView owner)
    {
        this.field = field;
        this.modelId = modelId;
        this.unavailable = isUnavailable;
        this.owner = owner;
        StackPanel body = new() { Spacing = 16, MinWidth = 320 };
        body.Children.Add(SetupFieldInput.Text("Each change applies to the connection's draft; Save keeps it.", "inference-settings-help"));
        body.Children.Add(this.BuildNumbers());
        this.switchesSection = this.BuildSwitches();
        this.levelsSection = this.BuildLevels();
        body.Children.Add(this.switchesSection);
        body.Children.Add(this.levelsSection);
        body.Children.Add(this.status);
        this.status.IsVisible = false;
        this.Content = body;
        this.Show();
    }

    /// <summary>The model the panel shows.</summary>
    internal string ModelId => this.modelId;

    /// <summary>Redraws the panel for the table's latest <paramref name="current"/> field; <paramref name="isUnavailable"/> makes every control unavailable.</summary>
    internal void Update(SetupModelTableField current, bool isUnavailable)
    {
        this.field = current;
        this.unavailable = isUnavailable;
        this.Show();
    }

    private StackPanel BuildNumbers()
    {
        StackPanel section = Section("Request values", "A request that sets none carries these. Leave a box empty to carry none.");
        Grid grid = Pairs();
        foreach ((SetupModelValue value, string label, bool whole) in Numbers)
        {
            NumberEntry entry = new(label);
            this.numbers[value] = entry;
            entry.Box.TextChanged += async (_, _) => await this.CommitAsync(value, whole);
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
                if (this.syncing || this.unavailable || box.SelectedItem is not SetupSupport picked) return;
                await this.owner.EditCellAsync(this.modelId, ModelTableView.SwitchKey(switchName), string.Empty,
                    this.displayName + " " + label + " support", this.field.SetSwitch(this.modelId, switchName, picked));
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
            if (this.syncing || this.unavailable) return;
            await this.EditLevelsAsync(this.useCatalogLevels.IsChecked == true ? null : []);
        };
        section.Children.Add(this.useCatalogLevels);
        WrapPanel levels = new() { ItemSpacing = 12, LineSpacing = 4 };
        foreach ((LlmReasoningLevel _, string name, string label) in Levels)
        {
            CheckBox box = new() { Content = label };
            box.IsCheckedChanged += async (_, _) =>
            {
                if (this.syncing || this.unavailable) return;
                List<string> picked = [.. Levels.Where(level => this.levelBoxes[level.Name].IsChecked == true).Select(level => level.Name)];
                await this.EditLevelsAsync(picked);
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
        SetupModelRow? row = this.owner.RowFor(this.modelId);
        // A row the table no longer shows keeps the last values on screen, unavailable.
        List<string> messages = [];
        ((Control)this.Content!).IsEnabled = row is not null;
        if (row is null) return;
        // A row with no switches offers no capability controls, so neither the switches nor the reasoning levels show.
        // A null ReasoningLevels still means the catalog's levels; it never decides what is offered.
        bool offersCapabilities = row.Switches.Count > 0;
        this.switchesSection.IsVisible = offersCapabilities;
        this.levelsSection.IsVisible = offersCapabilities;
        this.displayName = row.DisplayName;
        global::Avalonia.Automation.AutomationProperties.SetName(this, "Advanced settings of " + row.DisplayName);
        this.syncing = true;
        try
        {
            foreach ((SetupModelValue value, string label, bool whole) in Numbers)
            {
                NumberEntry entry = this.numbers[value];
                string stored = row.Values.TryGetValue(value, out double? kept) && kept is { } number ? FormatNumber(number) : string.Empty;
                entry.Committed = stored;
                // Text the table holds from an earlier refused edit comes back, with its message; otherwise the stored value shows.
                if (this.owner.PendingFor(this.modelId, ModelTableView.CellKey(value)) is { } held)
                {
                    if (entry.Box.Text != held.Text) entry.Box.Text = held.Text;
                    entry.Refuse(held.Message);
                }
                else
                {
                    if (entry.Invalid) entry.Accept(stored);
                    if (!entry.Box.IsFocused) entry.Box.Text = stored;
                }
                entry.Box.IsReadOnly = this.unavailable;
                global::Avalonia.Automation.AutomationProperties.SetName(entry.Box, this.displayName + " " + label);
            }
            foreach ((string name, string label) in Switches)
            {
                ComboBox box = this.switchBoxes[name];
                // A refused choice shows the stored value as the placeholder, with nothing selected and the message in the status,
                // so choosing the stored value or another is a selection change that clears it.
                SetupSupport stored = row.Switches.TryGetValue(name, out SetupSupport support) ? support : SetupSupport.Default;
                if (this.owner.PendingFor(this.modelId, ModelTableView.SwitchKey(name)) is { } refusedSwitch)
                {
                    box.SelectedItem = null;
                    box.PlaceholderText = stored.ToString();
                    messages.Add(label + ": " + refusedSwitch.Message);
                }
                else
                {
                    box.PlaceholderText = null;
                    box.SelectedItem = stored;
                }
                box.IsEnabled = !this.unavailable;
                global::Avalonia.Automation.AutomationProperties.SetName(box, this.displayName + " " + label + " support");
            }
            ModelTableView.PendingCell? refusedLevels = this.owner.PendingFor(this.modelId, ModelTableView.LevelsKey);
            IReadOnlyList<string>? shownLevels = row.ReasoningLevels;
            if (refusedLevels is not null) messages.Add("Reasoning levels: " + refusedLevels.Message);
            bool catalog = shownLevels is null;
            this.useCatalogLevels.IsChecked = catalog;
            this.useCatalogLevels.IsEnabled = !this.unavailable;
            global::Avalonia.Automation.AutomationProperties.SetName(this.useCatalogLevels, this.displayName + " use the model's levels");
            foreach ((LlmReasoningLevel _, string name, string label) in Levels)
            {
                CheckBox box = this.levelBoxes[name];
                box.IsChecked = shownLevels?.Contains(name, StringComparer.OrdinalIgnoreCase) == true;
                box.IsEnabled = !this.unavailable && !catalog;
                global::Avalonia.Automation.AutomationProperties.SetName(box, this.displayName + " level " + label);
            }
        }
        finally { this.syncing = false; }
        this.SetError(messages.Count == 0 ? null : string.Join("\n", messages));
    }

    // Sends the levels to the field; the table keeps a refused set, and the boxes keep showing the stored levels with the message.
    private async Task EditLevelsAsync(IReadOnlyList<string>? levels) =>
        await this.owner.EditCellAsync(this.modelId, ModelTableView.LevelsKey, string.Empty, this.displayName + " reasoning levels",
            this.field.SetReasoningLevels(this.modelId, levels));

    // Applies a number box's text: empty keeps no value, otherwise the field validates the range. A refusal, and text that is
    // no number, show their message under the box and reach the editor as a refused edit.
    private async Task CommitAsync(SetupModelValue name, bool whole)
    {
        if (this.syncing || this.unavailable) return;
        NumberEntry entry = this.numbers[name];
        string text = (entry.Box.Text ?? string.Empty).Trim();
        if (!entry.Invalid && text == entry.Committed) return;
        double? value = null;
        if (text.Length > 0)
        {
            if (!TryParse(text, whole, out double parsed))
            {
                string message = whole ? "Enter a whole number." : "Enter a number.";
                entry.Refuse(message);
                await this.owner.EditCellAsync(this.modelId, ModelTableView.CellKey(name), text, this.Subject(name),
                    new SetupEditResult(SetupEditState.Invalid, [new SetupIssue("input-invalid", message, this.field.Description.Id)]));
                return;
            }
            value = parsed;
        }
        SetupEditResult result = this.field.SetValue(this.modelId, name, value);
        if (result.State != SetupEditState.Applied) entry.Refuse(Message(result));
        else entry.Accept(text);
        await this.owner.EditCellAsync(this.modelId, ModelTableView.CellKey(name), text, this.Subject(name), result);
    }

    // The model and cell an issue names, as the editor shows it.
    private string Subject(SetupModelValue name) =>
        this.displayName + " " + Numbers.First(number => number.Value == name).Label;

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
