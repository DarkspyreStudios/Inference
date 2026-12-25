# Darkspyre.Inference.UI.Settings

Three packages at the synchronized family version, each with an exact Common NuGet dependency. None embeds Common,
Connect, Tensor or a UI framework's DLLs.

| Package | Holds |
| --- | --- |
| `Darkspyre.Inference.UI.Settings.Core` | UI-neutral pieces both editors share: `IInferenceSettingsInteractionHost`, `IInferenceSettingsPathPicker`, `SetupEditorState`, `SetupNumberEdit<T>`, `ModelSwitches`, `ModelSwitchReading`, `ModelSwitchState`, `SetupNotice`, `SetupNoticeLevel` and the editor's input state. Namespace `Darkspyre.Inference.UI.Settings`. |
| `Darkspyre.Inference.UI.Settings.Avalonia` | The Avalonia editor: `InferenceSettingsEditor`, `SetupInstallStatusCard`, `IAvaloniaSettingsInteractionHost` and the form layout's `SetupFormSlot`. Namespace `Darkspyre.Inference.UI.Settings.Avalonia`. |
| `Darkspyre.Inference.UI.Settings.Blazor` | The Blazor editor, drawn with Lumeo: the `InferenceSettingsEditor` component, its field, number input, models table, model Advanced panel, model pack card, install chip and status card components, and its `SetupFormSlot`. Namespace `Darkspyre.Inference.UI.Settings.Blazor`. |

A host references the editor for its UI framework, which brings Core with it.

Each editor shows a provider's `InferenceSettings` object through its `IInferenceSettingsManager`: the settings'
fields, validation, status and setup actions. The host chooses where to show the editor and owns its connection list,
persistence, credentials, consent, browser interaction, and long-running operation lifetime.

Among Inference products, the packages reference `Darkspyre.Inference.Common` only. The host composes Connect or
Tensor settings managers and passes the Common types to `InferenceSettingsEditor`. No provider selection or
connection listing is built into the libraries.

Capability support uses Common's `InferenceSupport`: `Unknown`, `Supported`, or `Unsupported`.
Unknown leaves an explicit attempt available; it does not claim qualification. Connect's capability
override choices distinguish Default (inherit) from Unknown, Enabled (Supported), and Disabled
(Unsupported). Ordinary binary settings remain checkboxes.

The host supplies `IInferenceSettingsInteractionHost` to authorize declared side effects, run provider actions through
`ExecuteAsync(manager, settings, action, progress, token)`, open the browser and show a folder. The Avalonia editor
takes `IAvaloniaSettingsInteractionHost`, which adds the window's clipboard and its layered sheet. An editor does not own the settings, the
manager, or any engine behind it. The Avalonia editor coalesces action progress before dispatching it to the UI and
shows the latest progress with the completed action result.

## Blazor editor

The Blazor editor shows the same regions, wording, options and states as the Avalonia editor, drawn with Lumeo
components and its own scoped CSS, which reads the Lumeo theme's colours. A change to what one editor shows or does is
made in both. The sections below describe both editors. It takes `Settings`, `Manager` and `Host` as parameters and
reports `CommitCompleted`, `StepChanged`, `StateChanged` and `Notice` as event callbacks:

```razor
<InferenceSettingsEditor Settings="settings" Manager="manager" Host="interactionHost"
                         CommitCompleted="OnCommitCompleted" StateChanged="OnStateChanged" />
```

`ShowSaveButton`, `ShowHeading`, `ShowActionEffects`, `ShowStepList`, `UseEditForm`, `FormSlots` and `Switches` are
parameters; `IntroContent`, `SupplementaryContent`, `MoreOptionsContent` and each slot's `Content` are render
fragments.

Three things follow from the browser. The Advanced panel opens in a Lumeo `Sheet` that the editor draws, because the
Blazor host contract has no layered surface of its own; the host's Lumeo setup supplies what a sheet needs. A refused
save brings the first field with an error into view by focusing it. The editor copies a device code
with the browser's `navigator.clipboard.writeText` and shows the result, `Sign-in code copied to clipboard.` or a
request to select and copy the code, under the code. A browser can refuse the automatic copy that no click started;
**Copy code** then copies it. `SetupNumberInput.razor` adapts Lumeo's NumberInput; `THIRD-PARTY-NOTICES.md` carries its
licence.

## Avalonia editor

The Avalonia editor carries its own styles, `InferenceSettingsStyles`. They read the host theme's brushes, so the
editor follows the host's light or dark theme.
```csharp
InferenceSettingsEditor editor = new(settings, manager, interactionHost);
editor.CommitCompleted += (_, result) => OnCommitCompleted(result);
dialog.Content = editor;
```

The host creates `manager` with the owning Connect or Tensor factory and a typed
`ISetupCommitTarget<TChanges>`, then calls the manager's `OpenAsync` for `settings`. Field edits stay
in `settings`. Only Save reaches the host. A Committed `CommitCompleted` result tells the host to close
the dialog and refresh its own list. Closing without Save discards the object. The editor exposes
`SaveAsync()` for a host-owned Save control; set `ShowSaveButton = false` when using that option.
When the manager implements `IInferenceSettingsStatusSource`, the editor listens to `StatusChanged`
while it is shown. After each refresh it renders the new status and reloads its choice fields, so
install chips follow the change.

A choice field whose `ChoiceSideEffects` is not `None` asks the host for consent before each load. Such a
list loads when the field appears, after a status refresh, after a setup action other than the model test,
and on Refresh choices or Search. A value typed into a choice box that takes manual entry is taken when
the person leaves the box or presses Enter, and the box's list closes. An edit in the field keeps its list. An edit to another field drops the list without loading it,
and the status line says to refresh. A field that becomes available after it appears, such as the Tensor
Revision and Variant lists, waits for Refresh choices.
A list that needs no consent reloads on every change.
While the model field's list loads it offers **Cancel loading**, which ends the load and reads "Loading cancelled.";
the value can still be typed.
The status line shows each applicable `SetupStatus` observation as a chip and is absent when none
applies: "Signed in", "Not signed in" or "Sign-in not checked", and the same for Configured,
Installed, Verified, Loaded and Ready. A stale observation reads as not checked; stored sign-in
configuration or a successful Save does not establish a fresh check. Action and save results read
as sentences, never as enum names.
A `SetupInstallStatusField` renders as a status card under the choice it follows: Installed in the
store, with the file count, size and licence and a **Show** button that calls the host's
`RevealFolderAsync` with the store folder; Not downloaded, with a Download button; Files missing,
naming the missing file, with Download again and Delete download; or Not supported, with the
status's `UnsupportedReason` as a line under the chip and the actions the status gives. A disabled
card action shows its reason beside it. The card's buttons run through the manager like any other
action, with the editor's progress and Cancel. Common's `SetupInstallActions.For` gives the card's
actions for each state: **Download (<size>)**; **Download again** and **Delete download**; or
**Delete download**, disabled with its reason while the item cannot be removed. The action ids are
`SetupInstallActions.Download` and `SetupInstallActions.Remove`. A host that shows a local install
outside the editor builds the public `SetupInstallStatusCard` from a `SetupInstallStatus` with those
actions, and handles the two ids in its `run` callback. A choice whose `SetupChoice.Install` is set shows a
chip for its `State`: "Installed", "Not downloaded" with its download size, or "Not supported".
An Installed chip uses the success style with a check mark, a Not downloaded chip the warning style
with a download arrow, and Files missing and Not supported chips the destructive style with no icon.
When every loaded choice of a field carries `Install`, the field shows the choices as model pack
cards in place of the list: name, download size and install chip ("Installed", "Not downloaded" or
"Not supported"), chosen on click. A `SetupChoiceField` with `ShowValue` false keeps its value but renders no selection, and no card shows as selected; the
status card shows the value instead. A choice's `Tags` show as chips beside its name, and its
description as a line under it.
`IntroContent` and `SupplementaryContent` accept optional host guidance without changing the
provider-owned fields or actions. `MoreOptionsContent` is host content drawn on the first step: at
the end of its advanced section titled "More options", or in a "More options" expander of its own
when the step has none.

## Step actions, the tool checklist and the model test

The tail under a step draws the actions the step names in `SetupStep.ActionIds`, in that order.
When no step of the settings names any action, every action shows on every step. The first of
several steps is the connection step: its instructions show under "About this connection", and its
troubleshooting text only when the person opens "Trouble signing in?".

A step that names a `CheckPrerequisites` action, in settings whose `Status.Installed` applies, shows
a checklist above its actions. The first item reads "✓ Installed: <executable>" once the check has
found the tool, "Not installed" when it has not, and "Not checked yet" while the observation is
unknown or stale; a missing tool's prerequisite shows as an interaction. A connection with a sign-in uses one shared
control in either editor. When it holds a sign-in, the control reads "✓ Signed in" and offers **Sign in again** and
**Sign out**. Otherwise it offers the provider's sign-in button. The signed-in state is the presence of the sign-out
action, not the last authentication check. A step with no sign-in action offers the prerequisite instructions with its
recheck instead. The tail leaves out the actions the shared control or checklist draws. The editor runs the check once
when such a step is first shown, and again after a sign-in completes.

The model test runs only when its button is pressed; choosing or typing a model runs nothing. A test reloads no
list that needs consent. A test result
shows "Test reply received in 1.4 s", the result's `Message`, and a **Test again** button.

## Editing an existing connection

A saved connection's settings object declares its edit layout as an `InferenceSettings.EditForm` beside the guided
steps. Set `UseEditForm` and the editor shows that form in place of the steps: one page, with no step list and no Back
and Next buttons. The form is blocks of groups; each block shows its title as a heading and its description, then each
group with its section title as a subheading and its fields, and an advanced group shows in the "Advanced" expander.
The same field inputs, pending-input checks, issues and save gate serve the form. Its redraw key is the block, group and
field ids, never the busy state, so typed input and focus survive a redraw and a running action leaves the fields alone.
Each block's actions show at the block's end and run as in the step layout.

The models block holds one `SetupModelTableField`: the connection's models as rows with a Default checkbox, the model,
an On toggle, Context limit and Thinking cap dropdowns and an Advanced… button, with Turn all on, Turn all off, Refresh
list and a filter. Rows are keyed by model id; a row's controls are created once and updated in place, and the row order
rebuilds only when the set of ids changes. The editor reads the model list once when the form opens, and the table asks
for a fresh one only on Refresh list. The dropdowns apply through `SetupModelTableField.SetValue`.

A **Model ID** box with **Use model**, or Enter, makes a typed ID the connection's default model through
`SetupModelTableField.SetDefault`, so a model the endpoint does not list can be chosen. The model shows as a row marked
as not listed. Text in the box that is not used yet is pending input and blocks Save. While a model list loads the
table offers **Cancel loading**, which ends both the load made when the form opens and a Refresh list; the table keeps
the list it last loaded. Cancelling a load cancels the manager's call, and the Connect LLM manager ends its provider
request.

Advanced… shows a plain `ModelAdvancedPanel` in a sheet titled "Advanced: <model>". In Avalonia the panel goes through
`IAvaloniaSettingsInteractionHost.ShowSheetAsync(source, title, content, token)`: the host owns the layered surface (a
Sheet in the app), its scrolling and every way to close it, the editor draws no overlay of its own, and the call returns
when the person closes the sheet. The panel holds the six kept request values (temperature, top_p, top_k, presence and frequency penalty,
maximum output tokens) as number boxes, the support switches as Default, Supported or Unsupported dropdowns, and the
reasoning levels as checkboxes with "Use the model's levels". A row whose `Switches` are empty offers no capability
controls, so its panel shows only the number cells; a null `ReasoningLevels` still means the catalog's levels. Every edit applies to the draft as it is made, through
`SetValue`, `SetSwitch` or `SetReasoningLevels`, and the result goes to the editor like a dropdown's, so the unsaved-change
state follows it. A number applies on each change when it parses; an empty box keeps no value. A value the field refuses,
or text that is no number, shows its message and stays in the table, not in the sheet. The same holds for a refused
context-limit or thinking-cap dropdown, support switch, level set or Default choice: the table keeps the refusal per
model and cell, and its control keeps showing the stored value (a dropdown shows it as its placeholder with nothing
selected, so choosing the stored value is a selection change; a click on the stored default accepts it again), with the
message shown when the sheet opens again. Every held cell is reported as pending input on the models field's one entry
in the editor's input state, with each cell's own issue. Save stays unavailable while any cell is held, and the row's
Advanced button is marked. Only an accepted edit of a cell removes it: a valid value, the stored choice or another valid
one, or an emptied box; every other held cell stays. An accepted Default clears every refused Default, since they are one
choice. A model that leaves the field while it holds
a cell stays as an unlisted row, from its last values, so its sheet can reopen with the retained choices and messages. The
row goes once no cell is held and its sheet is closed, or when the field lists the model again. The input state also
covers the fields of the edit form, not only the steps'. Unticking "Use the model's levels" stores an empty set, so the
model offers no level until one is ticked. The panel redraws from each table redraw, and its controls become unavailable
while the table is, or when the table shows no row for the model.

The form layout adds four members to the editor:

- `FormSlots` places host content in a group, at its start or end, as a `SetupFormSlot(GroupId, AtStart, Content)`.
- `Switches` supplies the On column as a `ModelSwitches(Read, Set)`; `Read` answers each model's
  `ModelSwitchReading(ConnectionOn, Models)` with each model's `ModelSwitchState(On, Effective)`. `Set` applies a toggle; null `Switches` hides the column. When the connection is off, its model switches and bulk actions are unavailable.
- `Notice` raises a `SetupNotice(Title, Message, Level)` for a passing action result or a switch message, for the host
  to show as a toast.
- `SupplementaryContent` shows below the form, as it shows below the step now.

`MoreOptionsContent`, `IntroContent` and the step members keep their meaning for the step layout, which adding a
connection and the engine entry still use. The host frames the form with the connection's name and saves through
`SaveAsync`; `CommitCompleted` reports the result, and a refused save marks each issue's field and brings the first
field with an error into view. `State` and `StateChanged` report the editor's `SetupEditorState`, so the host enables
its Save from `CanSave` and asks before discarding unsaved changes.

## Showing a folder

`IInferenceSettingsInteractionHost.RevealFolderAsync(folder, token)` shows a folder in the platform's
file manager. The install card's **Show** button calls it with the model store folder; an exception
shows its message as the action result. Every host call the editor makes reports a failure the same
way: a failed authorization, action run or browser open is a Failed action result whose issue names
what failed and the exception's type and message, and a failed path pick or choice query shows the
same on its field.

## Optional native path selection

An interaction host may also implement `IInferenceSettingsPathPicker.SelectPathAsync`. Text fields
with a `SetupPathSelectionKind.File` or `.Folder` hint, plus executable fields, then offer Browse.
Return an absolute path or null for cancellation. The host owns the native dialog and access grants;
manual entry remains available when no picker is supplied. A completion that arrives after a later
edit cannot overwrite that edit. This capability is included starting with 11.4.0-rc.1.
An empty executable input shows the field's default as a placeholder. Rendering this hint does not
change the field value or apply an edit.

## Host-framed presentation

A host that frames the editor with its own title sets `ShowHeading = false`; the editor then omits
its provider name and description. A host that treats the person's click as consent for declared
side effects sets `ShowActionEffects = false` to omit the effect labels beside each action. Both
default to `true`.

When the settings have several steps, the step list names and marks the current step (class `current`),
and the step's own title is not repeated; single-step settings keep their title. A host that draws its
own step strip sets `ShowStepList = false`: the list is hidden, each step shows its title, and Back and
Next stay. `CurrentStepIndex` is the shown step, and `StepChanged` reports each move to another step. A device
authorization copies its user code to the clipboard the first time the code is shown, once per code, and shows a
**Copy code** button that copies it again. In the Avalonia editor both go through
`IAvaloniaSettingsInteractionHost.CopyToClipboardAsync(source, text)`, which writes the clipboard and tells
the person the result with the host's transient notice; each button passes itself as `source` and the automatic copy
passes the editor. The code itself selects in one click. Device and browser sign-in panels also show the sign-in page's address as selectable
text with a **Copy link** button, so a person can finish in any browser when the host's browser does not open; the
Avalonia editor copies the address through `CopyToClipboardAsync`, and the Blazor editor
shows the same text under the panel. A searchable choice list shows its separate
provider-search box only while the loaded list is incomplete or a search is active; otherwise the
auto-complete box filters the loaded choices. A choice whose value differs from its display name shows the
value on a second line, and the filter matches either one.

## Editor state and Save

Subscribe to `StateChanged` for a safe `SetupEditorState` (also available as `editor.State`).
`HasUnsavedChanges` combines unsaved settings changes with locally invalid/unapplied input and an
uncertain save. Use this signal for host-owned discard confirmation. `HasPendingInput` and
`HasInputErrors` explain local blockers. `CanSave` is true when every required field has a value, any
required sign-in has succeeded, no action or save is running, and no local input is invalid.
`CommitOutcomeUncertain` requires host readback, not an automatic save retry.

```csharp
InferenceSettingsEditor editor = new(settings, manager, interactionHost) { ShowSaveButton = false };
editor.StateChanged += (_, state) => saveButton.IsEnabled = state.CanSave;
editor.CommitCompleted += (_, result) => OnCommitCompleted(result);
```

The host may enable its Save control from `state.CanSave` and invoke `editor.SaveAsync()`.
That method and the built-in Save share the same validation gate. Invalid URL/number text and
unapplied secret text cannot silently save a previous valid value. Back preserves pending input;
replacing the settings clears it. The host must ask about discarding edits before replacing the
settings. Saved settings are not saved again; open the entry again for a subsequent edit.

Bounded choices use a combo box without search or refresh controls. Choice capabilities opt into discovery
controls. Numeric fields use UI.Settings-owned exact `long`/`decimal` parsing and stepping
(`SetupNumberInput<T>`). Invalid or out-of-range typed text is preserved and blocks Save; only explicit
stepping clamps to bounds. A text box reports text the editor sets during a redraw; the inputs treat only
text that differs from the shown value as an edit.
