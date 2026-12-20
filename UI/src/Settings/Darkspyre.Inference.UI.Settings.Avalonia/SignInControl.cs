using Avalonia.Controls;
using Avalonia.Layout;
using Darkspyre.Inference.Common.Setup;

namespace Darkspyre.Inference.UI.Settings.Avalonia;

/// <summary>Shows the connection's sign-in actions and whether it holds a sign-in.</summary>
internal static class SignInControl
{
    internal static Control Create(SetupActionDescriptor signIn, SetupActionDescriptor? signOut, bool busy,
        Func<SetupActionDescriptor, Task> run)
    {
        StackPanel view = new() { Spacing = 8 };
        if (signOut is not null)
        {
            view.Children.Add(SetupFieldInput.Text("✓ Signed in", "inference-settings-checklist-item"));
            Button again = InferenceSettingsEditor.Button("Sign in again", "outline", () => run(signIn));
            again.IsEnabled = !busy && signIn.IsEnabled;
            again.HorizontalAlignment = HorizontalAlignment.Left;
            view.Children.Add(again);
            Button outButton = InferenceSettingsEditor.Button("Sign out", "outline", () => run(signOut));
            outButton.IsEnabled = !busy;
            outButton.HorizontalAlignment = HorizontalAlignment.Left;
            view.Children.Add(outButton);
        }
        else
        {
            Button button = InferenceSettingsEditor.Button(signIn.DisplayName, "primary", () => run(signIn));
            button.IsEnabled = !busy && signIn.IsEnabled;
            button.HorizontalAlignment = HorizontalAlignment.Left;
            view.Children.Add(button);
        }
        return view;
    }
}
