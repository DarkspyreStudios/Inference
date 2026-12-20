using Darkspyre.Inference.Common.Setup;

namespace Darkspyre.Inference.Connect.LLM.Providers;

internal static class ClaudeDefinition
{
    public static LlmProviderDefinition Value { get; } = new()
    {
        Id = "claude-subscription",
        DisplayName = "Claude Subscription",
        Description = "Use a Claude subscription through the separately authenticated official Claude CLI.",
        Transport = LlmTransport.AnthropicClaudeCli,
        DefaultEndpoint = "claude",
        DisplayOrder = 30,
        Icon = SetupIcons.FromResource(typeof(ClaudeDefinition).Assembly, "Icons/claude.svg"),
        Group = SetupProviderGroup.Subscription,
        HomeFolder = ".claude",
        EndpointKind = LlmProviderEndpointKind.Executable,
        AuthenticationCheck = LlmProviderAuthenticationCheck.ExternalTool,
        SignIn = new("sign-in-claude", "Sign in to a Claude account", LlmProviderSignInFlow.BrowserCode) { IsRequired = true },
        SetupSteps =
        [
            new SetupStep
            {
                Id = "verify-claude-cli",
                Title = "Sign in to a Claude account",
                Instructions = "Install the official Claude CLI and make sure claude is on PATH. Then press Sign in to a Claude account. This connection signs in with its own Claude account; the computer's own Claude login, in a Terminal or anywhere else, is not used.",
                CompletionRequirement = "The connection holds a Claude account's sign-in, and the CLI check passes with it.",
                Troubleshooting = "If calls fail because the connection needs signing in, press Sign in again in this connection's settings."
            },
            ProviderDefinitions.SelectModel
        ]
    };
}
