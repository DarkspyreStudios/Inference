namespace Darkspyre.Inference.Connect.LLM;

/// <summary>Whether a model offers an elevated security-access level, and whether this account may use it.</summary>
/// <param name="Name">The provider's name for the level, shown to the person.</param>
/// <param name="State">Whether the account may use it on this model.</param>
/// <param name="Required">True when choosing the model chooses this level.</param>
/// <param name="EnrollmentUrl">Where the person enrolls, or null when the provider names none.</param>
public sealed record LlmSecurityAccess(string Name, LlmSecurityAccessState State, bool Required, string? EnrollmentUrl);

/// <summary>The account's standing for a model's security-access level.</summary>
public enum LlmSecurityAccessState
{
    /// <summary>The account may turn it on for this model.</summary>
    Available,
    /// <summary>The account must enroll first.</summary>
    EnrollmentRequired,
    /// <summary>The account is enrolled, and this model does not offer it.</summary>
    UnavailableForModel,
    /// <summary>No model on this connection offers it to this account.</summary>
    NotOffered,
}
