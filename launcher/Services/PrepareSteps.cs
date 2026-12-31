namespace GoldWolf.Services;

/// The stages of `precompile --used-only`, in the engine's order. Each counts from zero.
public static class PrepareSteps
{
    private static readonly string[] Order = ["translate", "used", "compute", "graphics"];

    public static int Count => Order.Length;

    /// From 1; null for a stage that is none of them.
    public static int? NumberOf(string stage)
    {
        int at = Array.IndexOf(Order, stage.ToLowerInvariant());
        return at < 0 ? null : at + 1;
    }
}
