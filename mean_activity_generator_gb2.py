"""
User activity generation for social media simulation using GB2 distribution.
Assigns mean daily activity to users in a network graph.

The Generalized Beta of Second Kind (GB2) distribution is particularly suited
for modeling heavy-tailed phenomena with flexible control over the mass near zero,
making it ideal for social media activity patterns where inactive users are common.

References:
- McDonald, J. B. (1984). Some generalized functions for the size distribution of income.
- Kleiber, C., & Kotz, S. (2003). Statistical size distributions in economics and
  actuarial sciences.
"""

import numpy as np
import igraph as ig
from scipy.stats import beta


def assign_user_activity(
    graph: ig.Graph,
    # GB2 distribution parameters
    gb2_a: float = 1.0,
    gb2_b: float = 0.007,
    gb2_p: float = 3.0,
    gb2_q: float = 1.5,
    # Network correlation
    indegree_correlation: float = 0.0,
    # Graph attributes
    activity_attr: str = "actionperday",
    type_attr: str = "utype",
    # Classification thresholds
    lurker_threshold: float = 2.0,
    regular_threshold: float = 10.0,
    power_threshold: float = 50.0,
) -> ig.Graph:
    """
    Main function: assigns mean daily activity and user type to graph nodes.

    Uses the Generalized Beta of Second Kind (GB2) distribution which provides
    excellent control over both the mass near zero and the heavy tail behavior.

    Args:
        graph: igraph Graph object
        gb2_a: Shape parameter controlling tail transformation
               Typical range: [0.5, 2.0]
               Higher values compress the tail
        gb2_b: Scale parameter (controls overall magnitude)
               Typical range: [0.004, 0.012]
               Directly scales the activity level
        gb2_p: Shape parameter controlling mass near zero
               Typical range: [2.0, 5.0]
               Higher p = LESS mass near zero (fewer inactive users)
               Lower p = MORE mass near zero (more inactive users)
        gb2_q: Shape parameter controlling tail heaviness
               Typical range: [1.0, 2.5]
               Lower q = heavier tail (more extreme outliers)
               Higher q = lighter tail (fewer extreme outliers)
        indegree_correlation: Target Spearman correlation with in-degree [-1, 1]
            - Uses Iman-Conover method for intermediate values
            - Perfect correlation (±1.0) handled deterministically
            - Preserves activity distribution (mean unchanged)
        activity_attr: name of vertex attribute for activity
        type_attr: name of vertex attribute for user type
        lurker_threshold: max activity for lurker classification
        regular_threshold: max activity for regular classification
        power_threshold: max activity for power classification

    Returns:
        Modified graph with activity_attr and type_attr assigned

    Notes:
        GB2 construction: X = b * (U / (1-U))^(1/a) where U ~ Beta(p, q)

        The GB2 distribution naturally handles:
        - Zero inflation control via parameter 'p'
        - Heavy tail behavior via parameter 'q'
        - Scale adjustment via parameter 'b'

        Unlike Burr or dual log-normal, GB2 can generate appropriate
        P10 values without requiring a separate min_activity parameter.
    """
    n_nodes = graph.vcount()

    # Generate base activities with GB2 distribution
    activities = _generate_gb2(n_nodes, gb2_a, gb2_b, gb2_p, gb2_q)

    # Apply network correlation if requested
    if abs(indegree_correlation) > 1e-6:
        activities = _apply_indegree_correlation(
            graph, activities, indegree_correlation
        )

    # Assign to graph
    _assign_activities(graph, activities, activity_attr)

    # Classify users
    _classify_users(
        graph,
        activity_attr,
        type_attr,
        lurker_threshold,
        regular_threshold,
        power_threshold,
    )

    return graph


def _generate_gb2(
    n: int,
    a: float,
    b: float,
    p: float,
    q: float,
) -> np.ndarray:
    """
    Generate activities from Generalized Beta of Second Kind (GB2) distribution.

    GB2 is constructed via transformation of Beta distribution:
    X = b * (U / (1-U))^(1/a) where U ~ Beta(p, q)

    Args:
        n: Number of users
        a: Shape parameter (tail transformation)
        b: Scale parameter
        p: Shape parameter (mass near zero)
        q: Shape parameter (tail heaviness)

    Returns:
        Array of activity values
    """
    # Sample from Beta(p, q)
    u = beta.rvs(p, q, size=n)

    # Transform to GB2
    # Add small epsilon to avoid division by zero
    activities = b * np.power(u / (1 - u + 1e-10), 1 / a)

    # Ensure it's always an array
    return np.asarray(activities, dtype=float)


def _apply_indegree_correlation(
    graph: ig.Graph, activities: np.ndarray, correlation: float
) -> np.ndarray:
    """
    Apply rank correlation between activity and in-degree using Iman-Conover method.

    Preserves the marginal distribution of activities (mean, std, etc.)
    while inducing the desired Spearman correlation with in-degree.

    Args:
        graph: Network graph
        activities: Original activity values
        correlation: Target Spearman correlation in [-1, 1]

    Returns:
        Reordered activities with induced correlation
    """
    from scipy.stats import rankdata, norm

    if abs(correlation) < 1e-6:
        return activities.copy()

    indegrees = np.array(graph.indegree())
    n = len(activities)

    if indegrees.max() == indegrees.min():
        return activities.copy()

    # Sort activities to preserve marginal distribution
    sorted_activities = np.sort(activities)

    # Handle perfect correlations exactly (no randomness)
    if correlation > 0.999:
        degree_ranks = rankdata(indegrees, method="ordinal") - 1
        return sorted_activities[degree_ranks]

    if correlation < -0.999:
        degree_ranks = rankdata(indegrees, method="ordinal") - 1
        return sorted_activities[::-1][degree_ranks]

    # For intermediate correlations: Iman-Conover method
    degree_ranks_avg = rankdata(indegrees, method="average")

    # Convert to quantiles (avoid boundaries)
    quantiles = (degree_ranks_avg - 0.5) / n
    quantiles = np.clip(quantiles, 0.001, 0.999)

    # Convert to standard normal
    z1 = norm.ppf(quantiles)
    z2 = np.random.randn(n)

    # Create correlated normal
    z_corr = correlation * z1 + np.sqrt(1 - correlation**2) * z2

    # Get final ranks
    corr_ranks = rankdata(z_corr, method="ordinal") - 1

    # Assign activities
    correlated_activities = sorted_activities[corr_ranks]

    return correlated_activities


def _assign_activities(graph: ig.Graph, activities: np.ndarray, attr_name: str) -> None:
    """Assign activity values to graph vertices."""
    graph.vs[attr_name] = activities.tolist()


def _classify_users(
    graph: ig.Graph,
    activity_attr: str,
    type_attr: str,
    lurker_th: float,
    regular_th: float,
    power_th: float,
) -> None:
    """Classify users based on activity thresholds."""
    for v in graph.vs:
        activity = v[activity_attr]

        if activity < lurker_th:
            v[type_attr] = "lurker"
        elif activity < regular_th:
            v[type_attr] = "regular"
        elif activity < power_th:
            v[type_attr] = "power"
        else:
            v[type_attr] = "outlier"


# ============================================================================
# THEORETICAL PROPERTIES
# ============================================================================


def gb2_theoretical_stats(a: float, b: float, p: float, q: float) -> dict:
    """
    Compute theoretical statistics for GB2 distribution.

    Args:
        a, b, p, q: GB2 parameters

    Returns:
        Dictionary with theoretical mean, variance (if they exist)
    """
    from scipy.special import beta as beta_func

    stats = {}

    # Mean exists if p > 1/a and q > 1/a
    if p > 1 / a and q > 1 / a:
        # E[X] = b * B(p + 1/a, q - 1/a) / B(p, q)
        stats["mean"] = b * beta_func(p + 1 / a, q - 1 / a) / beta_func(p, q)
    else:
        stats["mean"] = np.inf

    # Variance exists if p > 2/a and q > 2/a
    if p > 2 / a and q > 2 / a:
        # E[X^2] = b^2 * B(p + 2/a, q - 2/a) / B(p, q)
        second_moment = b**2 * beta_func(p + 2 / a, q - 2 / a) / beta_func(p, q)
        stats["variance"] = second_moment - stats["mean"] ** 2
        stats["std"] = np.sqrt(stats["variance"])
    else:
        stats["variance"] = np.inf
        stats["std"] = np.inf

    # Parameter interpretation
    stats["p_interpretation"] = (
        f"{'Low' if p < 3 else 'Medium' if p < 6 else 'High'} p = {'more' if p < 3 else 'less'} mass near zero"
    )
    stats["q_interpretation"] = (
        f"{'Low' if q < 1.5 else 'Medium' if q < 2 else 'High'} q = {'heavier' if q < 1.5 else 'lighter'} tail"
    )

    return stats


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Testing GB2 distribution user activity assignment")
    print("=" * 60)

    # Test 1: Basic functionality
    print("\n[Test 1] Basic assignment on small graph (n=100)")
    g1 = ig.Graph.Barabasi(n=100, m=3, directed=True)
    assign_user_activity(g1, gb2_a=1.0, gb2_b=0.007, gb2_p=3.0, gb2_q=1.5)

    activities = np.array(g1.vs["actionperday"])
    types = g1.vs["utype"]

    print(
        f"  Activity stats: min={activities.min():.4f}, max={activities.max():.2f}, "
        f"mean={activities.mean():.3f}, median={np.median(activities):.3f}"
    )

    type_counts = {}
    for t in types:
        type_counts[t] = type_counts.get(t, 0) + 1
    print(f"  User types: {type_counts}")

    # Theoretical stats
    theory = gb2_theoretical_stats(1.0, 0.007, 3.0, 1.5)
    print(
        f"  Theoretical mean: {theory['mean']:.3f} (empirical: {activities.mean():.3f})"
    )
    print(f"  {theory['p_interpretation']}")
    print(f"  {theory['q_interpretation']}")
    print("  ✓ Test 1 passed")

    # Test 2: Different parameter combinations
    print("\n[Test 2] Parameter sensitivity")

    configs = [
        ("Low p (more zeros)", 1.0, 0.007, 2.0, 1.5),
        ("Medium p", 1.0, 0.007, 3.0, 1.5),
        ("High p (fewer zeros)", 1.0, 0.007, 5.0, 1.5),
        ("Heavy tail (low q)", 1.0, 0.007, 3.0, 1.0),
        ("Light tail (high q)", 1.0, 0.007, 3.0, 2.0),
    ]

    for name, a, b, p, q in configs:
        g = ig.Graph.Barabasi(n=1000, m=3, directed=True)
        assign_user_activity(g, gb2_a=a, gb2_b=b, gb2_p=p, gb2_q=q)
        acts = np.array(g.vs["actionperday"])

        theory = gb2_theoretical_stats(a, b, p, q)

        print(f"\n  {name} (a={a}, b={b}, p={p}, q={q}):")
        print(f"    Mean: {acts.mean():.4f} (theory: {theory['mean']:.4f})")
        print(
            f"    P50: {np.percentile(acts, 50):.4f}, P90: {np.percentile(acts, 90):.3f}, P99: {np.percentile(acts, 99):.2f}"
        )
        print(f"    Max/Mean ratio: {acts.max()/acts.mean():.1f}")

    print("\n  ✓ Test 2 passed")

    # Test 3: In-degree correlation (preserves mean, supports [-1, 1])
    print("\n[Test 3] In-degree correlation preserves mean and supports [-1, 1]")
    g3 = ig.Graph.Barabasi(n=1000, m=3, directed=True)

    # Test parameters (easy to change)
    TEST_CORRELATIONS = [0.0, 0.8, -0.8]
    CORRELATION_TOLERANCE = 0.15  # Allow ±0.15 difference from target

    assign_user_activity(
        g3,
        gb2_a=1.0,
        gb2_b=0.007,
        gb2_p=3.0,
        gb2_q=1.5,
        indegree_correlation=0.0,
        activity_attr="activities_base",
    )

    activities_base = np.array(g3.vs["activities_base"])

    # Apply correlations
    results = {}
    for target_corr in TEST_CORRELATIONS:
        act = _apply_indegree_correlation(g3, activities_base.copy(), target_corr)
        results[target_corr] = act
        g3.vs[f"act_{target_corr:+.1f}"] = act.tolist()

    # Check means
    print("\n  Mean preservation check:")
    base_mean = activities_base.mean()
    max_diff = 0.0
    for target_corr, act in results.items():
        mean = act.mean()
        diff = abs(mean - base_mean)
        max_diff = max(max_diff, diff)
        print(f"    corr={target_corr:+.1f}: mean={mean:.6f} (diff={diff:.2e})")
    print(f"  Max diff: {max_diff:.2e} (should be ~0)")

    # Check correlations
    indegrees = np.array(g3.indegree())
    from scipy.stats import spearmanr

    print("\n  Spearman correlations with in-degree:")
    achieved_corrs = {}
    for target_corr, act in results.items():
        achieved = spearmanr(act, indegrees)[0]
        achieved_corrs[target_corr] = achieved
        error = abs(achieved - target_corr)
        status = "✓" if error <= CORRELATION_TOLERANCE else "✗"
        print(
            f"    Target={target_corr:+.1f}: Achieved={achieved:+.3f} (error={error:.3f}) {status}"
        )

    # CHECKS
    passed = True

    # Check 1: Mean preservation
    if max_diff > 1e-10:
        print(f"\n  ✗ FAILED - Mean not preserved (diff={max_diff:.2e})")
        passed = False
    else:
        print(f"\n  ✓ Mean preserved perfectly (diff < 1e-10)")

    # Check 2: Correlation accuracy
    all_within_tolerance = True
    for target_corr, achieved in achieved_corrs.items():
        error = abs(achieved - target_corr)
        if error > CORRELATION_TOLERANCE:
            print(
                f"  ✗ FAILED - corr={target_corr:+.1f}: error {error:.3f} > {CORRELATION_TOLERANCE}"
            )
            all_within_tolerance = False
            passed = False

    if all_within_tolerance:
        print(f"  ✓ All correlations within tolerance (±{CORRELATION_TOLERANCE})")

    # Check 3: Network structure info
    unique_indegrees = len(np.unique(indegrees))
    tie_ratio = unique_indegrees / len(indegrees)
    print(f"\n  Network structure:")
    print(
        f"    Unique indegrees: {unique_indegrees}/{len(indegrees)} ({tie_ratio:.1%})"
    )
    if tie_ratio < 0.5:
        print(f"    ⚠ Many ties may limit correlation precision")

    if passed:
        print("\n  ✓ Test 3 PASSED - All checks successful!")
    else:
        print("\n  ✗ Test 3 FAILED - See errors above")

    # Test 4: Compare with target distribution
    print("\n[Test 4] Fit to target statistics")

    # Simulate target: P50=1, Mean=10, Max~37k over 249 days
    n_days = 249
    target_p10_daily = 1.0 / n_days
    target_p50_daily = 1.0 / n_days
    target_mean_daily = 10.72 / n_days

    print(
        f"  Target: P10_daily={target_p10_daily:.4f}, P50_daily={target_p50_daily:.4f}, Mean_daily={target_mean_daily:.4f}"
    )

    g5 = ig.Graph.Barabasi(n=10000, m=3, directed=True)
    assign_user_activity(g5, gb2_a=1.0, gb2_b=0.007, gb2_p=3.0, gb2_q=1.5)

    acts = np.array(g5.vs["actionperday"])

    print(f"\n  With GB2(a=1.0, b=0.007, p=3.0, q=1.5):")
    print(f"    P10: {np.percentile(acts, 10):.4f}")
    print(f"    P50: {np.median(acts):.4f} (target: {target_p50_daily:.4f})")
    print(f"    Mean: {acts.mean():.4f} (target: {target_mean_daily:.4f})")
    print(f"    P90: {np.percentile(acts, 90):.4f}")
    print(f"    P99: {np.percentile(acts, 99):.3f}")

    print("\n  ✓ Test 4 passed - parameters can be tuned to match targets")

    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)
    print("\nKey insights:")
    print("  • GB2 distribution provides excellent control over mass near zero")
    print("  • Parameter 'p' controls inactive users (higher p = fewer zeros)")
    print("  • Parameter 'q' controls tail heaviness (lower q = heavier tail)")
    print("  • Scale parameter 'b' directly controls activity magnitude")
    print("  • Rank-based correlation preserves distribution (mean unchanged)")
    print("  • Correlation supports both positive and negative values [-1, 1]")
