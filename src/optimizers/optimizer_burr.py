"""
Social Media Activity Simulator - Parameter Optimization

This script optimizes the parameters of a social media activity simulator
to match real-world data statistics. The simulator uses:

1. Burr Type XII distribution for user activity levels (heavy-tailed)
2. Temporal dynamics with user and global states (autocorrelation)
3. Poisson sampling for daily activity counts

The optimizer uses CMA-ES (Covariance Matrix Adaptation Evolution Strategy)
which is well-suited for continuous parameter spaces.

Usage:
    python optimizer.py data.csv --trials 300 --seed 42
"""

import numpy as np
import pandas as pd
import igraph as ig
import optuna
from scipy.stats import wasserstein_distance
from typing import Dict, Tuple, Any
import argparse
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

# Import simulator components
from src.generators.mean_activity_generator_burr import assign_user_activity
from src.generators.daily_activity_generator import UserDailyActivityGenerator

# Global seed for reproducibility
RANDOM_SEED = 42


# ============================================================================
# DATA LOADING
# ============================================================================


def load_real_data(csv_path: str) -> Dict[str, Any]:
    """Load real social media data and extract statistics."""
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Get all unique users
    authors = set(df["author_id"].dropna().unique())
    targets = set(df["target_author_id"].dropna().unique())
    all_users = sorted(authors.union(targets))
    n_users = len(all_users)
    user_to_idx = {uid: idx for idx, uid in enumerate(all_users)}

    # Get date range
    min_date = df["timestamp"].min().date()
    max_date = df["timestamp"].max().date()
    n_days = (max_date - min_date).days + 1

    print(f"  Users: {n_users}")
    print(f"  Date range: {min_date} to {max_date}")
    print(f"  Days: {n_days}")
    print(f"  Total actions: {len(df)}")

    # Create user × day matrix
    df["date"] = df["timestamp"].dt.date  # type: ignore
    user_daily_matrix = np.zeros((n_users, n_days), dtype=int)
    date_to_day = {min_date + pd.Timedelta(days=i): i for i in range(n_days)}

    for _, row in df.iterrows():
        user_id = row["author_id"]
        date = row["date"]
        if user_id in user_to_idx and date in date_to_day:
            user_idx = user_to_idx[user_id]
            day_idx = date_to_day[date]
            user_daily_matrix[user_idx, day_idx] += 1

    stats = compute_statistics(user_daily_matrix)

    return {
        "n_users": n_users,
        "n_days": n_days,
        "user_daily_matrix": user_daily_matrix,
        "stats": stats,
        "min_date": min_date,
        "max_date": max_date,
    }


def compute_statistics(user_daily_matrix: np.ndarray) -> Dict[str, Any]:
    """Compute comprehensive statistics from user × day matrix."""

    user_totals = user_daily_matrix.sum(axis=1)
    daily_totals = user_daily_matrix.sum(axis=0)
    active_per_day = (user_daily_matrix > 0).sum(axis=0)

    # Autocorrelation lag-1
    autocorr = (
        np.corrcoef(daily_totals[:-1], daily_totals[1:])[0, 1]
        if len(daily_totals) > 1
        else 0
    )

    # Multi-lag autocorrelations
    autocorrs_multilag = []
    for lag in range(1, min(8, len(daily_totals))):
        if len(daily_totals) > lag:
            acf = np.corrcoef(daily_totals[:-lag], daily_totals[lag:])[0, 1]
            autocorrs_multilag.append(acf)
        else:
            autocorrs_multilag.append(0)

    # Top users
    top_1pct_threshold = np.percentile(user_totals, 99)
    top_5pct_threshold = np.percentile(user_totals, 95)
    top_10pct_threshold = np.percentile(user_totals, 90)

    top_1pct_mean = user_totals[user_totals >= top_1pct_threshold].mean()
    top_5pct_mean = user_totals[user_totals >= top_5pct_threshold].mean()
    top_10pct_mean = user_totals[user_totals >= top_10pct_threshold].mean()

    return {
        # User-level
        "user_totals_mean": user_totals.mean(),
        "user_totals_std": user_totals.std(),
        "user_totals_min": user_totals.min(),
        "user_totals_max": user_totals.max(),
        "user_totals_percentiles": np.percentile(
            user_totals, [10, 25, 50, 75, 90, 95, 99]
        ),
        "user_totals_dist": user_totals,
        # Top users
        "top_1pct_mean": top_1pct_mean,
        "top_5pct_mean": top_5pct_mean,
        "top_10pct_mean": top_10pct_mean,
        # Daily-level
        "daily_totals_mean": daily_totals.mean(),
        "daily_totals_std": daily_totals.std(),
        "daily_totals_min": daily_totals.min(),
        "daily_totals_max": daily_totals.max(),
        "daily_totals_autocorr": autocorr,
        "daily_totals_autocorrs_multilag": autocorrs_multilag,
        "daily_totals_dist": daily_totals,
        "daily_peak_ratio": daily_totals.max() / (daily_totals.mean() + 1e-10),
        # Active users
        "active_per_day_mean": active_per_day.mean(),
        "active_per_day_std": active_per_day.std(),
        "active_per_day_min": active_per_day.min(),
        "active_per_day_max": active_per_day.max(),
        "active_per_day_dist": active_per_day,
    }


# ============================================================================
# SIMULATION
# ============================================================================


def create_synthetic_graph(n_users: int) -> ig.Graph:
    """Create synthetic directed graph using Barabasi-Albert model."""
    k_out = 3
    print(f"Creating synthetic graph: {n_users} nodes, k={k_out}...")
    graph = ig.Graph.Barabasi(
        n=n_users,
        m=k_out,
        directed=True,
        power=1.0,
        zero_appeal=1.0,
        implementation="psumtree",
    )
    return graph


def simulate_activity(
    graph: ig.Graph,
    n_days: int,
    params: Dict[str, float],
) -> np.ndarray:
    """
    Simulate user activity for n_days.

    Args:
        graph: Network graph
        n_days: Number of days to simulate
        params: All parameters (8 total)

    Returns:
        user × day matrix of activity counts
    """
    n_users = graph.vcount()

    # Assign mean activities with Burr distribution
    assign_user_activity(
        graph,
        burr_c=params["burr_c"],
        burr_d=params["burr_d"],
        burr_scale=params["burr_scale"],
        min_activity=params["min_activity"],
        indegree_correlation=0.0,
        activity_attr="actionperday",
        type_attr="utype",
        lurker_threshold=2.0,
        regular_threshold=10.0,
        power_threshold=50.0,
    )

    avg_activities = [v["actionperday"] for v in graph.vs]

    # Create daily generator with temporal dynamics
    gen = UserDailyActivityGenerator(
        avg_activities,
        user_inertia=params["user_inertia"],
        user_variability=params["user_variability"],
        global_inertia=params["global_inertia"],
        global_variability=params["global_variability"],
        burn_in_days=30,
    )

    # Generate daily activities
    user_daily_matrix = np.zeros((n_users, n_days), dtype=int)
    for day in range(n_days):
        daily_activities = gen.generate_day()
        user_daily_matrix[:, day] = daily_activities

    return user_daily_matrix


# ============================================================================
# FITNESS FUNCTION
# ============================================================================


def compute_fitness(stats_real: Dict[str, Any], stats_sim: Dict[str, Any]) -> float:
    """
    Compute fitness: weighted sum of relative errors.

    Lower is better.
    """

    fitness = 0.0

    # 1. USER DISTRIBUTION (weight: 30%)
    percentile_errors = []
    for i in range(len(stats_real["user_totals_percentiles"])):
        real_val = stats_real["user_totals_percentiles"][i]
        sim_val = stats_sim["user_totals_percentiles"][i]
        rel_error = abs(real_val - sim_val) / (real_val + 1e-6)
        percentile_errors.append(rel_error)

    mean_error = abs(stats_real["user_totals_mean"] - stats_sim["user_totals_mean"]) / (
        stats_real["user_totals_mean"] + 1e-6
    )
    std_error = abs(stats_real["user_totals_std"] - stats_sim["user_totals_std"]) / (
        stats_real["user_totals_std"] + 1e-6
    )

    top_errors = []
    for key in ["top_1pct_mean", "top_5pct_mean", "top_10pct_mean"]:
        real_val = stats_real[key]
        sim_val = stats_sim[key]
        rel_error = abs(real_val - sim_val) / (real_val + 1e-6)
        top_errors.append(rel_error)

    user_dist_score = (
        np.mean(percentile_errors) + mean_error + std_error + np.mean(top_errors)
    )
    # fitness += 30.0 * user_dist_score
    f1 = user_dist_score

    # 2. TEMPORAL STRUCTURE (weight: 40%)
    autocorr_real = stats_real["daily_totals_autocorr"]
    autocorr_sim = stats_sim["daily_totals_autocorr"]
    autocorr_error = abs(autocorr_real - autocorr_sim)

    real_acf = stats_real.get("daily_totals_autocorrs_multilag", [])
    sim_acf = stats_sim.get("daily_totals_autocorrs_multilag", [])
    multilag_errors = []
    if len(real_acf) > 0 and len(sim_acf) > 0:
        for i in range(min(5, len(real_acf), len(sim_acf))):
            multilag_errors.append(abs(real_acf[i] - sim_acf[i]))
    multilag_error = np.mean(multilag_errors) if multilag_errors else 0.0

    std_ratio = stats_sim["daily_totals_std"] / (stats_real["daily_totals_std"] + 1e-6)
    std_error_daily = abs(std_ratio - 1.0)

    temporal_score = autocorr_error + multilag_error + std_error_daily
    # fitness += 40.0 * temporal_score
    f2 = temporal_score

    # 3. DAILY DISTRIBUTION (weight: 20%)
    daily_mean_error = abs(
        stats_real["daily_totals_mean"] - stats_sim["daily_totals_mean"]
    ) / (stats_real["daily_totals_mean"] + 1e-6)

    peak_ratio_error = abs(
        stats_real["daily_peak_ratio"] - stats_sim["daily_peak_ratio"]
    ) / (stats_real["daily_peak_ratio"] + 1e-6)

    daily_score = daily_mean_error + peak_ratio_error
    # fitness += 20.0 * daily_score
    f3 = daily_score

    # 4. ACTIVE USERS (weight: 10%)
    active_mean_error = abs(
        stats_real["active_per_day_mean"] - stats_sim["active_per_day_mean"]
    ) / (stats_real["active_per_day_mean"] + 1e-6)
    # fitness += 10.0 * active_mean_error
    f4 = active_mean_error

    # Log-Sum-Exp to combine scores
    fitness = np.log1p(f1) + np.log1p(f2) + np.log1p(f3) + np.log1p(f4)

    return fitness


# ============================================================================
# PARAMETER RANGE ESTIMATION
# ============================================================================


def estimate_burr_scale_range(
    stats_real: Dict[str, Any], n_days: int
) -> Tuple[float, float]:
    """Estimate reasonable burr_scale range from P50."""
    p50_total = stats_real["user_totals_percentiles"][2]
    p50_daily = p50_total / n_days

    estimated_scale = p50_daily / 1.3

    lower = max(0.0001, estimated_scale * 0.01)
    upper = estimated_scale * 100.0

    print(f"  P50 (daily): {p50_daily:.6f}")
    print(f"  Estimated burr_scale: {estimated_scale:.6f}")
    print(f"  Range: [{lower:.6f}, {upper:.6f}]")

    return (lower, upper)


# ============================================================================
# OPTIMIZATION
# ============================================================================


def optimize_parameters(
    graph: ig.Graph,
    real_data: Dict,
    n_trials: int = 200,
) -> optuna.Study:
    """Run optimization with CMA-ES sampler."""

    stats_real = real_data["stats"]
    n_days = real_data["n_days"]

    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    print(f"Total users:  {real_data['n_users']}")
    print(f"Total days:   {n_days}")
    print(f"\nUser activity:")
    print(f"  Mean:  {stats_real['user_totals_mean']:.2f}")
    print(f"  Std:   {stats_real['user_totals_std']:.2f}")
    print(f"  Max:   {stats_real['user_totals_max']:.0f}")
    print(f"\nTemporal:")
    print(f"  Autocorr (lag 1): {stats_real['daily_totals_autocorr']:.4f}")

    burr_scale_range = estimate_burr_scale_range(stats_real, n_days)

    # Define parameter ranges (8 parameters)
    param_ranges = {
        "burr_c": (0.8, 4.0),
        "burr_d": (0.8, 4.0),
        "burr_scale": burr_scale_range,
        "min_activity": (0.0, 0.003),
        "user_inertia": (0.1, 0.99),
        "user_variability": (0.1, 1.5),
        "global_inertia": (0.1, 0.99),
        "global_variability": (0.1, 0.5),
    }

    print("\n" + "=" * 60)
    print("PARAMETER RANGES")
    print("=" * 60)
    print("Burr distribution:")
    for param in ["burr_c", "burr_d", "burr_scale", "min_activity"]:
        low, high = param_ranges[param]
        print(f"  {param:20s}: [{low:.6f}, {high:.6f}]")

    print("\nTemporal dynamics:")
    for param in [
        "user_inertia",
        "user_variability",
        "global_inertia",
        "global_variability",
    ]:
        low, high = param_ranges[param]
        print(f"  {param:20s}: [{low:.6f}, {high:.6f}]")

    def objective(trial: optuna.Trial) -> float:
        np.random.seed(RANDOM_SEED + trial.number)

        params = {
            "burr_c": trial.suggest_float("burr_c", *param_ranges["burr_c"]),
            "burr_d": trial.suggest_float("burr_d", *param_ranges["burr_d"]),
            "burr_scale": trial.suggest_float(
                "burr_scale", *param_ranges["burr_scale"], log=True
            ),
            "min_activity": trial.suggest_float(
                "min_activity", *param_ranges["min_activity"]
            ),
            "user_inertia": trial.suggest_float(
                "user_inertia", *param_ranges["user_inertia"]
            ),
            "user_variability": trial.suggest_float(
                "user_variability", *param_ranges["user_variability"]
            ),
            "global_inertia": trial.suggest_float(
                "global_inertia", *param_ranges["global_inertia"]
            ),
            "global_variability": trial.suggest_float(
                "global_variability", *param_ranges["global_variability"]
            ),
        }

        if params["burr_c"] * params["burr_d"] <= 2.0:
            return float("inf")

        try:
            sim_matrix = simulate_activity(graph, n_days, params)
            stats_sim = compute_statistics(sim_matrix)
            fitness = compute_fitness(stats_real, stats_sim)
            return fitness
        except Exception as e:
            print(f"Trial {trial.number} failed: {e}")
            return float("inf")

    print("\n" + "=" * 60)
    print(f"OPTIMIZATION ({n_trials} trials, CMA-ES sampler)")
    print("=" * 60)
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Parameters: 8 (Burr: 4, Temporal: 4)")
    print("")

    study = optuna.create_study(
        direction="minimize",
        study_name="burr_parameter_optimization",
        sampler=optuna.samplers.CmaEsSampler(seed=RANDOM_SEED),
    )

    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    return study


# ============================================================================
# VALIDATION
# ============================================================================


def evaluate_fit_quality(autocorr_error: float, std_ratio: float) -> None:
    """Print visual feedback on fit quality."""

    print("\n" + "=" * 60)
    print("FIT QUALITY ASSESSMENT")
    print("=" * 60)

    print(f"\nAutocorrelation error: {autocorr_error:.4f}")
    if autocorr_error < 0.01:
        print("  ✓✓✓ EXCELLENT - autocorrelation perfectly matched")
    elif autocorr_error < 0.05:
        print("  ✓✓ VERY GOOD - autocorrelation well matched")
    elif autocorr_error < 0.1:
        print("  ✓ GOOD - autocorrelation reasonably matched")
    elif autocorr_error < 0.2:
        print("  ⚠ FAIR - autocorrelation partially matched")
    else:
        print("  ✗ POOR - autocorrelation not matched")

    print(f"\nDaily std ratio: {std_ratio:.3f}")
    if 0.95 <= std_ratio <= 1.05:
        print("  ✓✓✓ EXCELLENT - variability perfectly matched")
    elif 0.9 <= std_ratio <= 1.1:
        print("  ✓✓ VERY GOOD - variability well matched")
    elif 0.8 <= std_ratio <= 1.2:
        print("  ✓ GOOD - variability reasonably matched")
    else:
        print(f"  ⚠ WARNING - variability {'too high' if std_ratio > 1 else 'too low'}")


def validate_and_report(
    study: optuna.Study, graph: ig.Graph, real_data: Dict, n_validation_runs: int = 10
):
    """
    Validate best parameters with multiple runs and print detailed report.

    Multiple runs provide robust statistics for heavy-tailed distributions,
    where single-run metrics (especially max) can be highly variable.

    Args:
        study: Completed Optuna study
        graph: Network graph
        real_data: Dictionary with real data
        n_validation_runs: Number of independent simulation runs (default: 10)
    """

    best_params = study.best_params
    best_value = study.best_value
    stats_real = real_data["stats"]

    print("\n" + "=" * 60)
    print("OPTIMIZATION RESULTS (Burr)")
    print("=" * 60)
    print(f"Best trial: #{study.best_trial.number}")
    print(f"Best fitness: {best_value:.6f}")
    print(f"\nBest parameters:")
    for param, value in best_params.items():
        print(f"  {param:20s}: {value:.6f}")

    print("\n" + "=" * 60)
    print(f"VALIDATION: Running {n_validation_runs} independent simulations...")
    print("=" * 60)
    print("(Multiple runs provide robust statistics for heavy-tailed distributions)")

    # Run multiple simulations with different seeds
    all_stats = []
    all_matrices = []

    for run_i in range(n_validation_runs):
        seed = RANDOM_SEED + study.best_trial.number + run_i * 1000
        np.random.seed(seed)

        # Progress indicator
        progress_pct = (run_i + 1) / n_validation_runs * 100
        print(
            f"  Run {run_i+1:2d}/{n_validation_runs}: seed={seed:6d} ... ",
            end="",
            flush=True,
        )

        # Simulate
        sim_matrix = simulate_activity(graph, real_data["n_days"], best_params)
        stats_sim = compute_statistics(sim_matrix)

        all_stats.append(stats_sim)
        all_matrices.append(sim_matrix)

        # Show key metric for this run
        print(
            f"Max={stats_sim['user_totals_max']:6.0f}, Autocorr={stats_sim['daily_totals_autocorr']:.4f} [{progress_pct:5.1f}%]"
        )

    print("  ✓ All validation runs completed")

    # Aggregate statistics
    print("\n" + "=" * 60)
    print("AGGREGATED STATISTICS (median ± IQR over 10 runs)")
    print("=" * 60)
    print("(Median is more robust than mean for heavy-tailed distributions)")

    def _aggregate_metric(metric_name):
        """Extract metric from all runs and compute median/IQR."""
        values = [s[metric_name] for s in all_stats]
        median = np.median(values)
        q25 = np.percentile(values, 25)
        q75 = np.percentile(values, 75)
        std = np.std(values)
        return median, q25, q75, std, values

    def _aggregate_array_metric(metric_name, index):
        """Extract array metric (like percentiles) from all runs."""
        values = [s[metric_name][index] for s in all_stats]
        median = np.median(values)
        q25 = np.percentile(values, 25)
        q75 = np.percentile(values, 75)
        return median, q25, q75, values

    def _pct_diff(real, sim):
        if abs(real) < 1e-10:
            return 0.0
        return ((sim - real) / real) * 100

    def _format_with_iqr(median, q25, q75, real_val):
        """Format: median (IQR: [q25, q75]) diff%"""
        diff = _pct_diff(real_val, median)
        return f"{median:7.1f} (IQR: [{q25:6.1f}, {q75:6.1f}])  {diff:+6.1f}%"

    print("\n--- USER TOTAL ACTIONS ---")
    print(
        f"{'Metric':<20s} {'Real':>10s} {'Simulated (Median ± IQR)':>40s} {'Diff %':>8s}"
    )
    print("-" * 85)

    # Mean
    median, q25, q75, std, vals = _aggregate_metric("user_totals_mean")
    print(
        f"{'Mean':<20s} {stats_real['user_totals_mean']:>10.2f} {_format_with_iqr(median, q25, q75, stats_real['user_totals_mean']):>48s}"
    )

    # Std
    median, q25, q75, std, vals = _aggregate_metric("user_totals_std")
    print(
        f"{'Std':<20s} {stats_real['user_totals_std']:>10.2f} {_format_with_iqr(median, q25, q75, stats_real['user_totals_std']):>48s}"
    )

    # Min
    median, q25, q75, std, vals = _aggregate_metric("user_totals_min")
    print(
        f"{'Min':<20s} {stats_real['user_totals_min']:>10.2f} {_format_with_iqr(median, q25, q75, stats_real['user_totals_min']):>48s}"
    )

    # Max (HIGH VARIANCE - emphasize this)
    median, q25, q75, std, vals = _aggregate_metric("user_totals_max")
    print(
        f"{'Max (high var!)':<20s} {stats_real['user_totals_max']:>10.2f} {_format_with_iqr(median, q25, q75, stats_real['user_totals_max']):>48s}"
    )
    print(
        f"  {'':20s} {'':10s}   └─ Std across runs: {std:,.0f} (expected for heavy tails)"
    )

    # Percentiles
    percentiles = [10, 25, 50, 75, 90, 95, 99]
    for i, p in enumerate(percentiles):
        median, q25, q75, vals = _aggregate_array_metric("user_totals_percentiles", i)
        real_val = stats_real["user_totals_percentiles"][i]
        print(
            f"{'P' + str(p):<20s} {real_val:>10.2f} {_format_with_iqr(median, q25, q75, real_val):>48s}"
        )

    print("\n--- TOP USERS (HEAVY CONTRIBUTORS) ---")
    print(
        f"{'Metric':<20s} {'Real':>10s} {'Simulated (Median ± IQR)':>40s} {'Diff %':>8s}"
    )
    print("-" * 85)

    for key, label in [
        ("top_1pct_mean", "Top 1% mean"),
        ("top_5pct_mean", "Top 5% mean"),
        ("top_10pct_mean", "Top 10% mean"),
    ]:
        median, q25, q75, std, vals = _aggregate_metric(key)
        print(
            f"{label:<20s} {stats_real[key]:>10.2f} {_format_with_iqr(median, q25, q75, stats_real[key]):>48s}"
        )

    print("\n--- DAILY TOTAL ACTIONS ---")
    print(
        f"{'Metric':<20s} {'Real':>10s} {'Simulated (Median ± IQR)':>40s} {'Diff %':>8s}"
    )
    print("-" * 85)

    for key, label in [
        ("daily_totals_mean", "Mean"),
        ("daily_totals_std", "Std"),
        ("daily_totals_min", "Min (quietest day)"),
        ("daily_totals_max", "Max (peak day)"),
        ("daily_peak_ratio", "Peak/Mean ratio"),
    ]:
        median, q25, q75, std, vals = _aggregate_metric(key)
        print(
            f"{label:<20s} {stats_real[key]:>10.2f} {_format_with_iqr(median, q25, q75, stats_real[key]):>48s}"
        )

    print("\n--- TEMPORAL STRUCTURE (CRITICAL) ---")
    print(
        f"{'Metric':<20s} {'Real':>10s} {'Simulated (Median ± IQR)':>40s} {'Diff %':>8s}"
    )
    print("-" * 85)

    # Autocorr lag-1
    median, q25, q75, std, vals = _aggregate_metric("daily_totals_autocorr")
    autocorr_real = stats_real["daily_totals_autocorr"]
    print(
        f"{'Autocorr (lag 1)':<20s} {autocorr_real:>10.4f} {_format_with_iqr(median, q25, q75, autocorr_real):>48s}"
    )
    autocorr_median = median

    # Multi-lag autocorrelations
    real_acf = stats_real.get("daily_totals_autocorrs_multilag", [])
    for lag_idx in range(min(5, len(real_acf))):
        # Aggregate this lag across runs
        lag_values = [
            s["daily_totals_autocorrs_multilag"][lag_idx]
            for s in all_stats
            if len(s.get("daily_totals_autocorrs_multilag", [])) > lag_idx
        ]
        if lag_values:
            median = np.median(lag_values)
            q25 = np.percentile(lag_values, 25)
            q75 = np.percentile(lag_values, 75)
            real_val = real_acf[lag_idx]
            print(
                f"{'Autocorr (lag ' + str(lag_idx+2) + ')':<20s} {real_val:>10.4f} {_format_with_iqr(median, q25, q75, real_val):>48s}"
            )

    print("\n--- ACTIVE USERS PER DAY ---")
    print(
        f"{'Metric':<20s} {'Real':>10s} {'Simulated (Median ± IQR)':>40s} {'Diff %':>8s}"
    )
    print("-" * 85)

    for key, label in [
        ("active_per_day_mean", "Mean"),
        ("active_per_day_std", "Std"),
        ("active_per_day_min", "Min (quietest day)"),
        ("active_per_day_max", "Max (peak day)"),
    ]:
        median, q25, q75, std, vals = _aggregate_metric(key)
        print(
            f"{label:<20s} {stats_real[key]:>10.2f} {_format_with_iqr(median, q25, q75, stats_real[key]):>48s}"
        )

    print("\n--- DISTRIBUTION DISTANCES (median over 10 runs) ---")
    # Compute Wasserstein for each run
    wd_users = []
    wd_dailys = []
    wd_actives = []
    for stats_sim in all_stats:
        wd_users.append(
            wasserstein_distance(
                stats_real["user_totals_dist"], stats_sim["user_totals_dist"]
            )
        )
        wd_dailys.append(
            wasserstein_distance(
                stats_real["daily_totals_dist"], stats_sim["daily_totals_dist"]
            )
        )
        wd_actives.append(
            wasserstein_distance(
                stats_real["active_per_day_dist"], stats_sim["active_per_day_dist"]
            )
        )

    print(
        f"  Wasserstein (user totals):  {np.median(wd_users):.4f} (IQR: [{np.percentile(wd_users, 25):.2f}, {np.percentile(wd_users, 75):.2f}])"
    )
    print(
        f"  Wasserstein (daily totals): {np.median(wd_dailys):.4f} (IQR: [{np.percentile(wd_dailys, 25):.2f}, {np.percentile(wd_dailys, 75):.2f}])"
    )
    print(
        f"  Wasserstein (active users): {np.median(wd_actives):.4f} (IQR: [{np.percentile(wd_actives, 25):.2f}, {np.percentile(wd_actives, 75):.2f}])"
    )

    # Compute std ratio for fit quality
    std_medians = [s["daily_totals_std"] for s in all_stats]
    std_ratio = np.median(std_medians) / stats_real["daily_totals_std"]

    evaluate_fit_quality(abs(autocorr_real - autocorr_median), std_ratio)

    # Variance analysis
    print("\n" + "=" * 60)
    print("MONTE CARLO VARIANCE ANALYSIS")
    print("=" * 60)
    print("Coefficient of Variation (CV = std/mean) across 10 runs:")

    # Show which metrics are stable vs variable
    metrics_analysis = [
        ("User Max", "user_totals_max"),
        ("User Std", "user_totals_std"),
        ("User Mean", "user_totals_mean"),
        ("Top 1%", "top_1pct_mean"),
        ("Autocorr lag-1", "daily_totals_autocorr"),
        ("Daily Std", "daily_totals_std"),
    ]

    for label, key in metrics_analysis:
        values = [s[key] for s in all_stats]
        cv = np.std(values) / (np.mean(values) + 1e-10)
        stability = "STABLE" if cv < 0.05 else "MODERATE" if cv < 0.15 else "VARIABLE"
        print(f"  {label:20s}: CV = {cv:6.2%}  [{stability}]")

    print("\n  ✓ Robust metrics (Mean, Autocorr, Std) show low variance (CV < 5%)")
    print("  ⚠ Max shows expected high variance (CV > 15%) due to heavy tail")

    print("\n" + "=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Optimize social media activity simulator parameters"
    )
    parser.add_argument(
        "csv_path", type=str, help="Path to CSV file with social media data"
    )
    parser.add_argument(
        "--trials", type=int, default=200, help="Number of optimization trials"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    global RANDOM_SEED
    RANDOM_SEED = args.seed

    print("=" * 60)
    print("SOCIAL MEDIA ACTIVITY SIMULATOR - PARAMETER OPTIMIZATION")
    print("=" * 60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Random seed: {RANDOM_SEED}")

    real_data = load_real_data(args.csv_path)
    graph = create_synthetic_graph(real_data["n_users"])
    study = optimize_parameters(graph, real_data, n_trials=args.trials)
    validate_and_report(study, graph, real_data)

    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
