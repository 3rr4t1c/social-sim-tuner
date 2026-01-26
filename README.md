# Social Media Simulator Tuner

A framework for calibrating a social media simulator through parameter optimization against real-world data.

## Overview

This repository implements the first phase of a research project on dynamic user moderation in social networks. The goal is to validate that a social media simulator can produce statistically realistic user activity patterns.

The approach extracts the **activity generation modules** from a full simulator to create a lightweight **surrogate simulator** that generates only activity volumes. Black-box optimization (CMA-ES) is used to find parameters that best reproduce the statistical properties of a real dataset.

### Key Features

- **Surrogate simulator**: Decoupled activity generation modules for fast parameter optimization
- **Two distribution models**: Burr Type XII and Generalized Beta of Second Kind (GB2)
- **Temporal dynamics**: User and global states with autocorrelation
- **Robust validation**: Monte Carlo simulation with multiple runs for heavy-tailed distributions

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         OPTIMIZATION LOOP                           │
│   ┌──────────────────────────────────────────────────────────────┐  │
│   │                      CMA-ES Sampler                          │  │
│   │   (Covariance Matrix Adaptation Evolution Strategy)          │  │
│   └──────────────────────────────────────────────────────────────┘  │
│                              │                                      │
│                              ▼                                      │
│   ┌──────────────────────────────────────────────────────────────┐  │
│   │              SURROGATE SIMULATOR                             │  │
│   │  ┌────────────────────┐    ┌────────────────────┐            │  │
│   │  │  Mean Activity     │───▶│  Daily Activity    │            │  │
│   │  │  Generator         │    │  Generator         │            │  │
│   │  │  (Burr/GB2)        │    │  (Temporal States) │            │  │
│   │  └────────────────────┘    └────────────────────┘            │  │
│   │         │                          │                         │  │
│   │         │    avg_activities        │    daily_counts         │  │
│   │         ▼                          ▼                         │  │
│   │  ┌──────────────────────────────────────────────────────┐    │  │
│   │  │           User × Day Activity Matrix                 │    │  │
│   │  └──────────────────────────────────────────────────────┘    │  │
│   └──────────────────────────────────────────────────────────────┘  │
│                              │                                      │
│                              ▼                                      │
│   ┌──────────────────────────────────────────────────────────────┐  │
│   │                    FITNESS FUNCTION                          │  │
│   │   - User distribution (percentiles, mean, std, top users)    │  │
│   │   - Temporal structure (autocorrelation, daily variability)  │  │
│   │   - Daily totals (mean, peak ratio)                          │  │
│   │   - Active users per day                                     │  │
│   └──────────────────────────────────────────────────────────────┘  │
│                              │                                      │
│                              ▼                                      │
│                    Compare with Real Data                           │
└─────────────────────────────────────────────────────────────────────┘
```

## Components

### 1. Mean Activity Generator

Assigns average daily activity to each user based on a heavy-tailed distribution.

**Burr Type XII** (`mean_activity_generator_burr.py`):
- Parameters: `burr_c`, `burr_d`, `burr_scale`, `min_activity`
- CDF: F(x) = 1 - (1 + (x/scale)^c)^(-d)
- Tail behavior: P(X > x) ~ x^(-c·d)
- `min_activity` ensures scale-invariant minimum activity level

**Generalized Beta of Second Kind** (`mean_activity_generator_gb2.py`):
- Parameters: `gb2_a`, `gb2_b`, `gb2_p`, `gb2_q`
- Construction: X = b · (U / (1-U))^(1/a) where U ~ Beta(p, q)
- Parameter `p` controls mass near zero (inactive users)
- Parameter `q` controls tail heaviness

### 2. Daily Activity Generator

Transforms average activities into realistic daily counts with temporal dynamics (`daily_activity_generator.py`).

**Parameters:**
- `user_inertia`: Persistence of user states (busy/quiet periods)
- `user_variability`: Magnitude of user state changes
- `global_inertia`: Persistence of platform-wide trends
- `global_variability`: Magnitude of global fluctuations

**Process:**
1. User and global states evolve as random walks with inertia
2. Effective rate: λ(t) = avg_activity × user_state(t) × global_state(t)
3. Daily count sampled from Poisson(λ(t))

### 3. Optimizers

Black-box optimization using CMA-ES via Optuna (`optimizer_burr.py`, `optimizer_gb2.py`).

**Fitness function components:**
- User distribution: percentile errors, mean/std errors, top user errors
- Temporal structure: autocorrelation (lag 1-5), daily std ratio
- Daily distribution: mean error, peak ratio error
- Active users: mean active per day error

**Validation:**
- 10 independent Monte Carlo runs with different seeds
- Reports median ± IQR for robustness against heavy-tail variance
- Wasserstein distance for distribution comparison

## Parameter Summary

| Component | Parameter | Description | Typical Range |
|-----------|-----------|-------------|---------------|
| **Burr** | `burr_c` | Tail heaviness control | [0.8, 4.0] |
| | `burr_d` | Distribution shape | [0.8, 4.0] |
| | `burr_scale` | Activity magnitude | [0.0001, 0.1] |
| | `min_activity` | Minimum activity level | [0.0, 0.003] |
| **GB2** | `gb2_a` | Tail transformation | [0.3, 3.0] |
| | `gb2_b` | Scale parameter | [0.001, 0.05] |
| | `gb2_p` | Mass near zero (↑ = fewer inactive) | [1.0, 8.0] |
| | `gb2_q` | Tail heaviness (↓ = heavier tail) | [0.5, 4.0] |
| **Temporal** | `user_inertia` | User state persistence | [0.1, 0.99] |
| | `user_variability` | User state magnitude | [0.1, 1.5] |
| | `global_inertia` | Global state persistence | [0.1, 0.99] |
| | `global_variability` | Global state magnitude | [0.1, 0.5] |

## Usage

### Running Optimization

Run from the project root directory (`social-sim-tuner/`):

```bash
# Burr distribution (8 parameters: 4 Burr + 4 temporal)
python run.py burr data/vaccinitaly_dataset.csv --trials 200 --seed 42

# GB2 distribution (8 parameters: 4 GB2 + 4 temporal)
python run.py gb2 data/vaccinitaly_dataset.csv --trials 1000 --seed 42

# Quick test with mock data
python run.py burr data/mock_dataset.csv --trials 10
```

### Expected Output

The optimizer produces:
1. **Best parameters**: Optimal values found by CMA-ES
2. **Validation report**: Comparison with real data statistics
3. **Fit quality assessment**: Autocorrelation and variability match
4. **Monte Carlo variance analysis**: Stability of metrics across runs

### Input Data Format

CSV with columns:
- `timestamp`: ISO format datetime
- `author_id`: User identifier (action performer)
- `target_author_id`: Target user (optional, for network construction)

## Repository Structure

```
social-sim-tuner/
├── README.md
├── run.py                       # Main entry point
├── pyproject.toml               # Project config & dependencies
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── generators/              # Surrogate simulator modules
│   │   ├── __init__.py
│   │   ├── daily_activity_generator.py
│   │   ├── mean_activity_generator_burr.py
│   │   └── mean_activity_generator_gb2.py
│   └── optimizers/              # CMA-ES optimization scripts
│       ├── __init__.py
│       ├── optimizer_burr.py
│       └── optimizer_gb2.py
├── data/
│   ├── README.md                # Data format documentation
│   ├── mock_dataset.csv         # Minimal test dataset
│   └── *.csv                    # Real datasets (not in repo)
└── logs/                        # Optimization outputs (not in repo)
    └── execution_log_*.txt
```

## Dependencies

- numpy
- pandas
- scipy
- igraph (python-igraph)
- optuna

Install with:
```bash
pip install numpy pandas scipy python-igraph optuna
```

## Theoretical Background

### Why Heavy-Tailed Distributions?

Social media activity follows a power-law pattern where a small fraction of users generates most content. Both Burr and GB2 distributions capture this with tunable tail behavior:

- **Burr XII**: Tail exponent = c·d (lower = heavier tail)
- **GB2**: Provides additional control over the mass near zero

### Temporal Dynamics

Real social media shows day-to-day autocorrelation due to:
- User behavior cycles (busy/quiet periods)
- Platform-wide events (viral content, news cycles)

The temporal model captures this with persistent states that create realistic autocorrelation without explicit time-series modeling.

### Validation Approach

Heavy-tailed distributions have high variance in extreme statistics (max, top percentiles). The validation uses:
- **Multiple runs**: 10 simulations with different seeds
- **Median ± IQR**: More robust than mean ± std for heavy tails
- **Wasserstein distance**: Distribution-level comparison

## Experimental Results

Optimization was run on the VaccinItaly dataset (76,478 users, 307 days, 819,952 actions).

### Best Parameters Found

| Parameter | Burr + min_activity | GB2 |
|-----------|--------------------:|----:|
| Distribution c/a | 0.809 | 0.472 |
| Distribution d/b | 2.502 | 0.008 |
| Distribution scale/p | 0.041 | 2.440 |
| min_activity/q | 0.003 | 3.107 |
| user_inertia | 0.334 | 0.449 |
| user_variability | 0.658 | 1.237 |
| global_inertia | 0.798 | 0.827 |
| global_variability | 0.399 | 0.391 |
| **Fitness** | **1.356** | **0.526** |

### Fit Quality Comparison

| Metric | Real | Burr (err%) | GB2 (err%) |
|--------|-----:|------------:|-----------:|
| **User totals** |
| Mean | 10.72 | 9.7 (-9%) | 11.1 (+3%) |
| P50 (median) | 1.0 | 3.0 (+200%) | 1.0 (0%) |
| P99 | 154.0 | 100.1 (-35%) | 141.0 (-8%) |
| Top 1% mean | 483.8 | 213.0 (-56%) | 521.3 (+8%) |
| **Temporal structure** |
| Autocorr (lag 1) | 0.806 | 0.789 (-2%) | 0.791 (-2%) |
| Daily std | 1108.4 | 866.1 (-22%) | 1117.4 (+1%) |
| **Active users/day** |
| Mean | 1567.3 | 2062.2 (+32%) | 1573.1 (0%) |

### Key Findings

1. **GB2 outperforms Burr** on most metrics (fitness 0.53 vs 1.36)
2. **Temporal dynamics well captured**: Both models achieve <2% error on autocorrelation
3. **GB2 better captures the tail**: Top 1% users matched within 8% vs 56% error for Burr
4. **Burr struggles with inactive users**: P10 underestimated, active users/day overestimated by 32%

### Fit Quality Assessment

| Model | Autocorrelation | Daily Variability |
|-------|-----------------|-------------------|
| Burr | ✓✓ VERY GOOD (err=0.017) | ⚠ WARNING (ratio=0.78) |
| GB2 | ✓✓ VERY GOOD (err=0.015) | ✓✓✓ EXCELLENT (ratio=1.01) |

### Visualization from experiments

![Mean User Activity Distribution](imgs/user_activity_75k_new_simulation.pdf)

![Temporal comparison](imgs/temporal_comparison.pdf)

## References

- Burr, I. W. (1942). Cumulative frequency functions. *Annals of Mathematical Statistics*.
- McDonald, J. B. (1984). Some generalized functions for the size distribution of income. *Econometrica*.
- Hansen, N. (2016). The CMA Evolution Strategy: A Tutorial. *arXiv:1604.00772*.
