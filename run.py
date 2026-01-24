#!/usr/bin/env python3
"""
Runner script for social media activity simulator optimization.

Usage:
    python run.py burr data/vaccinitaly_dataset.csv --trials 200
    python run.py gb2 data/vaccinitaly_dataset.csv --trials 1000
    python run.py burr data/mock_dataset.csv --trials 10  # quick test
"""

import sys
import os

# Add project root to path so imports work without installation
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Optimize social media simulator parameters",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run.py burr data/dataset.csv --trials 200 --seed 42
    python run.py gb2 data/dataset.csv --trials 1000
    python run.py burr data/mock_dataset.csv --trials 10
        """,
    )
    parser.add_argument(
        "distribution",
        choices=["burr", "gb2"],
        help="Distribution model: 'burr' (Burr XII + min_activity) or 'gb2' (Generalized Beta 2)",
    )
    parser.add_argument("csv_path", help="Path to CSV file with social media data")
    parser.add_argument(
        "--trials", type=int, default=200, help="Number of optimization trials (default: 200)"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    args = parser.parse_args()

    # Import and run the appropriate optimizer
    if args.distribution == "burr":
        from src.optimizers import optimizer_burr as optimizer
    else:
        from src.optimizers import optimizer_gb2 as optimizer

    # Set global seed and run
    optimizer.RANDOM_SEED = args.seed

    print("=" * 60)
    print(f"SOCIAL MEDIA SIMULATOR - {args.distribution.upper()} OPTIMIZATION")
    print("=" * 60)

    real_data = optimizer.load_real_data(args.csv_path)
    graph = optimizer.create_synthetic_graph(real_data["n_users"])
    study = optimizer.optimize_parameters(graph, real_data, n_trials=args.trials)
    optimizer.validate_and_report(study, graph, real_data)


if __name__ == "__main__":
    main()
