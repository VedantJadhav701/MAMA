"""
MAMA Post-Run Experiment Analysis Pipeline

Loads matrix results, computes stats, generates figures and tables
for inclusion in the research paper.
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import json
import logging
from pathlib import Path
from typing import Any

from evaluation.statistics import compute_experiment_statistics
from evaluation.figures import generate_all_figures
from evaluation.tables import save_tables

# Setup logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("mama.analysis")


def main() -> None:
    parser = argparse.ArgumentParser(description="MAMA Experiment Analysis Pipeline")
    parser.add_argument(
        "--results-dir",
        default="experiments/matrix",
        help="Directory containing the experiment results.",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Only generate figures, skipping tables.",
    )
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="Only generate tables, skipping figures.",
    )
    args = parser.parse_args()

    results_path = Path(args.results_dir)
    if not results_path.exists():
        logger.error("Results directory not found: %s", results_path)
        return

    # 1. Load Hardware Profile
    hardware_profile = None
    hw_file = Path("experiments/hardware_profile.json")
    if hw_file.exists():
        try:
            with open(hw_file, encoding="utf-8") as f:
                hardware_profile = json.load(f)
            logger.info("Loaded hardware profile from: %s", hw_file)
        except Exception as e:
            logger.warning("Could not load hardware profile: %s", e)
    else:
        logger.warning("Hardware profile not found at %s. Table 3 will be skipped.", hw_file)

    # 2. Find and load all matrix experiment results
    logger.info("Loading experiment results from %s...", results_path)
    experiment_data = {}

    # Iterate through all subdirectories
    for exp_dir in results_path.iterdir():
        if not exp_dir.is_dir():
            continue

        results_file = exp_dir / "results.json"
        summary_file = exp_dir / "summary.json"

        if results_file.exists() and summary_file.exists():
            try:
                with open(summary_file, encoding="utf-8") as f:
                    summary = json.load(f)
                with open(results_file, encoding="utf-8") as f:
                    results = json.load(f)

                experiment_id = exp_dir.name
                model = summary.get("model", "")
                memory_config = summary.get("memory_config", "")
                memory_label = summary.get("memory_label", "")

                experiment_data[experiment_id] = {
                    "model": model,
                    "memory_config": memory_config,
                    "memory_label": memory_label,
                    "summary": summary,
                    "results": results,
                }
                logger.info("  Loaded experiment: %s (%s / %s)", experiment_id, model, memory_label)
            except Exception as e:
                logger.error("Failed to load experiment from %s: %s", exp_dir, e)

    if not experiment_data:
        logger.warning("No experiment results found. Run run_matrix.py first.")
        return

    logger.info("Successfully loaded %d experiment(s).", len(experiment_data))

    # Define outputs
    figures_out = Path("research/papers/figures")
    tables_out = Path("research/papers/tables")
    figures_out.mkdir(parents=True, exist_ok=True)
    tables_out.mkdir(parents=True, exist_ok=True)

    # 3. Generate figures
    if not args.tables_only:
        logger.info("Generating publication figures...")
        fig_paths = generate_all_figures(experiment_data, figures_out)
        logger.info("Generated %d figures in: %s", len(fig_paths), figures_out)
        for p in fig_paths:
            logger.info("  Saved figure: %s", p.name)

    # 4. Generate tables
    if not args.figures_only:
        logger.info("Generating publication tables...")
        table_paths = save_tables(experiment_data, tables_out, hardware_profile)
        logger.info("Generated %d tables in: %s", len(table_paths), tables_out)
        for p in table_paths:
            logger.info("  Saved table: %s", p.name)

    logger.info("Analysis complete.")


if __name__ == "__main__":
    main()
