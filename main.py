from __future__ import annotations

import argparse
import logging
from typing import Callable, Dict, List, Sequence

from src.data_producer import ingest
from src.feature_engineering import run as run_feature_engineering
from src.training_pipeline import train
from src.inference_pipeline import run as run_inference
from src.visualization_app import render


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


STEPS: Dict[str, tuple[str, Callable[[], None]]] = {
    "ingest": ("Data ingestion", ingest),
    "features": ("Feature engineering", run_feature_engineering),
    "train": ("Model training", train),
    "inference": ("Inference", run_inference),
    "visualization": ("Visualization", render),
}


def _execute_step(name: str, func: Callable[[], None]) -> None:
    logging.info("Starting step: %s", name)
    func()
    logging.info("Completed step: %s", name)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Tesla ML pipeline steps.")
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=list(STEPS.keys()),
        help="Subset of steps to run (default: all in canonical order).",
    )
    parser.add_argument(
        "--skip-visualization",
        action="store_true",
        help="Skip visualization stage (useful for headless/batch runs).",
    )
    return parser.parse_args()


def _resolve_steps(selected: Sequence[str] | None, skip_visualization: bool) -> List[str]:
    base = list(STEPS.keys()) if not selected else [step for step in selected if step in STEPS]
    ordered = list(dict.fromkeys(base))
    if skip_visualization and "visualization" in ordered:
        ordered.remove("visualization")
    return ordered


def main() -> None:
    args = _parse_args()
    steps = _resolve_steps(args.steps, args.skip_visualization)
    if not steps:
        logging.warning("No steps selected; exiting.")
        return

    for step in steps:
        name, func = STEPS[step]
        try:
            _execute_step(name, func)
        except Exception as exc:  # noqa: BLE001
            logging.exception("Pipeline step failed: %s", name)
            raise SystemExit(1) from exc

    logging.info("Pipeline completed successfully for steps: %s", ", ".join(steps))


if __name__ == "__main__":
    main()
