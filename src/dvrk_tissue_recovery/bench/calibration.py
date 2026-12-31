"""Fit and freeze the v5 observer's friction model from free-space sweeps.

    python -m dvrk_tissue_recovery.bench.calibration

Only this module connects the plant to the fit, and it hands over nothing but
CRTK observations. The seeds, sweep and acceptance rule are those of section
6.2 of docs/PREREGISTRATION_v5.md. One coefficient set serves every episode.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache
import json
from multiprocessing import get_context
from os import cpu_count
from pathlib import Path

from ..contracts import CRTKObservation
from ..perception.observer import (
    SWEEP_SPEEDS_MPS, TRANSMISSION_UNCERTAINTY_N, FrictionModel, freespace_residual_N,
    freespace_sweep, identify_friction_from_freespace,
)

CALIBRATION_PATH = Path(__file__).with_name("friction_calibration_v5.json")
FIT_SEEDS = {"fast": range(4000, 4040)}
VALIDATION_SEEDS = {"fast": range(4040, 4060), "hires": range(4500, 4520)}
STROKE_M = .010


class FreespaceRig:
    """The real plant behind its CRTK commands, with unused sensors idle.

    Skips camera rendering and scores contact once per command. Neither
    changes the dynamics or the joint readings.
    """

    def __init__(self, plant_model: str = "mismatched", tissue_mode: str = "fast"):
        from ..sim import DVRKTissueEnv

        self.env = env = DVRKTissueEnv(tissue_mode, plant_model=plant_model)
        edge = env._observe().visual_edge
        env._vision = lambda time: replace(edge, timestamp=time)
        score = env.evaluator.update
        env.evaluator.update = lambda closing, dt: None if dt else score(closing, dt)

    def reset(self, *, seed: int) -> CRTKObservation:
        return self.env.reset(seed=seed)

    def step_cartesian_velocity(self, velocity, jaw) -> CRTKObservation:
        obs = self.env.step_cartesian_velocity(velocity, jaw)
        # A guard on the experiment, never an input to the fit.
        if self.env.evaluator.traction_N:
            raise RuntimeError("The free-space sweep touched the tissue")
        return obs

    def close(self) -> None:
        self.env.close()


def record_sweep(plant_model: str, tissue_mode: str, seed: int, *,
                 speeds_mps=SWEEP_SPEEDS_MPS, stroke_m: float = STROKE_M):
    rig = FreespaceRig(plant_model, tissue_mode)
    try:
        return freespace_sweep(rig, seed, speeds_mps=speeds_mps, stroke_m=stroke_m)
    finally:
        rig.close()


def fit_and_validate(fit_runs, validation_runs) -> tuple[FrictionModel, dict[str, float]]:
    """Fit on one set of installations and accept on another.

    The observer's friction allowance widens to the validation residual if that
    is larger. Reject a fit that does not beat the v4 constants.
    """
    friction = identify_friction_from_freespace(fit_runs)
    noise = friction.current_std_N
    residuals = {
        "calibrated_N": freespace_residual_N(validation_runs, friction, current_std_N=noise),
        "v4_constants_N": freespace_residual_N(validation_runs, current_std_N=noise),
    }
    if not residuals["calibrated_N"] < residuals["v4_constants_N"]:
        raise RuntimeError(f"Calibration rejected, keep the v4 constants: {residuals}")
    allowance = max(TRANSMISSION_UNCERTAINTY_N, residuals["calibrated_N"])
    return replace(friction, uncertainty_N=allowance), residuals


@lru_cache
def load_calibration(plant_model: str = "mismatched") -> FrictionModel:
    """The frozen fit. It describes only the plant it was recorded on."""
    report = json.loads(CALIBRATION_PATH.read_text())
    if report["plant_model"] != plant_model:
        raise ValueError(f"No frozen calibration for the {plant_model!r} plant")
    return FrictionModel(**report["friction"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CALIBRATION_PATH)
    parser.add_argument("--workers", type=int, default=min(8, cpu_count() or 1))
    args = parser.parse_args(argv)
    plant = "mismatched"
    fit, validation = ([(mesh, seed) for mesh, seeds in split.items() for seed in seeds]
                       for split in (FIT_SEEDS, VALIDATION_SEEDS))
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        runs = list(pool.map(record_sweep, [plant] * len(fit + validation),
                             *zip(*fit, *validation)))
    friction, residuals = fit_and_validate(runs[:len(fit)], runs[len(fit):])
    ranges = {name: {mesh: [seeds.start, seeds.stop - 1] for mesh, seeds in split.items()}
              for name, split in (("fit_seeds", FIT_SEEDS), ("validation_seeds", VALIDATION_SEEDS))}
    report = dict(
        plant_model=plant, inputs="CRTK joint position, velocity and motor effort, open jaws",
        **ranges, speeds_mps=list(SWEEP_SPEEDS_MPS), stroke_m=STROKE_M,
        validation_residual=residuals, friction=asdict(friction))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
