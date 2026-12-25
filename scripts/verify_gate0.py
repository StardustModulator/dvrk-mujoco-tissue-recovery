#!/usr/bin/env python3
"""Verify Gate 0 v2 contact mechanics and vessel steering in MuJoCo."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco as mj
import numpy as np

from dvrk_tissue_recovery.bench.gate0 import check_steering
from dvrk_tissue_recovery.frames import proof
from dvrk_tissue_recovery.sim.arm import check_arm, require
from dvrk_tissue_recovery.sim.scene import DX, DY, MASS, NX, NY, THICKNESS, WET, YIELD, Specimen
from dvrk_tissue_recovery.sim.trial import MODES, PENETRATION_LIMIT_MM, Trial, check_plastic_units

OUTPUT = ROOT / "gate0_results.json"


def verify(results, seeds):
    require(mj.__version__ == "4.2.0", f"Expected MuJoCo 4.2.0, got {mj.__version__}")
    results["arm"] = check_arm()
    results["plastic_units_test"] = check_plastic_units()
    print("Arm sweeps passed. Running the three nominal contact experiments.", flush=True)
    specimen = Specimen()
    results["tissue"] = dict(**asdict(specimen), grid=[NX, NY], vertices=NX*NY,
                             spacing_m=[DX, DY], thickness_m=THICKNESS, mass_kg=MASS,
                             stretch_yield=YIELD, wet_mu=WET, poisson=.3, damping_s=.005,
                             penetration_limit_mm=PENETRATION_LIMIT_MM)
    nominal = results["nominal"] = {}
    frames = results["frames"] = []
    for mode in MODES:
        trial = Trial(specimen, mode, detailed=True)
        results["dt_s"] = trial.dt
        results["nplastic"] = trial.m.nplastic
        result = nominal[mode] = trial.run()
        require(result["passed"], f"Nominal {mode} failed {result['checks']}")
        frames.extend(proof(trial, result, ROOT))
    # A matching load at the same commanded displacement is the transfer
    # check. Local strain peaks may differ under mesh refinement.
    refined = results["hires"] = {}
    for mode in MODES:
        trial = Trial(specimen, mode, tissue_mode="hires")
        results["hires_vertices"] = trial.m.nflexvert
        results["hires_stretch_yield"] = float(trial.m.flex_yield[0, 0])
        result = refined[mode] = trial.run()
        require(result["passed"], f"Refined {mode} failed {result['checks']}")
    dry = nominal["elastic"]
    require(2.5 <= dry["hold_traction_N"] <= 3., "Nominal grip failed the 2.5–3 N hold")
    require(abs(refined["elastic"]["hold_traction_N"]/dry["hold_traction_N"] - 1) < .1,
            "Refined traction differs by over 10%")
    onset = [row["plastic"]["first_yield"]["extension_mm"] for row in (nominal, refined)]
    require(min(onset) > 15 and abs(onset[0] - onset[1]) < 1,
            f"Expected comparable first yield beyond the elastic stroke, got {onset} mm")
    wet = results["wet_low"] = Trial(specimen, "slip", wet_mu=.12).run()
    require(wet["passed"], f"Lower wet friction failed {wet['checks']}")
    results["steering"] = check_steering(render=True, root=ROOT)
    frames.append(results["steering"]["frame"])
    require(len(frames) == 5, "Incomplete render set")
    print("Both meshes, wet friction endpoints and CBF steering passed.", flush=True)

    rows = results["randomized_trials"] = []
    for seed in range(1, seeds + 1):
        specimen = Specimen.randomized(seed)
        row = dict(seed=seed, specimen=asdict(specimen))
        rows.append(row)
        for mode in MODES:
            row[mode] = Trial(specimen, mode).run()
        failed = [mode for mode in MODES if not row[mode]["passed"]]
        print(f"Seed {seed}/{seeds}  " + (f"failed {failed}" if failed else "passed"), flush=True)
    counts = {mode: sum(row[mode]["passed"] for row in rows) for mode in MODES}
    paired = sum(row["elastic"]["passed"] and row["slip"]["passed"] for row in rows)
    # Only loaded holds contribute to this benchmark. Exclude logging, rendering,
    # building models, opening the jaws and the contact-free wet phase.
    holds = [row["elastic"] for row in rows if row["elastic"]["passed"]]
    steps = sum(h["hold_steps"] for h in holds)
    seconds = sum(h["hold_wall_s"] for h in holds)
    sps = steps/seconds if seconds else 0.
    trials = [row[mode] for row in [nominal, refined, *rows] for mode in MODES] + [wet]
    results["reliability"] = dict(
        seeds=seeds, successes=counts, paired_hold_and_slip_successes=paired,
        success_rates={mode: n/seeds for mode, n in counts.items()},
        total_runs_including_nominal=len(trials),
        total_coupled_steps=sum(r["steps"] for r in trials),
        nonfinite_runs=sum(r["nan_or_inf"] for r in trials),
        warning_count=sum(r["warnings"] for r in trials),
        max_penetration_mm=max(r["max_penetration_mm"] for r in trials),
        worst_final_100ms_range_mm=max(r["final_100ms_range_mm"] for r in trials),
        max_mimic_rad=max(r["max_mimic_rad"] for r in trials),
        wet_min_slide_in_contact_mm=min(row["slip"]["sliding_to_last_contact_mm"] for row in rows),
        worst_abs_elastic_set=max(abs(row["elastic"]["permanent_set_fraction"]) for row in rows),
        min_plastic_set=min(row["plastic"]["permanent_set_fraction"] for row in rows),
        hold_steps=steps, hold_wall_s=seconds, hold_steps_per_s=sps,
        hold_rtf=sps*results["dt_s"])
    require(min(*counts.values(), paired) >= .90*seeds, f"Reliability below 90% {counts}")
    results["passed"] = True


def summary(r):
    arm, rel = r["arm"], r["reliability"]
    fk, dyn = arm["fk"], arm["dynamic"]
    e, w, p = (r["nominal"][mode] for mode in MODES)
    f1, f2 = e["samples"]["pinch"]["normal_N"]
    print(f"""
HARD GATE 0 v2   PASS     MuJoCo {mj.__version__}   {r['renderer']}   {len(r['frames'])} PNGs
PSM  {arm['moving_mass_kg']:.9f} kg moving, link inertias OK, self-collision ON
     {arm['collision_geoms']} active shapes, {len(arm['excluded_pairs'])} adjacent exclusions, {arm['mimics']} mimics, neq_grasp={arm['neq_grasp']}, welds={arm['welds']}, connects={arm['connects']}
     Effort caps in Nm (insertion in N)  {arm['effort_limits_Nm_or_N']}
FK   {fk['samples']} poses, max shaft / cannula RCM {fk['shaft_rcm_max_mm']:.12g} / {fk['cannula_rcm_max_mm']:.12g} mm
Step {dyn['samples']} steps, RCM {dyn['shaft_rcm_max_mm']:.12g} / {dyn['cannula_rcm_max_mm']:.12g} mm, max mimic {dyn['mimic_max_rad']:.5g} rad
     Max self-penetration {max(fk['max_self_penetration_mm'], dyn['max_self_penetration_mm']):.3g} mm
Flap {NX*NY} vertices, E={r['tissue']['young_Pa']:.0f} Pa, yield={YIELD}, pinch {f1:.5f} / {f2:.5f} N
Elastic  {e['hold_traction_N']:.6f} N fast / {r['hires']['elastic']['hold_traction_N']:.6f} N hires
         {e['stretch_mm']:.5f} mm, recovered {e['recovered_mm']:.5f} mm, set {e['permanent_set_fraction']:z.5%}, peak plastic strain {e['plastic_max']:.5g}
Vessel   minimum clearance {r['steering']['straight']['min_clearance_mm']:.6f} mm naive / {r['steering']['cbf']['min_clearance_mm']:.6f} mm CBF
Wet      mu {r['tissue']['mu']} -> {w['observed_wet_mu']}, slide {w['sliding_to_last_contact_mm']:.4f} mm to last contact at +{w['last_contact_after_drop_s']*1000:.1f} ms
         {w['slip_mm']:.4f} mm total relative travel, {sum(w['samples']['hold']['contacts'])} contacts, peak plastic strain {w['plastic_max']:.5g}
Plastic  {p['stretch_mm']:.4f} mm, peak plastic strain {p['plastic_max']:.6f} (raw {p['plastic_max_raw_m2']:.6g} m²)
         Residual {p['residual_mm']:.4f} mm, set {p['permanent_set_fraction']:.3%}
Seeds    {rel['successes']} of {rel['seeds']}, paired hold + slip {rel['paired_hold_and_slip_successes']}/{rel['seeds']}
All runs {rel['total_coupled_steps']} steps, {rel['nonfinite_runs']} nonfinite runs, {rel['warning_count']} warnings, max penetration {rel['max_penetration_mm']:.5f} mm
Loaded elastic holds  {rel['hold_steps_per_s']:.1f} steps/s, RTF {rel['hold_rtf']:.3f} at {r['dt_s']*1000:g} ms
{OUTPUT}""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=12, help="number of paired seeds, minimum 10")
    args = parser.parse_args()
    if args.seeds < 10:
        parser.error("Gate 0 requires at least 10 randomized seeds")
    results = dict(gate_version=2, passed=False, python=platform.python_version(), mujoco=mj.__version__,
                   numpy=np.__version__, renderer=os.environ["MUJOCO_GL"])
    try:
        verify(results, args.seeds)
    except Exception as exc:
        results["error"] = str(exc)
        raise
    finally:
        OUTPUT.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    summary(results)


if __name__ == "__main__":
    main()
