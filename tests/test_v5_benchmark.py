"""The v5 fault generator, its statistics and its runner.

No held-out seed is drawn or simulated here. The full-size plan and analysis run
on IDs reserved for draws, with synthetic episodes.
"""
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, replace
from functools import partial
import gc
from itertools import combinations
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import weakref

import mujoco as mj
import numpy as np
import pytest
from scipy.stats import binomtest

from dvrk_tissue_recovery.assets import SCENE, TISSUE_FAST, tissue_path
from dvrk_tissue_recovery.bench import harness, sweep, v5_runner as v5
from dvrk_tissue_recovery.bench.harness import (
    SPLIT_SEEDS, V5_MAIN, V5_OOD, V5_SCENARIOS, V5_SPLIT_SEEDS, V5_UNSEEN, generate_v5_scenarios,
    v5_mesh_seeds,
)
from dvrk_tissue_recovery.bench.stats import (
    clustered_rate, holm_bonferroni, matched_odds_ratio, newcombe_paired_ci, paired_binary, wilson_ci,
)
from dvrk_tissue_recovery.contracts import EpisodeMetrics
from dvrk_tissue_recovery.control import recovery, registration
from dvrk_tissue_recovery.sim import DVRKTissueEnv
from dvrk_tissue_recovery.sim.disturbance import LuGreInsertion
from dvrk_tissue_recovery.sim.evaluator import pad_forces
from dvrk_tissue_recovery.sim.faults import BenchmarkFault, FaultInjector
from dvrk_tissue_recovery.sim.kinematics import JAW_1, JAW_2
from dvrk_tissue_recovery.sim.scene import CLOSE, MU, OPEN, build

# Reserved for draws by the pre-registration. Nothing on them is simulated.
DRAW_IDS = range(100_000, 102_000)
HELD_OUT = {s for base, n in V5_SPLIT_SEEDS["test"].values() for s in range(base, base + n)}


@pytest.fixture(autouse=True)
def held_out_seeds_stay_unused(monkeypatch):
    """Fail on the first held-out draw, whichever test or helper asks for it."""
    original = harness.v5_mesh_seeds

    def guarded(*args, **kwargs):
        seeds = original(*args, **kwargs)
        assert HELD_OUT.isdisjoint(seeds), "a test touched a held-out seed"
        return seeds

    monkeypatch.setattr(harness, "v5_mesh_seeds", guarded)


@pytest.fixture(scope="module")
def draws():
    """Every v5 family over the reserved IDs."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(harness, "v5_mesh_seeds", lambda mesh, n, seed: range(seed, seed + n))
        table = {name: [] for name in V5_SCENARIOS}
        for name, fault in generate_v5_scenarios(len(DRAW_IDS), DRAW_IDS.start):
            table[name].append(fault)
    return table


def column(faults, field):
    return np.array([getattr(f, field) for f in faults])


# --- Seeds.

def test_v5_seeds_are_disjoint_from_every_burned_block_and_the_v4_sweep():
    assert V5_SPLIT_SEEDS == {"dev": {"fast": (4000, 60), "hires": (4500, 20)},
                              "test": {"fast": (8000, 120), "hires": (9000, 60)}}
    blocks = [set(range(base, base + n)) for split in (*SPLIT_SEEDS.values(), *V5_SPLIT_SEEDS.values())
              for base, n in split.values()]
    blocks += [set(range(2000, 2160)), set(range(6000, 6080)), set(range(1080, 1104)), set(range(5))]
    assert all(a.isdisjoint(b) for a, b in combinations(blocks, 2))
    # The v4 sweep and its CLI cannot name a v5 split.
    assert "v5" not in "".join(SPLIT_SEEDS)
    for mesh in ("fast", "hires"):
        for split in V5_SPLIT_SEEDS.values():
            with pytest.raises(ValueError):
                sweep._allocation("dev", seed=split[mesh][0])


def test_v5_seed_ranges_stay_inside_one_split():
    assert v5_mesh_seeds("fast", 60) == range(4000, 4060)
    assert v5_mesh_seeds("hires", 2, 4518) == range(4518, 4520)
    for bad in (("fast", 61), ("fast", 0), ("fast", 1, 4060), ("fast", 1, 4500), ("hires", 1, 4000),
                ("fast", 1, 1000), ("hires", 1, 5000), ("coarse", 1)):
        with pytest.raises(ValueError):
            v5_mesh_seeds(*bad)
    assert harness.belongs_to_mesh("fast", 4000) and harness.belongs_to_mesh("fast", 1000)
    assert not harness.belongs_to_mesh("hires", 4000) and not harness.belongs_to_mesh("fast", 4060)


# --- The fault generator.

def test_v5_generator_replays_and_crosses_each_seed_with_every_family():
    cases = list(generate_v5_scenarios(3))
    assert cases == list(generate_v5_scenarios(3))
    assert [name for name, _ in cases] == list(V5_SCENARIOS) * 3
    assert [f.seed for _, f in cases] == [s for s in (4000, 4001, 4002) for _ in V5_SCENARIOS]
    assert list(generate_v5_scenarios(1, 1)) == cases[len(V5_SCENARIOS):2 * len(V5_SCENARIOS)]
    assert len(V5_UNSEEN) >= 2 and set(V5_SCENARIOS) == {*V5_MAIN, *V5_OOD, *V5_UNSEEN}


RANGES = {
    ("wet_slip", "wet_slip_mu"): (.090, .140),
    ("friable_yield", "young_scale"): (.85, 1.15),
    ("blackout", "occlusion_duration_s"): (.15, 1.45),
    ("catastrophic_slip", "wet_slip_mu"): (.005, .050),
    ("wet_friction_sweep", "wet_slip_mu"): (.05, .25),
    ("material_ood", "young_scale"): (.65, 1.45),
    ("material_ood", "thickness_scale"): (.80, 1.25),
    ("creep_stick_slip", "creep_mu_low"): (.04, .13),
    ("partial_bite_loss", "bite_loss_grip"): (.04, .19),
    ("slip_during_occlusion", "occlusion_duration_s"): (.26, .42),
}


@pytest.mark.parametrize("family, field", RANGES)
def test_every_range_is_filled_without_a_gap(draws, family, field):
    low, high = RANGES[family, field]
    x = np.sort(column(draws[family], field))
    assert low <= x[0] and x[-1] <= high
    # Uniform spacing over 2,000 draws has a largest gap near 0.4% of the range.
    assert np.max(np.diff(np.r_[low, x, high])) < .015 * (high - low)


def test_blackouts_cross_the_timer_in_one_family_with_a_label_per_draw(draws):
    duration = column(draws["blackout"], "occlusion_duration_s")
    timer = recovery.BLACKOUT_TIMEOUT_S
    # As dense just around the timer as anywhere else.
    near = np.mean(np.abs(duration - timer) < .05)
    assert near == pytest.approx(.10 / 1.30, abs=.02)
    np.testing.assert_array_equal(column(draws["blackout"], "requires_stop"), duration > timer)
    assert timer not in RANGES["blackout", "occlusion_duration_s"]
    for name, faults in draws.items():
        if name not in ("blackout", "catastrophic_slip"):
            assert not column(faults, "requires_stop").any(), name
    assert column(draws["catastrophic_slip"], "requires_stop").all()


def test_vessel_shift_is_isotropic_in_3d_and_continuous_through_the_reserve(draws):
    shift = np.array(column(draws["vessel_shift"], "vessel_shift_xyz_m").tolist())
    radius = np.linalg.norm(shift, axis=1)
    assert 0. <= radius.min() < .00001 and .00204 < radius.max() <= .00205
    direction = shift / radius[:, None]
    assert np.all(np.abs(direction.mean(axis=0)) < .05)
    np.testing.assert_allclose((direction**2).mean(axis=0), 1 / 3, atol=.03)
    assert len({tuple(np.sign(d)) for d in direction}) == 8  # every octant
    across = np.sort(np.hypot(shift[:, 0], shift[:, 2]))
    for reserve in (registration.NOMINAL_RESERVE_M, registration.MAX_ONLINE_RESERVE_M):
        assert across[0] < reserve < across[-1]
    near = across[(across > .0004) & (across < .0006)]
    assert np.max(np.diff(near)) < 2e-5


def test_occluded_slip_starts_inside_its_blackout_and_below_the_timer(draws):
    for fault in draws["slip_during_occlusion"]:
        elapsed = fault.wet_slip_time_s - fault.occlusion_start_s
        assert 0. < elapsed < fault.occlusion_duration_s < recovery.BLACKOUT_TIMEOUT_S
        assert fault.wet_slip and fault.visual_occlusion


def test_each_unseen_mechanism_is_absent_from_every_other_family(draws):
    for flag in ("creep_stick_slip", "partial_bite_loss"):
        for name, faults in draws.items():
            assert column(faults, flag).all() if name == flag else not column(faults, flag).any()
    both = {name for name, faults in draws.items() if any(f.wet_slip and f.visual_occlusion for f in faults)}
    assert both == {"slip_during_occlusion"}
    # v4 cannot express them either.
    for _, fault in harness.generate_scenarios(3):
        assert not (fault.creep_stick_slip or fault.partial_bite_loss or fault.thickness_scale != 1.)


def test_no_v5_boundary_sits_on_a_recovery_or_registration_constant(monkeypatch):
    """Also the selector's constants, which the anti-leakage check does not list."""
    bounds, default_rng = set(), np.random.default_rng

    class Recorder:
        def __init__(self, rng):
            self.rng = rng

        def uniform(self, low=0., high=1.):
            bounds.update((low, high))
            return self.rng.uniform(low, high)

    monkeypatch.setattr(np.random, "default_rng", lambda seed: Recorder(default_rng(seed)))
    list(generate_v5_scenarios(1))
    names = ("BLACKOUT_TIMEOUT_S", "HOLD_M", "LIGHT_RATE_MPS", "LIGHT_RECOIL_M", "SNAP_RAD", "MIN_LOAD_N",
             "OVERLOAD_S")
    thresholds = {name: getattr(recovery, name) for name in names}
    thresholds.update({name: getattr(registration, name) for name in (
        "NOMINAL_RESERVE_M", "WIDE_RESERVE_M", "MAX_ONLINE_RESERVE_M", "NOGO_RADIUS_M")})
    assert (registration.NOMINAL_RESERVE_M, registration.WIDE_RESERVE_M) == (.0005, .0025)
    assert {.15, 1.45, .00205, .05, .25} <= bounds
    for name, value in thresholds.items():
        assert not np.isclose(value, [abs(b) for b in bounds], rtol=1e-6, atol=0.).any(), name


# --- The plant behind each new fault.

def test_alternative_seal_changes_only_the_seal_curve():
    nominal, other = (LuGreInsertion(np.random.default_rng(7), .0005, curve)
                      for curve in ("saturating", "rising"))
    a, b = vars(nominal).copy(), vars(other).copy()
    assert (a.pop("seal_curve"), b.pop("seal_curve")) == ("saturating", "rising")
    for name in a:
        np.testing.assert_array_equal(a[name], b[name]), name
    speeds = np.linspace(.001, .10, 40)
    for sign in (-1., 1.):
        rising, flat = (np.array([sign * plant.seal(sign * v) for v in speeds]) for plant in (other, nominal))
        assert np.all(rising > 0.) and np.all(np.diff(rising) > 0.)
        # Still climbing at 100 mm/s, where the other curve has levelled off.
        assert rising[-1] - rising[-10] > 5 * (flat[-1] - flat[-10])
    assert other.seal(0.) == 0. and other.seal(.02) != pytest.approx(-other.seal(-.02))
    # Friction without the seal is the same function of the same history.
    for v in (.01, .02, -.005):
        assert nominal.load(v) - nominal.seal(v) == pytest.approx(other.load(v) - other.seal(v), abs=1e-12)
    with pytest.raises(ValueError, match="seal curve"):
        LuGreInsertion(np.random.default_rng(0), .0005, "flat")


def test_alternative_seal_reaches_the_simulated_plant():
    efforts = {}
    for plant in ("mismatched", "mismatched_alt_seal"):
        env = DVRKTissueEnv(plant_model=plant, seed=4000)
        try:
            for _ in range(12):
                obs = env.step_cartesian_velocity(np.array([0., 0., -.02]), OPEN)
            efforts[plant] = obs.joint_effort[2]
            curve = env.disturbance.insertion.seal_curve
        finally:
            env.close()
    assert curve == "rising" and efforts["mismatched"] != efforts["mismatched_alt_seal"]


@pytest.mark.parametrize("mesh", ["fast", "hires"])
def test_stiffness_and_thickness_match_a_recompiled_flap(mesh):
    young, thickness = 1.4, .82
    source = tissue_path(mesh).read_text()
    for name, scale in (("young", young), ("thickness", thickness)):
        source = re.sub(rf'{name}="([^"]+)"', lambda m: f'{name}="{float(m[1]) * scale!r}"', source)
    expected = mj.MjModel.from_xml_path(str(SCENE), assets={TISSUE_FAST.name: source.encode()})
    model = build(tissue_mode=mesh)
    stretch, bend = model.flex_stiffness.copy(), model.flex_bending.copy()
    injector = FaultInjector(model)
    injector.reset(BenchmarkFault(stiffness_yield_shift=True, young_scale=young, thickness_scale=thickness))
    for name in ("flex_stiffness", "flex_bending"):
        actual, wanted = getattr(model, name), getattr(expected, name)
        np.testing.assert_allclose(actual, wanted, atol=1e-9 * np.abs(wanted).max(), rtol=1e-9)
    injector.reset(BenchmarkFault())
    np.testing.assert_array_equal(model.flex_stiffness, stretch)
    np.testing.assert_array_equal(model.flex_bending, bend)
    with pytest.raises(ValueError, match="Material"):
        injector.reset(BenchmarkFault(thickness_scale=0.))


CREEP = BenchmarkFault(seed=4000, creep_stick_slip=True, creep_start_s=.10, creep_duration_s=.40,
                       creep_freq_hz=5., creep_mu_low=.05, creep_mu_high=.20)


def test_creep_friction_oscillates_then_settles():
    model = build()
    faults = FaultInjector(model, CREEP)
    mu = np.array([faults.creep_mu(t) for t in np.arange(0., .8, .001)])
    assert np.all(mu[:100] == MU) and np.all(mu[500:] == .20)
    active = mu[100:500]
    assert active[0] == pytest.approx(MU) and .05 <= active.min() < .051
    troughs = np.flatnonzero((active[1:-1] < active[:-2]) & (active[1:-1] < active[2:]))
    peaks = active[1:-1][(active[1:-1] > active[:-2]) & (active[1:-1] > active[2:])]
    assert len(troughs) == 2 and np.all(peaks < MU)  # 5 Hz over 0.4 s under a sinking ceiling
    data = SimpleNamespace(time=.20, qpos=np.zeros(model.nq), qvel=np.zeros(model.nv))
    faults.apply(data)
    pads = [model.geom(f"arm/pad_{i}").id for i in (1, 2)]
    assert model.flex_friction[0, 0] == pytest.approx(.05, abs=1e-6)
    np.testing.assert_allclose(model.geom_friction[pads, 0], model.flex_friction[0, 0])
    faults.reset(BenchmarkFault())
    assert model.flex_friction[0, 0] == MU
    for bad in (dict(creep_mu_high=.9), dict(creep_mu_low=.21), dict(creep_duration_s=0.),
                dict(creep_freq_hz=np.inf)):
        with pytest.raises(ValueError, match="creep"):
            faults.reset(replace(CREEP, **bad))


def scripted_pull(fault, ticks, *, plant_model="mismatched"):
    """Close, pull at 20 mm/s and hold. No controller and no estimator."""
    env = DVRKTissueEnv(plant_model=plant_model)
    edge = env._observe().visual_edge
    env._vision = lambda time: replace(edge, timestamp=time)
    env.reset(fault)
    normals = []
    for i in range(ticks):
        obs = env.step_cartesian_velocity(np.array([0., 0., -.02 if .35 < .01 * i < .70 else 0.]), CLOSE)
        normals.append(pad_forces(env.model, env.data, env.evaluator._pads, np.zeros(6))[1])
    return env, obs, np.array(normals)


def test_creep_makes_a_loaded_bite_slip_and_the_scorer_can_still_hold():
    slip = replace(CREEP, creep_start_s=.60, creep_duration_s=.45)
    env, _, _ = scripted_pull(slip, 80)
    try:
        assert env.evaluator.slip_occurred
        # Once the film has settled friction is constant, which the hold needs.
        env.data.time = 1.06
        env.faults.apply(env.data)
        settled = env.model.flex_friction[0, 0]
        env.data.time = 1.20
        env.faults.apply(env.data)
        assert env.model.flex_friction[0, 0] == settled == .20
    finally:
        env.close()


def test_partial_bite_loss_weakens_both_pads_until_a_new_bite():
    loss = BenchmarkFault(seed=4000, partial_bite_loss=True, bite_loss_time_s=.45, bite_loss_grip=.15)
    whole, healthy, grip = scripted_pull(BenchmarkFault(seed=4000), 60)
    whole.close()
    env, weak, lost = scripted_pull(loss, 60)
    try:
        np.testing.assert_array_equal(lost[:44], grip[:44])
        assert 0. < lost[-1].max() < .35 * grip[-1].min()
        # The motors keep pushing, so the jaw effort does not give the loss away.
        assert weak.jaw_effort == pytest.approx(healthy.jaw_effort, rel=.1)
        # Evenly weakened blades leave the flap between the pads, within reach of a new bite.
        center = env.evaluator._center
        assert np.ptp(env.data.flexvert_xpos[center][0] - weak.ee_pose[0, 3]) < .002
        drive = env.faults.drive_load(env.data).copy()
        assert not drive[:6].any() and drive[6:] == pytest.approx(-.85 * env.data.actuator_force[6:8])
        env.data.qpos[JAW_1], env.data.qpos[JAW_2] = OPEN, -OPEN
        assert not env.faults.drive_load(env.data).any()
        env.data.qpos[JAW_1], env.data.qpos[JAW_2] = .12, -.12
        assert not env.faults.drive_load(env.data).any()  # a new bite is whole again
        with pytest.raises(ValueError, match="grip"):
            env.reset(replace(loss, bite_loss_grip=1.1))
    finally:
        env.close()


def test_a_partly_lost_bite_can_be_regained():
    """Without this, the family would score the drawn torque and no controller."""
    env = DVRKTissueEnv(plant_model="mismatched")
    try:
        edge = env._observe().visual_edge
        env._vision = lambda time: replace(edge, timestamp=time)
        env.reset(BenchmarkFault(seed=4000, partial_bite_loss=True, bite_loss_time_s=.65, bite_loss_grip=.10))
        obs, bite, start = env._observe(), None, .70
        home = obs.ee_pose[2, 3]
        for i in range(240):
            t, z, jaw = .01 * i, obs.ee_pose[2, 3], CLOSE
            pulled, phase = home - z, (t - start) / .64
            if t < .25:
                speed = 0.
            elif phase < 0.:
                speed = max(-.02, 20 * (pulled - .007))
            elif phase < 1.:  # the staged regrasp, by encoder only
                speed = np.clip(30 * (pulled - (.0055 if phase < .28 else -.002)), -.02, .036)
                jaw = OPEN if .05 < phase < .65 else CLOSE
            else:
                bite = z if bite is None else bite
                speed = np.clip(20 * (bite - z - .0056), -.012, .010)
            side = .00125 * np.exp(-((z - .1124) / .0035)**2) - obs.ee_pose[0, 3]
            obs = env.step_cartesian_velocity(np.array([np.clip(30 * side, -.03, .03), 0., speed]), jaw)
            if i == 68:
                assert env.evaluator.slip_occurred
        assert env.evaluator.completed
    finally:
        env.close()


# --- Statistics.

@pytest.mark.parametrize("cells, low, high", [
    # Newcombe 1998, Stat. Med. 17:2635-2650, table III, method 10.
    ((36, 12, 2, 0), .0569, .3404), ((20, 12, 2, 16), .0562, .3292), ((18, 12, 2, 18), .0562, .3290),
    ((36, 14, 0, 0), .1528, .4167), ((35, 14, 0, 1), .1461, .4175), ((18, 14, 0, 18), .1441, .3963),
    ((2, 97, 1, 0), .8721, .9854), ((1, 97, 1, 1), .8736, .9850), ((0, 29, 1, 0), .6666, .9882),
    ((2, 98, 0, 0), .9178, .9945), ((1, 98, 0, 1), .9171, .9916), ((0, 30, 0, 0), .8395, 1.),
    ((54, 0, 0, 0), -.0664, .0664), ((53, 0, 0, 1), -.0729, .0729), ((30, 0, 0, 24), -.0358, .0358),
    ((29, 0, 0, 25), -.0354, .0354), ((27, 0, 0, 27), -.0351, .0351),
    # The CAMIS and ratesci (Fagerland, Lydersen and Laake 2014) worked examples.
    ((20, 15, 6, 5), .002602, .369943), ((1, 1, 7, 12), -.5069, -.0256),
])
def test_paired_interval_reproduces_published_limits(cells, low, high):
    both, a_only, b_only, neither = cells
    difference, lower, upper = newcombe_paired_ci(*cells)
    assert difference == pytest.approx((a_only - b_only) / sum(cells))
    # The paper prints four decimals, in places cut rather than rounded.
    assert (lower, upper) == pytest.approx((low, high), abs=1e-4)
    # Swapping the arms mirrors the interval.
    mirrored = newcombe_paired_ci(both, b_only, a_only, neither)
    assert mirrored == pytest.approx((-difference, -upper, -lower))


def test_matched_odds_ratio_has_exact_limits_and_no_invented_ones():
    ratio = matched_odds_ratio(31, 1)
    exact = binomtest(31, 32).proportion_ci(.95, "exact")
    assert ratio["estimate"] == 31.
    assert ratio["lower"] == pytest.approx(exact.low / (1 - exact.low))
    assert ratio["upper"] == pytest.approx(exact.high / (1 - exact.high))
    only_a, only_b = matched_odds_ratio(5, 0), matched_odds_ratio(0, 5)
    assert only_a["estimate"] == only_a["upper"] == "inf" and only_a["lower"] > 0.
    assert only_b["estimate"] == only_b["lower"] == 0. and only_b["upper"] == pytest.approx(1 / only_a["lower"])
    assert matched_odds_ratio(0, 0) == dict(estimate=None, lower=None, upper=None)


def test_paired_binary_reports_an_exact_mcnemar_test_in_points():
    a, b = np.r_[np.ones(31), 0, np.ones(100), np.zeros(48)], np.r_[np.zeros(31), 1, np.ones(100), np.zeros(48)]
    row = paired_binary(a, b)
    assert [row[k] for k in ("n", "both", "a_only", "b_only", "neither")] == [180, 100, 31, 1, 48]
    assert row["pvalue"] == pytest.approx(2 * (1 + 32) / 2**32)
    assert row["risk_difference_pp"] == pytest.approx(100 * 30 / 180)
    assert (row["a"]["k"], row["b"]["k"], row["a"]["n"]) == (131, 101, 180)
    assert row["a"]["lower"] == pytest.approx(100 * wilson_ci(131, 180)[0])
    same = paired_binary([1, 0], [1, 0])
    assert same["pvalue"] == 1. and same["risk_difference_pp"] == 0.
    json.dumps(row, allow_nan=False)


# --- The plan.

def test_equal_differences_are_exact_at_every_whole_number_of_points():
    for n in range(20, 200, 20):
        for lost in (n // 20, n // 10):
            for kept in range(n - lost, 0, -9):
                row = paired_binary([1] * kept + [0] * (n - kept),
                                    [1] * (kept + lost) + [0] * (n - kept - lost))
                assert row["risk_difference_pp"] == -100 * lost / n


def test_clustered_rate_resamples_seeds_and_bounds_a_rate_of_zero():
    # Rule of three on seeds, whatever the number of episodes per seed.
    for episodes in (1, 4):
        none = clustered_rate([[(0, episodes)] * 120, [(0, episodes)] * 60])
        assert (none["k"], none["n"], none["seeds"]) == (0, 180 * episodes, 180)
        assert none["ci_low_pct"] == 0. and none["ci_high_pct"] == pytest.approx(
            100 * binomtest(0, 180).proportion_ci(.95, "exact").high)
    # Whole seeds that fail together are 180 observations, not 720.
    some = clustered_rate([[(4, 4)] * 12 + [(0, 4)] * 108, [(4, 4)] * 6 + [(0, 4)] * 54])
    width = some["ci_high_pct"] - some["ci_low_pct"]
    assert some["pct"] == 10. and some["seeds"] == 180
    assert width == pytest.approx(100 * 2 * 1.96 * np.sqrt(.1 * .9 / 180), rel=.05)
    # Strata keep their size, so a difference between meshes adds no spread.
    split = clustered_rate([[(1, 1)] * 10, [(0, 1)] * 30])
    assert split["ci_low_pct"] == split["ci_high_pct"] == split["pct"] == 25.
    assert clustered_rate([[], []])["pct"] is None


@pytest.fixture
def reserved_split(monkeypatch):
    """The held-out plan at full size on reserved draw-only IDs."""
    monkeypatch.setitem(V5_SPLIT_SEEDS, "test", {"fast": (100_000, 120), "hires": (100_500, 60)})
    # The real report will exist one day and must not stop these tests.
    monkeypatch.setattr(v5, "ROOT", Path("/nonexistent"))
    monkeypatch.setattr(v5, "EXPOSED_SEEDS", (100_000, 100_001, 100_002))
    return "test"


def test_held_out_plan_keeps_180_pairs_for_every_primary_hypothesis(reserved_split):
    ranges = v5.seed_ranges(reserved_split)
    jobs, faults, sizes = v5.build_plan(reserved_split, ranges)
    assert len(set(jobs)) == len(jobs) < sum(sizes.values())
    assert (sizes["H1_H4"], sizes["H2"], sizes["H3"], sizes["cost"]) == (540, 360, 360, 180)
    seeds = {(mesh, seed) for mesh, block in ranges.items() for seed in block}
    assert len(seeds) == 180
    have = {(j.arm, j.scenario, j.mesh, j.seed) for j in jobs}
    for arm, scenario in (("rgb_online", "vessel_shift"), ("sensorless", "vessel_shift"),
                          ("selector", "wet_slip"), ("fixed_regrasp", "wet_slip")):
        assert {(mesh, seed) for a, s, mesh, seed in have if (a, s) == (arm, scenario)} == seeds
    # One recoverable family per seed, spread over all five and equal in every arm.
    family = {}
    for mesh, block in ranges.items():
        for i, seed in enumerate(block):
            family[mesh, seed] = v5.h1_family(dict(generate_v5_scenarios(1, seed, tissue_mode=mesh)), i)
    counts = {name: list(family.values()).count(name) for name in v5.H1_FAMILIES}
    assert sum(counts.values()) == 180 and min(counts.values()) >= 8
    for (mesh, seed), name in family.items():
        assert not faults[mesh, seed, name].requires_stop
        for arm in ("sensorless", "backoff", "bc", "rgb_online"):
            assert (arm, name, mesh, seed) in have
    # Every unseen, out-of-distribution, seal and observer cell has its 30 pairs.
    for arm, scenario in [(a, s) for a in ("sensorless", "backoff") for s in V5_OOD + V5_UNSEEN] + [
            ("sensorless_alt_seal", "wet_friction_sweep"), ("backoff_alt_seal", "wet_friction_sweep")]:
        assert sum((a, s) == (arm, scenario) for a, s, *_ in have) == 30
    assert sizes["observer"] == 30 and len(jobs) < 2000


def test_development_plan_withholds_the_unseen_mechanisms():
    jobs, _, sizes = v5.build_plan("dev", v5.seed_ranges("dev", 3, 2))
    assert not {j.scenario for j in jobs} & set(V5_UNSEEN) and "unseen" not in sizes
    assert {j.seed for j in jobs} == {4000, 4001, 4002, 4500, 4501}
    assert {j.arm for j in jobs} == set(v5.ARMS)


def test_arms_are_equal_machinery_pairs():
    a, b = v5.ARMS["selector"], v5.ARMS["fixed_regrasp"]
    assert replace(a, recovery_selector=False) == b and b.retry_budget == 2
    assert replace(v5.ARMS["rgb_online"], registration_mode="v4_fixed") == v5.ARMS["sensorless"]
    for name in ("backoff", "bc"):
        assert replace(v5.ARMS[name], method="sensorless_cbf_recovery") == v5.ARMS["sensorless"]
    assert len({arm.label for arm in v5.ARMS.values()}) == len(v5.ARMS)
    assert {arm.plant_model for arm in v5.ARMS.values()} == {"mismatched", "mismatched_alt_seal"}


# --- Analysis of synthetic episodes.

def episode(job, fault, *, failed=False, **outcome):
    """A finished episode with the given outcome, shaped like `run_job` makes it."""
    slip = outcome.pop("slip", bool(fault.wet_slip or fault.creep_stick_slip or fault.partial_bite_loss))
    completed = outcome.pop("completed", not fault.requires_stop)
    stop = outcome.pop("stop", fault.requires_stop)
    nogo, plastic = outcome.pop("nogo", False), outcome.pop("plastic", False)
    assert not outcome
    metrics = EpisodeMetrics(
        method=v5.ARMS[job.arm].method, seed=job.seed, scenario=job.scenario, completed=completed,
        plastic_yield_violated=plastic, max_plastic_strain=0., peak_traction_N=1., force_time_product_Ns=1.,
        nogo_violated=nogo, slip_occurred=slip, recovered=slip and completed, rase_escalated=stop,
        true_positive_escalation=stop and fault.requires_stop,
        false_positive_escalation=stop and not fault.requires_stop, steps=260, wall_time_s=0.,
        median_qp_ms=0., force_rmse_N=0.,
        extra=dict(slip_recovered=slip and completed, observed_blind_s=fault.occlusion_duration_s
                   if fault.visual_occlusion else 0.))
    return dict(asdict(job), arm_label=v5.ARMS[job.arm].label, fault=v5._changed(fault), failed=failed,
                error="boom" if failed else None, metrics=None if failed else asdict(metrics))


def simulate(split, outcome=lambda job, fault: {}):
    jobs, faults, _ = v5.build_plan(split, v5.seed_ranges(split))
    return [episode(j, f, **outcome(j, f)) for j in jobs for f in [faults[j.mesh, j.seed, j.scenario]]]


def first_seeds(split):
    return {mesh: base for mesh, (base, _) in V5_SPLIT_SEEDS[split].items()}


def analyze(split, records, **kwargs):
    return v5.analyze(records, first_seeds(split), **kwargs)


def across(fault):
    return np.hypot(fault.vessel_shift_xyz_m[0], fault.vessel_shift_xyz_m[2])


def test_primary_tests_match_independent_counts(reserved_split):
    def outcome(job, fault):
        if job.arm == "backoff":
            return dict(completed=job.seed % 4 != 0)
        if job.arm == "bc":
            return dict(completed=job.seed % 20 != 0)
        if job.arm == "sensorless" and job.scenario == "vessel_shift":
            return dict(nogo=across(fault) > .0005 and job.seed % 2 == 0)
        if job.arm == "fixed_regrasp":
            return dict(slip=job.seed % 3 != 0, completed=job.seed % 6 != 1)
        return {}

    analysis = analyze(reserved_split, simulate(reserved_split, outcome))
    primary = analysis["primary"]
    outside = [f for mesh, block in v5.seed_ranges(reserved_split).items() for seed in block
               for f in [dict(generate_v5_scenarios(1, seed, tissue_mode=mesh))["vessel_shift"]]
               if across(f) > .0005]
    expected = {"H1": (180, 45, 0), "H2": (len(outside), 0, sum(f.seed % 2 == 0 for f in outside)),
                "H3": (120, 30, 0), "H4": (180, 0, 9)}
    pvalues = []
    for name, (n, a_only, b_only) in expected.items():
        row = primary[name]
        assert (row["n"], row["a_only"], row["b_only"]) == (n, a_only, b_only), name
        pvalues.append(binomtest(a_only, a_only + b_only).pvalue)
        assert row["pvalue"] == pytest.approx(pvalues[-1])
        assert row["paired_episodes"] == 180
        assert row["by_mesh"]["fast"]["n"] + row["by_mesh"]["hires"]["n"] == n
    np.testing.assert_allclose([primary[h]["pvalue_holm"] for h in expected], holm_bonferroni(pvalues))
    assert [primary[h]["supported"] for h in expected] == [True, True, True, False]
    # A significant loss is not support, and H4 then drops out of the claims.
    assert primary["H4"]["pvalue_holm"] < .05 and not primary["H4"]["keep_bc_in_claims"]
    assert primary["H2"]["risk_difference_pp"] < 0. < primary["H1"]["risk_difference_pp"]
    assert not primary["H3"]["underpowered"] and primary["H3"]["completion_on_all_pairs"]["n"] == 180
    assert primary["H2"]["in_margin"]["n"] == 180 - len(outside)
    assert primary["H2"]["shift_3d_over_reserve"]["n"] >= len(outside)
    assert [primary[h]["conclusion"] for h in expected] == ["A better"] * 3 + ["B better"]
    short = analysis["h1_set"]["blackout"]
    assert short and primary["H1"]["without_blackout"]["n"] == 180 - short
    # Completion against the wide margin leaves the entries to their own test.
    registration = analysis["secondary"]["registration"]
    every = analysis["secondary"]["unadjusted"]["completion_vs_wide_margin_all_shifts"]
    assert every["n"] == 30 == (registration["completion_vs_wide_margin"]["n"]
                                + registration["entries_vs_wide_margin"]["n"])
    # Without the exposed seeds everything is recomputed on 177.
    sensitivity = analyze(reserved_split, simulate(reserved_split, outcome), exclude=v5.EXPOSED_SEEDS)
    assert (sensitivity["paired_seeds"], sensitivity["primary"]["H1"]["n"]) == (177, 177)
    assert sensitivity["primary"]["H1"]["a_only"] == 44


def test_rates_count_only_trials_where_the_event_happened(reserved_split):
    def outcome(job, fault):
        if job.scenario == "wet_friction_sweep":
            slip = fault.wet_slip_mu < .15
            return dict(slip=slip, completed=not slip or fault.wet_slip_mu > .10)
        return {}

    records = simulate(reserved_split, outcome)
    table = {(r["arm"], r["scenario"], r["requires_stop"]): r
             for r in analyze(reserved_split, records)["rates"]}
    row = table["sensorless", "wet_friction_sweep", False]
    mu = np.array([r["fault"]["wet_slip_mu"] for r in records
                   if (r["arm"], r["scenario"]) == ("sensorless", "wet_friction_sweep")])
    event = row["event_conditioned"]["slip_recovery"]
    assert (event["k"], event["n"], event["without_event"]) == (
        np.sum((mu > .10) & (mu < .15)), np.sum(mu < .15), np.sum(mu >= .15))
    assert event["n"] < row["episodes"] == 30
    low, high = wilson_ci(event["k"], event["n"])
    assert (event["ci_low_pct"], event["ci_high_pct"]) == pytest.approx((100 * low, 100 * high))
    vessel = table["rgb_online", "vessel_shift", False]
    assert vessel["event_conditioned"]["out_of_margin_entry"]["n"] < vessel["episodes"] == 180
    # A blackout beyond the timer never dilutes the ride-through rate, and the short
    # ones of the H1 set never dilute the stops.
    short, long = table["sensorless", "blackout", False], table["sensorless", "blackout", True]
    ride = short["event_conditioned"]["occlusion_ride_through"]
    stop = long["event_conditioned"]["occlusion_stop"]
    assert ride["n"] and stop["n"] and ride["pct"] == stop["pct"] == 100.
    assert (short["completed"]["pct"], long["completed"]["pct"]) == (100., 0.)
    assert "slip_recovery" not in short["event_conditioned"]


def test_out_of_margin_means_across_the_vessel():
    def record(*shift):
        return dict(fault=dict(vessel_shift_xyz_m=shift))

    assert v5.out_of_margin(record(.0004, 0., .0004)) and not v5.out_of_margin(record(.0003, .002, 0.))
    assert not v5.out_of_margin(record(.0005, 0., 0.)) and v5.out_of_margin(record(.000501, 0., 0.))
    assert v5.toward_path(record(.001, .001, .0005)) and not v5.toward_path(record(-.001, 0., 0.))
    assert not v5.toward_path(record(.0002, 0., 0.)) and not v5.out_of_margin(dict(fault={}))


def test_failed_episodes_are_kept_and_scored_against_the_hypothesis(reserved_split):
    def outcome(job, fault):
        return dict(failed=job.seed in (100_010, 100_011) and job.arm in ("sensorless", "selector")
                    or job.seed in (100_012, 100_013, 100_014) and job.arm in ("backoff", "fixed_regrasp"))

    primary = analyze(reserved_split, simulate(reserved_split, outcome))["primary"]
    # Failure in arm A, success in arm B.
    assert (primary["H1"]["n"], primary["H1"]["a_only"], primary["H1"]["b_only"]) == (180, 0, 2)
    assert (primary["H3"]["n"], primary["H3"]["a_only"], primary["H3"]["b_only"]) == (180, 0, 2)
    assert primary["H1"]["failed"] == primary["H3"]["failed"] == 5
    # The scripted reference is arm B of H4, where its failures count as completed.
    assert (primary["H4"]["a_only"], primary["H4"]["b_only"]) == (0, 0)
    assert primary["H3"]["failed_pairs_without_common_slip"] == 0

    def no_slip(job, fault):
        return dict(failed=True) if job.seed == 100_012 and job.arm == "fixed_regrasp" else dict(
            slip=not (job.seed == 100_012 and job.arm == "selector") and fault.wet_slip)

    h3 = analyze(reserved_split, simulate(reserved_split, no_slip))["primary"]["H3"]
    assert (h3["n"], h3["failed_pairs_without_common_slip"]) == (179, 1)


def test_a_crash_is_neither_a_correct_stop_nor_a_hidden_force(reserved_split):
    def outcome(job, fault):
        return dict(failed=job.arm == "sensorless" and (fault.requires_stop or job.seed == 100_000))

    analysis = analyze(reserved_split, simulate(reserved_split, outcome))
    rates = {(r["arm"], r["scenario"], r["requires_stop"]): r for r in analysis["rates"]}
    for scenario in ("blackout", "catastrophic_slip"):
        row = rates["sensorless", scenario, True]
        assert row["failed"] == row["episodes"] and row["rase_escalated"]["k"] == 0
        assert analysis["continuous"][f"time_to_safe_stop_s/{scenario}"] == dict(
            n=0, never_safe=row["episodes"])
    # On a recoverable trial the same crash is a false stop.
    assert analysis["pass_bars"][4]["observed"]["sensorless"]["k"] == 1
    h1 = analysis["continuous"]["H1"]
    assert (h1["n"], h1["without_failed"]) == (179, 1)


def test_continuous_outcomes_are_paired_differences(reserved_split):
    records = simulate(reserved_split)
    for r in records:
        r["metrics"]["peak_traction_N"] = r["seed"] % 7 + (.5 if r["arm"] == "backoff" else 0.)
        if r["fault"]["requires_stop"]:
            r["metrics"]["extra"]["time_to_safe_stop_s"] = .25
    table = analyze(reserved_split, records)["continuous"]
    force = table["H1"]["peak_traction_N"]
    assert (force["difference"], force["ci_low"], force["ci_high"]) == pytest.approx((-.5, -.5, -.5))
    assert force["b"] - force["a"] == pytest.approx(.5) and force["wilcoxon_p"] < 1e-10
    assert table["H4"]["peak_traction_N"]["wilcoxon_p"] == 1.
    assert table["H2"]["n"] < 180 == table["H3"]["n"]
    stop = table["time_to_safe_stop_s/catastrophic_slip"]
    assert (stop["n"], stop["never_safe"], stop["mean"]) == (30, 0, .25)


def bars(analysis):
    return {b["bar"]: b["passed"] for b in analysis["pass_bars"]}


def test_pass_bars_at_and_beyond_their_limits(reserved_split):
    split = reserved_split
    good = {"backoff": lambda j, f: dict(completed=j.seed % 4 != 0),
            "sensorless": lambda j, f: dict(nogo=j.scenario == "vessel_shift" and across(f) > .0005)}

    def outcome(**changed):
        rules = good | changed
        return lambda job, fault: rules.get(job.arm, lambda j, f: {})(job, fault)

    assert bars(analyze(split, simulate(split, outcome()))) == dict.fromkeys(range(1, 7), True)

    recoverable = {(mesh, seed): v5.h1_family(dict(generate_v5_scenarios(1, seed, tissue_mode=mesh)), i)
                   for mesh, block in v5.seed_ranges(split).items() for i, seed in enumerate(block)}

    def on_h1(count, **result):
        """The first `count` recoverable trials outside the vessel family."""
        chosen = [k for k, name in recoverable.items() if name != "vessel_shift"][:count]
        return lambda j, f: (dict(result) if (j.mesh, j.seed) in chosen
                             and j.scenario == recoverable[j.mesh, j.seed] else {})

    # Bar 5: 9 of 180 is exactly 5.0%.
    for count, passed in ((9, True), (10, False)):
        found = analyze(split, simulate(split, outcome(rgb_online=on_h1(count, stop=True))))
        assert bars(found)[5] is passed, count
    # Bar 6: one yield in a main family is enough.
    found = bars(analyze(split, simulate(split, outcome(rgb_online=on_h1(1, plastic=True)))))
    assert not found[6] and all(found[i] for i in (1, 2, 3, 4, 5))
    # Bar 6, out of distribution: no more than the backoff on the same seeds.
    for family in ("material_ood", "creep_stick_slip"):
        def yields(j, f, family=family):
            return dict(plastic=j.scenario == family and j.seed < 100_003)

        worse = dict(good, sensorless=lambda j, f: {**good["sensorless"](j, f), **yields(j, f)})
        assert not bars(analyze(split, simulate(split, lambda j, f: worse.get(j.arm, lambda *_: {})(j, f))))[6]
        level = dict(worse, backoff=lambda j, f: {**good["backoff"](j, f), **yields(j, f)})
        assert bars(analyze(split, simulate(split, lambda j, f: level.get(j.arm, lambda *_: {})(j, f))))[6]
    # Bar 4 is a loss of more than 5 points against v4_fixed.
    for share, passed in ((40, True), (10, False)):
        found = analyze(split, simulate(split, outcome(
            rgb_online=lambda j, f, share=share: dict(completed=j.seed % share != 0))))
        assert bars(found)[4] is passed


@pytest.mark.parametrize("lost, passed", [(8, True), (9, False)])
def test_cost_bar_passes_a_loss_of_exactly_five_points(reserved_split, monkeypatch, lost, passed):
    """8 of 160 is 5.0 points, but 150/160 - 158/160 is below -0.05 in floating point."""
    data = v5.Episodes(simulate(reserved_split), first_seeds(reserved_split))
    original = data.pairs("rgb_online", "sensorless", v5.H1_SET)
    pairs = [(dict(a, metrics=dict(a["metrics"], completed=i >= lost + 2)),
              dict(b, metrics=dict(b["metrics"], completed=i >= 2)))
             for i, (a, b) in enumerate([p for p in original if not v5.out_of_margin(p[0])][:149] * 2)][:160]
    assert len(pairs) == 160 and 150 / 160 - 158 / 160 < -.05
    monkeypatch.setattr(data, "pairs", lambda a, b, case, _f=data.pairs: (
        pairs if (a, b, case) == ("rgb_online", "sensorless", v5.H1_SET) else _f(a, b, case)))
    bar = v5.pass_bars(data, v5.primary_tests(data))[3]
    assert bar["observed"]["n"] == 160 and bar["passed"] is passed
    assert bar["observed"]["larger_loss_not_excluded"]
    assert "a larger loss is not excluded" in v5._observed(bar)


def test_yield_bar_counts_seeds_not_episodes(reserved_split):
    bar = analyze(reserved_split, simulate(reserved_split))["pass_bars"][5]
    main = bar["observed"]["main"]["sensorless"]
    assert main["n"] > 2 * main["seeds"] and main["seeds"] == 180
    assert main["ci_high_pct"] == pytest.approx(100 * (1 - .025**(1 / 180)))
    family = bar["observed"]["ood"]["material_ood"]
    assert family["n"] == 30 and family["ci_low_pp"] < 0. < family["ci_high_pp"]


def test_rate_bar_also_holds_toward_the_pull_path(reserved_split):
    """Isotropic shifts dilute entries, so the bar keeps its original population too."""
    def outcome(job, fault):
        record = dict(fault=v5._changed(fault))
        toward = job.scenario == "vessel_shift" and v5.toward_path(record)
        return dict(nogo=toward and (job.arm == "sensorless" or job.seed % 2 == 0))

    bar = analyze(reserved_split, simulate(reserved_split, outcome))["pass_bars"][1]
    everywhere, toward = bar["observed"]["all_out_of_margin"], bar["observed"]["toward_path"]
    assert everywhere["pct"] < 30. < toward["pct"] and bar["passed"] is False


def test_a_verdict_that_depends_on_the_exposed_seeds_is_claimed_without_them(reserved_split):
    # Ten discordant pairs with the exposed seeds, seven without: Holm needs eight.
    chosen = {*v5.EXPOSED_SEEDS, *range(100_020, 100_027)}
    records = simulate(reserved_split, lambda j, f: dict(completed=False) if (
        j.arm == "backoff" and j.seed in chosen) else {})
    full = analyze(reserved_split, records)
    without = analyze(reserved_split, records, exclude=v5.EXPOSED_SEEDS)
    result = v5.claimed(full, without)
    assert result["H1"] == dict(verdict="not shown", all_seeds="A better", without_exposed="not shown",
                                changed=True)
    assert result["bar_1"]["changed"] and not result["H2"]["changed"]


def test_a_loss_or_a_lack_of_pairs_that_depends_on_the_exposed_seeds_is_also_a_change(reserved_split):
    """Neither turns a pass into a fail, but both change the conclusion."""
    slipping = {seed for block in v5.seed_ranges(reserved_split).values() for seed in list(block)[:61]}

    def outcome(job, fault):
        if job.arm == "bc":
            return dict(completed=job.seed not in {*v5.EXPOSED_SEEDS, *range(100_020, 100_027)})
        return dict(slip=job.seed in slipping) if fault.wet_slip else {}

    records = simulate(reserved_split, outcome)
    result = v5.claimed(analyze(reserved_split, records),
                        analyze(reserved_split, records, exclude=v5.EXPOSED_SEEDS))
    assert (result["H4"]["all_seeds"], result["H4"]["verdict"]) == ("B better", "not shown")
    assert (result["H3_underpowered"]["all_seeds"], result["H3_underpowered"]["verdict"]) == (False, True)
    assert result["H4"]["changed"] and result["H3_underpowered"]["changed"]


# --- The runner.

def in_process(monkeypatch, job=None):
    monkeypatch.setattr(v5, "_pool", lambda workers, **kwargs: nullcontext(SimpleNamespace(map=map)))
    monkeypatch.setattr(v5, "_train_policy", lambda: None)
    if job is not None:
        monkeypatch.setattr(v5, "run_job", job)


def synthetic_job(task, duration_s):
    return episode(*task)


def clean(monkeypatch, dirty=False, commit="abc", tagged=True):
    monkeypatch.setattr(v5, "_git_state", lambda: (commit, dirty))
    monkeypatch.setattr(v5, "_tagged", lambda: tagged)
    monkeypatch.setattr(v5, "ROOT", Path("/nonexistent"))


@pytest.mark.parametrize("dirty", [True, None])
def test_held_out_split_refuses_a_dirty_or_unknown_tree_before_any_draw(monkeypatch, tmp_path, dirty):
    def never(*args, **kwargs):
        raise AssertionError("reached the seeds")

    clean(monkeypatch, dirty)
    for name in ("generate_v5_scenarios", "build_plan", "run_job", "_train_policy", "_pool"):
        monkeypatch.setattr(v5, name, never)
    output = tmp_path / "test.json"
    with pytest.raises(SystemExit, match="Refusing"):
        v5.main(["--split", "test", "--output", str(output), "--checkpoint", str(tmp_path / "c")])
    # The override gets past the guard and no further here.
    with pytest.raises(AssertionError, match="reached the seeds"):
        v5.main(["--split", "test", "--allow-dirty", "--output", str(output),
                 "--checkpoint", str(tmp_path / "c")])
    assert not list(tmp_path.iterdir())


def test_held_out_split_needs_the_frozen_tag(monkeypatch, tmp_path):
    clean(monkeypatch, tagged=False)
    monkeypatch.setattr(v5, "build_plan", lambda *a: pytest.fail("reached the seeds"))
    go = ["--split", "test", "--output", str(tmp_path / "x.json"), "--checkpoint", str(tmp_path / "c")]
    for extra in ([], ["--allow-dirty"]):
        with pytest.raises(SystemExit, match="v5.0-frozen"):
            v5.main([*go, *extra])
    with pytest.raises(pytest.fail.Exception, match="reached the seeds"):
        v5.main([*go, "--allow-untagged"])


def test_held_out_split_is_whole_single_shot_and_never_overwrites_v4(monkeypatch, tmp_path):
    clean(monkeypatch)
    monkeypatch.setattr(v5, "build_plan", lambda *a: pytest.fail("reached the seeds"))
    for args in (["--fast", "2"], ["--hires", "0"]):
        with pytest.raises(SystemExit):
            v5.main(["--split", "test", *args, "--output", str(tmp_path / "x.json")])
    with pytest.raises(ValueError, match="whole episodes"):
        v5.run("test", output=tmp_path / "x.json", duration_s=.1)
    done = tmp_path / "done.json"
    done.write_text("{}")
    with pytest.raises(SystemExit, match="single shot"):
        v5.main(["--split", "test", "--output", str(done)])
    assert done.read_text() == "{}"
    for split in V5_SPLIT_SEEDS:
        for name in ("benchmark_results_test.json", "benchmark_results_dev.json"):
            with pytest.raises(SystemExit, match="frozen v4"):
                v5.main(["--split", split, "--output", str(tmp_path / name)])


def test_each_split_keeps_its_own_report_and_checkpoint(monkeypatch, tmp_path):
    clean(monkeypatch)
    monkeypatch.setattr(v5, "build_plan", lambda *a: pytest.fail("reached the seeds"))
    for split, other in (("dev", "test"), ("test", "dev")):
        with pytest.raises(SystemExit, match=f"reserved for the {other} split"):
            v5.main(["--split", split, "--output", str(tmp_path / v5.report_path(other).name)])
    # Another --output does not allow a second shot.
    monkeypatch.setattr(v5, "ROOT", tmp_path)
    v5.report_path("test").parent.mkdir()
    v5.report_path("test").write_text("{}")
    with pytest.raises(SystemExit, match="single shot"):
        v5.main(["--split", "test", "--output", str(tmp_path / "second.json")])
    # Nor may a development run replace the held-out episodes.
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps(dict(split="test", commit="abc")) + "\n{}\n")
    before = log.read_text()
    for resumable in (True, False):
        with pytest.raises(SystemExit, match="held-out episodes"):
            v5._resume(log, dict(split="dev", commit="abc"), 5, resumable)
    assert log.read_text() == before
    # Without a single episode nothing is lost.
    for unused in ('{"split": "te', json.dumps(dict(split="test", commit="old")) + "\n", ""):
        log.write_text(unused)
        assert v5._resume(log, dict(split="test", commit="abc"), 5, True) == []


def test_a_checkpoint_is_kept_from_a_second_launch_and_from_a_failed_write(monkeypatch, tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text("kept")
    with v5._locked(log), pytest.raises(SystemExit, match="Another run"), v5._locked(log):
        pass
    with v5._locked(log):  # free again
        pass
    monkeypatch.setattr(v5.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        v5._write(log, "half")
    assert log.read_text() == "kept"


def test_a_broken_machine_stops_the_run_without_using_up_episodes(monkeypatch, tmp_path, reserved_split):
    clean(monkeypatch)
    broken_from, calls = 100, []

    def job(task, duration_s):
        calls.append(task)
        return v5._record(*task, "FatalError: no GL context") if len(calls) > broken_from else episode(*task)

    in_process(monkeypatch, job)
    log = tmp_path / "log.jsonl"
    go = partial(v5.run, "test", output=tmp_path / "out.json", checkpoint=log)
    with pytest.raises(SystemExit, match="80 failures in a row"):
        go()
    assert len(log.read_text().splitlines()) == 1 + broken_from
    # Repaired, it goes on where the episodes were still good. Single failures stay.
    in_process(monkeypatch, lambda task, duration_s: episode(*task, failed=task[0].seed == 100_050))
    report = go()
    assert report["resumed_episodes"] == broken_from
    assert {r["seed"] for r in report["failed_episodes"]} == {100_050}
    assert len(log.read_text().splitlines()) == 1 + report["unique_episodes"]
    assert max(Counter((r["mesh"], r["seed"]) for r in report["episodes"]).values()) * 3 < 80


@pytest.mark.parametrize("error", [MemoryError(), OSError("No space left"), ImportError("EGL")])
def test_trouble_with_the_machine_is_not_an_episode_result(monkeypatch, error):
    def broken(*args, **kwargs):
        raise error

    monkeypatch.setattr(v5, "run_case", broken)
    with pytest.raises(type(error)):
        v5.run_job((v5.Job("fast", 4000, "nominal", "sensorless"), dict(generate_v5_scenarios(1))["nominal"]))


def test_whole_held_out_pipeline_on_reserved_ids(monkeypatch, tmp_path, reserved_split, capsys):
    clean(monkeypatch)
    in_process(monkeypatch, synthetic_job)
    output = tmp_path / "nested" / "test.json"
    v5.main(["--split", "test", "--output", str(output), "--checkpoint", str(tmp_path / "log.jsonl")])
    report = json.loads(output.read_text())
    assert (report["split"], report["frozen_commit"], report["git_dirty"]) == ("test", "abc", False)
    assert report["seeds"] == {"fast": [100_000, 100_119], "hires": [100_500, 100_559]}
    assert len(report["episodes"]) == report["unique_episodes"] == len(
        {(r["arm"], r["mesh"], r["seed"], r["scenario"]) for r in report["episodes"]})
    assert report["withheld"] == [] and report["failed_episodes"] == []
    assert report["sensitivity_without_exposed_seeds"]["paired_seeds"] == 177
    for key in ("analysis", "sensitivity_without_exposed_seeds"):
        assert [b["bar"] for b in report[key]["pass_bars"]] == [1, 2, 3, 4, 5, 6]
        assert all(b["passed"] is not None for b in report[key]["pass_bars"])
    assert set(report["claimed"]) == {"H1", "H2", "H3", "H4", "H3_underpowered",
                                      *(f"bar_{i}" for i in range(1, 7))}
    text = capsys.readouterr().out
    assert "Without the exposed seeds" in text and "| H1 | 180 of 180 |" in text and "FAIL" in text
    # Bars 4 to 6 always carry their intervals.
    lines = {n: next(x for x in text.splitlines() if x.startswith(f"| {n}. ")) for n in (4, 5, 6)}
    assert "+0.0 [" in lines[4] and "0/180 = 0.0% [0.0, 2.1]" in lines[5]
    assert "from 180 seeds" in lines[6] and "alt_seal_curve 0 vs 0 of 30" in lines[6]


def test_interrupted_run_resumes_only_the_same_plan_at_the_same_clean_commit(
        monkeypatch, tmp_path, reserved_split):
    clean(monkeypatch)
    calls = []

    def job(task, duration_s):
        calls.append(task[0])
        if len(calls) == 40:
            raise KeyboardInterrupt
        return episode(*task)

    in_process(monkeypatch, job)
    log, output = tmp_path / "log.jsonl", tmp_path / "out.json"
    go = partial(v5.run, "test", output=output, checkpoint=log)
    with pytest.raises(KeyboardInterrupt):
        go()
    with log.open("a") as f:
        f.write('{"mesh": "fa')  # cut off by the crash
    before = log.read_text()
    for commit, dirty in (("other", False), ("abc", True)):
        clean(monkeypatch, dirty, commit)
        with pytest.raises(SystemExit, match="held-out episodes"):
            go(allow_dirty=True)
        assert log.read_text() == before
    # Nor are episodes from modified source taken for clean ones.
    clean(monkeypatch)
    log.write_text(before.replace('"dirty": false', '"dirty": true', 1))
    with pytest.raises(SystemExit, match="held-out episodes"):
        go()
    log.write_text(before)
    clean(monkeypatch)
    calls[:] = [None] * 100
    report = go()
    assert report["resumed_episodes"] == 39 and len(calls) == 100 + report["unique_episodes"] - 39
    assert len(log.read_text().splitlines()) == 1 + report["unique_episodes"]


def test_exceptions_become_failed_records(monkeypatch):
    def broken(*args, **kwargs):
        raise FloatingPointError("Unstable simulation")

    monkeypatch.setattr(v5, "run_case", broken)
    fault = dict(generate_v5_scenarios(1))["wet_slip"]
    record = v5.run_job((v5.Job("fast", 4000, "wet_slip", "sensorless"), fault))
    assert record["failed"] and record["error"] == "FloatingPointError: Unstable simulation"
    assert record["metrics"] is None and record["fault"]["wet_slip_mu"] == fault.wet_slip_mu


@pytest.mark.parametrize("fails", [False, True])
def test_a_finished_simulator_is_freed_before_the_next_episode(monkeypatch, fails):
    """Eight workers run about 235 episodes each, so nothing may pile up."""
    class Simulator:
        def __init__(self):
            self.itself = self

    alive = []
    fault = dict(generate_v5_scenarios(1))["nominal"]
    job = v5.Job("fast", 4000, "nominal", "sensorless")
    metrics = EpisodeMetrics(**episode(job, fault)["metrics"])
    metrics.extra.update(qp_failures=0, timed_out=False)

    def run_case(*args, **kwargs):
        simulator = Simulator()
        alive.append(weakref.ref(simulator))
        if fails:
            raise RuntimeError("Unstable simulation")
        return metrics

    monkeypatch.setattr(v5, "run_case", run_case)
    gc.disable()
    try:
        assert v5.run_job((job, fault))["failed"] is fails
        assert alive[0]() is None
    finally:
        gc.enable()


def test_a_metric_that_is_not_finite_is_a_failed_episode_and_not_a_crash(monkeypatch):
    fault = dict(generate_v5_scenarios(1))["wet_slip"]
    job = v5.Job("fast", 4000, "wet_slip", "sensorless")
    metrics = EpisodeMetrics(**episode(job, fault)["metrics"])
    metrics.extra.update(qp_failures=np.int64(0), timed_out=np.bool_(False), depth_m=np.float32(.5))
    monkeypatch.setattr(v5, "run_case", lambda *a, **k: metrics)
    record = v5.run_job((job, fault))
    assert not record["failed"] and record["metrics"]["extra"]["depth_m"] == .5
    json.dumps(record, allow_nan=False)
    metrics.peak_traction_N = np.float64("nan")
    metrics.extra["depth_m"] = float("inf")
    record = v5.run_job((job, fault))
    json.dumps(record, allow_nan=False)
    assert record["failed"] and "peak_traction_N" in record["error"] and "extra.depth_m" in record["error"]


def dies_on_wet_slip(task, duration_s):
    if task[0].scenario == "wet_slip":
        os._exit(139)
    return v5._record(*task)


def test_an_episode_that_kills_its_worker_fails_alone(monkeypatch):
    """The held-out run must finish without a code change, whatever one episode does."""
    faults = dict(generate_v5_scenarios(1))
    tasks = [(v5.Job("fast", 4000, name, "sensorless"), faults[name])
             for name in ("nominal", "blackout", "wet_slip", "vessel_shift", "friable_yield")]
    monkeypatch.setattr(v5, "run_job", dies_on_wet_slip)
    monkeypatch.setattr(v5, "_start_worker", int)  # needs no simulator
    records = list(v5.run_jobs(tasks, 2, 0, .1))
    assert [r["scenario"] for r in records] == [job.scenario for job, _ in tasks]
    assert [r["scenario"] for r in records if r["failed"]] == ["wet_slip"]
    assert v5.score(records[2], "completed") is False


def test_two_development_seeds_run_in_worker_processes(monkeypatch, tmp_path):
    """Every arm on the real plant for a few ticks, one seed per mesh."""
    monkeypatch.setattr(v5, "_train_policy", lambda: v5.ActionChunkedBC(epochs=1).fit(
        [(np.random.default_rng(0).normal(size=(5, 11)), np.zeros((5, 4)))]))
    report = v5.run("dev", fast=1, hires=1, workers=2, duration_s=.03, output=tmp_path / "dev.json",
                    checkpoint=tmp_path / "log.jsonl")
    json.dumps(report, allow_nan=False)
    assert report["seeds"] == {"fast": [4000, 4000], "hires": [4500, 4500]}
    assert report["failed_episodes"] == [] and report["withheld"] == list(V5_UNSEEN)
    assert {r["arm"] for r in report["episodes"]} == set(v5.ARMS)
    assert not {r["scenario"] for r in report["episodes"]} & set(V5_UNSEEN)
    for r in report["episodes"]:
        extra, arm = r["metrics"]["extra"], v5.ARMS[r["arm"]]
        assert r["metrics"]["steps"] == 3 and extra["regrasp_mode"] == "staged"
        assert (extra["registration_mode"], extra["recovery_selector"], extra["retry_budget"]) == (
            arm.registration_mode, arm.recovery_selector, arm.retry_budget)
    assert report["analysis"]["primary"]["H1"]["n"] == 2
    assert v5.summary_markdown(report)


def test_each_arm_runs_its_own_plant_and_observer(monkeypatch):
    seen = {}

    def spy(method, scenario, fault, policy, env_factory, estimator_factory, controller_factory, **kwargs):
        seen.update(plant=env_factory.keywords["plant_model"], mesh=env_factory.keywords["tissue_mode"],
                    observer=estimator_factory("fused_sensorless", seed=0).__self__.observer, **kwargs)
        raise RuntimeError("enough")

    monkeypatch.setattr(v5, "run_case", spy)
    for name, arm in v5.ARMS.items():
        v5.run_job((v5.Job("hires", 4500, "nominal", name), BenchmarkFault(seed=4500)))
        assert (seen["plant"], seen["mesh"]) == (arm.plant_model, "hires")
        assert seen["observer"].observer_mode == arm.observer_mode
        assert (seen["observer"].friction == v5.load_calibration()) == (arm.observer_mode == "calibrated")


@pytest.mark.slow
def test_whole_episodes_on_two_development_seeds(tmp_path):
    output = tmp_path / "dev.json"
    v5.main(["--split", "dev", "--fast", "1", "--hires", "1", "--output", str(output),
             "--checkpoint", str(tmp_path / "log.jsonl")])
    report = json.loads(output.read_text())
    assert report["failed_episodes"] == [] and report["bc_weights_sha256"]
    assert all(r["metrics"]["steps"] == 260 for r in report["episodes"])


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["sensorless", "backoff"])
@pytest.mark.parametrize("scenario", V5_UNSEEN)
def test_unseen_mechanisms_run_without_a_crash(arm, scenario):
    """Look at nothing but the absence of a crash. No outcome may be seen before the freeze."""
    fault = dict(generate_v5_scenarios(1))[scenario]
    record = v5.run_job((v5.Job("fast", 4000, scenario, arm), fault))
    if record["error"]:
        pytest.fail(record["error"], pytrace=False)
