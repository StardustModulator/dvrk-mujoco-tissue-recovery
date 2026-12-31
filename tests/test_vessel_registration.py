"""Vessel registration from pixels, and the barrier that uses it."""
from dataclasses import dataclass
from functools import partial

import mujoco as mj
import numpy as np
import pytest

from dvrk_tissue_recovery.bench import sweep
from dvrk_tissue_recovery.bench.harness import (
    FACTORIAL_METHODS, REGISTRATION_METHODS, label_arms, run_case, run_factorial,
)
from dvrk_tissue_recovery.bench.integration import (
    TissueEnvironment, controller_factory, estimator_factory,
)
from dvrk_tissue_recovery.contracts import (
    CRTKObservation, EstimatorOutput, FaultSpec, RegimeEstimate, VesselObservation,
    VisualEdgeObservation,
)
from dvrk_tissue_recovery.control import REGISTRATION_MODES, StripController
from dvrk_tissue_recovery.control import registration as reg
from dvrk_tissue_recovery.perception.vessel_tracker import (
    PREOPERATIVE_TREE, PRIOR_STD_M, TREE_CENTER_M, RGBVesselTracker,
)
from dvrk_tissue_recovery.sim import DVRKTissueEnv
from dvrk_tissue_recovery.sim.faults import BenchmarkFault
from dvrk_tissue_recovery.sim.scene import build

ACTION = np.array([0., 0., -.02, .038])


@dataclass(frozen=True)
class Shifted(FaultSpec):
    """An ad hoc plant change on a v5 development seed, outside every generator."""

    vessel_shift_xyz_m: tuple[float, float, float] = (0., 0., 0.)


@pytest.fixture(scope="module")
def endoscope():
    env = DVRKTissueEnv(track_vessel=True)
    yield env
    env.close()


def capture(env, shift, seed=4000):
    env.reset(Shifted(seed=seed, vessel_shift_xyz_m=shift))
    return env.vessel_rgb.copy()


def tracker(env):
    return RGBVesselTracker(env._camera_pos, env._camera_axes, env._fovy)


def across(vector):
    return float(np.hypot(vector[0], vector[2]))


def feed(track, frames, dt=1 / 30, start=0):
    return [track.update(f, (start + i) * dt) for i, f in enumerate(frames)]


def test_plan_matches_the_nominal_scene():
    """The prior is the published anatomy, not something read from a faulted model."""
    model = build()
    data = mj.MjData(model)
    mj.mj_forward(model, data)

    def ends(geom):
        axis = data.geom_xmat[geom].reshape(3, 3)[:, 2] * model.geom_size[geom, 1]
        return np.array([data.geom_xpos[geom] - axis, data.geom_xpos[geom] + axis])

    vessels = np.flatnonzero(model.geom_matid == model.material("vessel").id)
    for tube in PREOPERATIVE_TREE:
        match = [g for g in vessels if np.allclose(ends(g), [tube.start, tube.end], atol=1e-6)
                 or np.allclose(ends(g)[::-1], [tube.start, tube.end], atol=1e-6)]
        assert len(match) == 1 and model.geom_size[match[0], 0] == pytest.approx(tube.radius_m)
    zone = model.geom("no_go").id
    assert TREE_CENTER_M == reg.NOMINAL_CENTER_M
    np.testing.assert_allclose(data.geom_xpos[zone], reg.NOMINAL_CENTER_M, atol=1e-9)
    np.testing.assert_allclose(model.geom_size[zone, :2], [reg.NOGO_RADIUS_M, reg.HALF_LENGTH_M])


@pytest.mark.parametrize("shift_mm", [
    (0., 0., 0.), (.4, 0., -.2), (1.2, 0., .6), (.8, 0., -1.), (1.5, 1., .3), (-1., -.8, 1.2)])
def test_registers_a_shifted_vessel_within_its_stated_uncertainty(endoscope, shift_mm):
    shift = np.array(shift_mm) / 1e3
    capture(endoscope, shift)
    seen = endoscope._registration(0.)
    for _ in range(12):
        seen = endoscope.step_cartesian_velocity(np.zeros(3), .24).vessel
    error = seen.center_m - TREE_CENTER_M - shift
    assert across(error) < .0004 and abs(error[1]) < .0002
    assert across(error) <= 2 * seen.std_m < .0007
    assert seen.confidence > .8


@pytest.mark.parametrize("radius_mm,angle_deg,along_mm", [
    (2., -60., 0.), (2., 60., 0.), (1.6, -60., 1.2), (1.6, -60., -1.2), (2., 0., 0.),
    (2., -90., 0.), (2., 90., 0.), (.6, 90., -1.9)])
def test_first_image_finds_the_vessel_at_the_edge_of_the_registered_range(
        endoscope, radius_mm, angle_deg, along_mm):
    """A tree far from the plan matches few profiles there, but the view is clear."""
    angle = np.deg2rad(angle_deg)
    shift = np.array([radius_mm * np.cos(angle), along_mm, radius_mm * np.sin(angle)]) / 1e3
    track = tracker(endoscope)
    first = track.update(capture(endoscope, shift, seed=4007), 0.)
    error = first.center_m - TREE_CENTER_M - shift
    assert first.confidence > .6
    assert across(error) < min(.0005, reg.online_reserve_m(first.std_m))


@pytest.mark.parametrize("shift_mm,visible_from", [
    ((-2., 0., 0.), 0.), ((1.3, 0., .5), .4), ((-1., 0., .8), .4)])
def test_partial_view_never_turns_the_plan_into_evidence(endoscope, shift_mm, visible_from):
    """Two visible pieces leave one direction open, however many frames arrive.

    The first case is sunk into the bed. In the others, the left of the image,
    with the kink and the lower branch, is covered.
    """
    shift = np.array(shift_mm) / 1e3
    frame = capture(endoscope, shift, seed=4005)
    frame[:, :int(visible_from * frame.shape[1])] = 0
    seen = feed(tracker(endoscope), [frame] * 60)
    error = np.array([across(o.center_m - TREE_CENTER_M - shift) for o in seen])
    std = np.array([o.std_m for o in seen])
    assert np.all(error <= 2 * std)
    # Repeating one picture must not narrow the open direction.
    assert std[-1] > .7 * std[0]
    assert all(e < reg.online_reserve_m(s) for e, s in zip(error, std, strict=True))


def test_vessel_that_moved_while_hidden_is_followed_at_once(endoscope):
    before, moved = (capture(endoscope, np.array(s) / 1e3) for s in ((0., 0., 0.), (1.2, .8, -.2)))
    track = tracker(endoscope)
    feed(track, [before] * 15)
    dark = feed(track, [np.zeros_like(before)] * 60, start=15)[-1]
    back = feed(track, [moved] * 3, start=75)
    for seen in back:
        error = across(seen.center_m - TREE_CENTER_M - np.array([1.2, .8, -.2]) / 1e3)
        assert error <= 2 * seen.std_m and error < .0004
    assert dark.std_m > .0009


def test_pose_is_held_and_uncertainty_grows_through_a_blackout(endoscope):
    frame = capture(endoscope, (1.2, 0., .4) / np.array(1e3))
    track = tracker(endoscope)
    before = feed(track, [frame] * 8)[-1]
    dark = feed(track, [np.zeros_like(frame)] * 21, start=8)
    after = feed(track, [frame] * 10, start=29)
    np.testing.assert_array_equal(dark[-1].center_m, before.center_m)
    std = [before.std_m, *(o.std_m for o in dark)]
    confidence = [before.confidence, *(o.confidence for o in dark)]
    assert np.all(np.diff(std) > 0.) and std[-1] > 2.5 * std[0]
    # Smooth, so the barrier never jumps on the first missing frame.
    assert np.all(np.diff(confidence) < 0.) and confidence[1] > .5 and confidence[-1] < .05
    assert max(np.diff(std)) < .00012
    assert after[-1].confidence > .9 and after[-1].std_m < 1.3 * before.std_m


def test_confidence_falls_with_blur_and_with_fewer_visible_pixels(endoscope):
    from scipy.ndimage import gaussian_filter

    frame = capture(endoscope, (0., 0., 0.))
    blurred = gaussian_filter(frame.astype(float), (2.5, 2.5, 0)).astype(np.uint8)
    covered, hidden = frame.copy(), frame.copy()
    covered[60:125, :110] = hidden[60:125, :175] = [215, 178, 157]
    final = {}
    for name, view in dict(clear=frame, blurred=blurred, covered=covered, hidden=hidden).items():
        track = tracker(endoscope)
        feed(track, [frame] * 4)
        final[name] = feed(track, [view] * 12, start=4)[-1]
        assert 0. <= final[name].confidence <= 1.
        assert across(final[name].center_m - TREE_CENTER_M) < .0004
    assert final["clear"].confidence > .9
    assert final["hidden"].confidence < .05
    for name in ("blurred", "covered"):
        assert final[name].confidence < final["clear"].confidence - .05
        assert final[name].std_m > final["clear"].std_m
    assert final["hidden"].std_m > final["covered"].std_m


def test_one_odd_frame_is_doubted_and_a_lasting_change_is_followed(endoscope):
    home, moved = capture(endoscope, (0., 0., 0.)), capture(endoscope, (.0014, 0., .0004))
    track = tracker(endoscope)
    settled = feed(track, [home] * 15)[-1]
    odd = track.update(moved, .5)
    assert odd.confidence < settled.confidence - .2 and odd.std_m > settled.std_m
    assert across(odd.center_m - settled.center_m) < .0004
    lasting = feed(track, [moved] * 8, start=16)[-1]
    assert across(lasting.center_m - TREE_CENTER_M - [.0014, 0., .0004]) < .00035
    assert lasting.confidence > .8


def test_tracker_without_any_view_admits_it(endoscope):
    track = tracker(endoscope)
    with pytest.raises(RuntimeError, match="frame"):
        track.sample(0.)
    seen = track.update(np.zeros((144, 192, 3), np.uint8), 0.)
    assert seen.confidence == 0. and seen.std_m >= PRIOR_STD_M
    np.testing.assert_allclose(seen.center_m, TREE_CENTER_M)
    assert reg.online_reserve_m(seen.std_m) == reg.MAX_ONLINE_RESERVE_M
    with pytest.raises(ValueError, match="exposure"):
        track.update(np.zeros((144, 192, 3), np.uint8), 0.)


def test_modes_share_edge_pixels_and_the_envelope_stays_invisible(endoscope):
    """The no-go overlay marks the true zone, so the tracker must not see it."""
    fault = Shifted(seed=4001, vessel_shift_xyz_m=(.001, 0., 0.))
    plain = DVRKTissueEnv()
    try:
        for _ in range(2):  # a replay must match too
            runs = []
            for env in (plain, endoscope):
                observed = [env.reset(fault)]
                observed += [env.step_cartesian_velocity(np.zeros(3), .24) for _ in range(8)]
                runs.append(([o.visual_edge.stretch_m for o in observed], env.camera_rgb.copy()))
            assert runs[0][0] == runs[1][0]
            np.testing.assert_array_equal(runs[0][1], runs[1][1])
        assert observed[-1].vessel is not None and plain.step().vessel is None
    finally:
        plain.close()

    reference = capture(endoscope, (0., 0., 0.))
    overlay = endoscope.camera_rgb.copy()
    model, zone = endoscope.model, endoscope.model.geom("no_go").id
    size, rgba = model.geom_size[zone].copy(), model.geom_rgba[zone].copy()
    try:
        model.geom_size[zone, 0] *= 1.5
        model.geom_rgba[zone] = [1., 0., 1., 1.]
        np.testing.assert_array_equal(capture(endoscope, (0., 0., 0.)), reference)
        assert (endoscope.camera_rgb != overlay).any()
    finally:
        model.geom_size[zone], model.geom_rgba[zone] = size, rgba


# --- The barrier.

def sensed(t=0., *, z=.1154, x=.0012, vessel=None, truth=None):
    pose = np.eye(4)
    pose[:3, 3] = x, 0., z
    obs = CRTKObservation(
        t, np.array([0., 0., z, 0., 0., 0.]), np.zeros(6), np.zeros(6), pose, np.zeros(6), .14, 0.,
        -.06, VisualEdgeObservation(t, np.zeros(3), np.zeros(3), .001),
        vessel=vessel, oracle_vessel_center_m=truth)
    est = EstimatorOutput(t, .3, .2, .03, 0., 0., RegimeEstimate.ELASTIC, True, K_hat_N_per_m=155.)
    return obs, est


def view(shift_m=(0., 0., 0.), std_m=.0002, confidence=1.):
    return VesselObservation(0., np.array(reg.NOMINAL_CENTER_M) + shift_m, std_m, confidence)


def barrier_of(control):
    fixture, = control.qp.fixtures
    return fixture.center, control.qp.nogo_reserve_m


def test_each_mode_uses_only_its_own_source():
    assert REGISTRATION_MODES == ("v4_fixed", "always_wide_margin", "rgb_online", "oracle_pose")
    seen, truth = view((.001, 0., 0.), .0003), np.array(reg.NOMINAL_CENTER_M) + [0., 0., .0012]
    expected = dict(v4_fixed=(reg.NOMINAL_CENTER_M, .0005), always_wide_margin=(reg.NOMINAL_CENTER_M, .0025),
                    rgb_online=(seen.center_m, .0011), oracle_pose=(truth, .0005))
    for mode, (center, reserve) in expected.items():
        control = StripController(True, registration_mode=mode)
        control(*sensed(vessel=seen, truth=truth), ACTION)
        np.testing.assert_allclose(barrier_of(control)[0], center, atol=1e-12, err_msg=mode)
        assert barrier_of(control)[1] == pytest.approx(reserve), mode
    # A fixed mode needs neither source, and never borrows the other one.
    for mode in ("v4_fixed", "always_wide_margin"):
        StripController(True, registration_mode=mode)(*sensed(), ACTION)
    with pytest.raises(ValueError, match="endoscopic"):
        StripController(True, registration_mode="rgb_online")(*sensed(truth=truth), ACTION)
    with pytest.raises(ValueError, match="instrumented"):
        StripController(True, registration_mode="oracle_pose")(*sensed(vessel=seen), ACTION)
    with pytest.raises(ValueError, match="registration_mode"):
        StripController(True, registration_mode="guess")


def test_default_barrier_is_the_v4_barrier():
    control = StripController(True)
    center, reserve = barrier_of(control)
    np.testing.assert_allclose(center, [-.0036, 0., .1124])
    fixture, = control.qp.fixtures
    assert reserve == .0005 and fixture.radius_m == .0043
    assert fixture.half_length_m == pytest.approx(.021)


def test_reserve_follows_the_registered_formula():
    std = np.linspace(0., .003, 31)
    reserve = np.array([reg.online_reserve_m(s) for s in std])
    np.testing.assert_allclose(reserve, np.minimum(.002, .0005 + 2 * std))
    assert np.all(np.diff(reserve) >= 0.)


def test_a_wider_reserve_pushes_the_tip_further_from_the_vessel():
    lateral, axial = [], []
    for std in (0., .00015, .0003):
        control = StripController(True, registration_mode="rgb_online")
        cmd = control(*sensed(z=.1165, x=0., vessel=view(std_m=std)), ACTION)
        lateral.append(cmd.ee_vel_cmd[0])
        axial.append(cmd.ee_vel_cmd[2])
        assert cmd.qp_status == "optimal"
    assert axial[0] < axial[1] < axial[2] <= 1e-9 and lateral[0] <= lateral[1] <= lateral[2]


def test_unusable_registration_keeps_the_pose_behind_the_widest_reserve():
    control = StripController(True, registration_mode="rgb_online")
    # Before the first image the reserve is already at its limit.
    assert barrier_of(control)[1] == reg.MAX_ONLINE_RESERVE_M
    control(*sensed(vessel=view((.001, 0., 0.))), ACTION)
    for bad in (view((np.nan, 0., 0.)), view(std_m=np.nan), view(std_m=-.001)):
        control(*sensed(.01, vessel=bad), ACTION)
        center, reserve = barrier_of(control)
        assert center[0] == pytest.approx(-.0026) and reserve == reg.MAX_ONLINE_RESERVE_M
    control.operator_reset()
    np.testing.assert_allclose(barrier_of(control)[0], reg.NOMINAL_CENTER_M)


def test_factory_and_harness_accept_only_methods_with_a_barrier():
    assert set(REGISTRATION_METHODS) == set(FACTORIAL_METHODS) - {"simple_backoff_stop"}
    for method in REGISTRATION_METHODS:
        for mode in REGISTRATION_MODES:
            control = controller_factory(method, registration_mode=mode)
            assert control.registration.mode == mode
    for method in ("simple_backoff_stop", "reactive_admittance", "raw_bc_cbf", "unconstrained_bc"):
        with pytest.raises(ValueError, match="vessel barrier"):
            controller_factory(method, registration_mode="rgb_online")
        with pytest.raises(ValueError, match="vessel barrier"):
            run_case(method, "nominal", FaultSpec(), None, None, None, controller_factory,
                     registration_mode="oracle_pose")
    with pytest.raises(ValueError, match="registration_mode"):
        run_case("sensorless_cbf_recovery", "nominal", FaultSpec(), None, None, None,
                 controller_factory, registration_mode="guess")


@pytest.mark.parametrize("mode", REGISTRATION_MODES)
@pytest.mark.parametrize("method", ["sensorless_cbf_recovery", "dv5_wrist_ft_cbf"])
def test_harness_hands_each_mode_only_its_own_channel(method, mode):
    seen = []

    def spying(method, **kwargs):
        control = controller_factory(method, **kwargs)

        def step(obs, est, action):
            seen.append((obs.vessel is not None, obs.oracle_vessel_center_m is not None))
            return control(obs, est, action)
        return step

    def estimators(*args, **kwargs):
        estimate = estimator_factory(*args, **kwargs)

        def step(obs):
            assert obs.oracle_vessel_center_m is None
            assert (obs.vessel is not None) == (mode == "rgb_online")
            assert (obs.oracle_tension_N is not None) == (method == "dv5_wrist_ft_cbf")
            return estimate(obs)
        return step

    class Leaky(TissueEnvironment):
        """Publishes every channel, as if an environment were misconfigured."""

        def __init__(self, fault, *, registration_mode="v4_fixed", **kwargs):
            super().__init__(fault, .05, registration_mode="rgb_online", **kwargs)
            self.env.vessel_oracle = True

    row = run_case(method, "nominal", Shifted(seed=4002), None, Leaky, estimators, spying,
                   registration_mode=mode)
    assert row.extra["registration_mode"] == mode and row.extra["qp_failures"] == 0
    assert set(seen) == {(mode == "rgb_online", mode == "oracle_pose")}


def test_registration_modes_are_checked_first_and_labelled_apart():
    def never(*args, **kwargs):
        raise AssertionError("An episode started")

    cases = [("nominal", FaultSpec(seed=0))]
    for settings, message in ((dict(registration_mode="oracle_pose"), "vessel barrier"),
                              (dict(registration_mode="guess"), "registration_mode")):
        with pytest.raises(ValueError, match=message):
            run_factorial(never, never, never, None, cases, **settings)
    rows = [row for mode in REGISTRATION_MODES for row in run_factorial(
        partial(TissueEnvironment, duration_s=.02), estimator_factory, controller_factory, None,
        cases, methods=["sensorless_cbf_recovery"], regrasp_modes=["staged"], registration_mode=mode)]
    # In particular, no table can show an oracle row under the sensorless name.
    assert [row.method for row in label_arms(rows)] == [
        "sensorless_cbf_recovery/staged",
        *(f"sensorless_cbf_recovery/staged/{mode}" for mode in REGISTRATION_MODES[1:])]
    for row, mode in zip(rows, REGISTRATION_MODES, strict=True):
        accepted = sweep._matches(row, "nominal", BenchmarkFault(seed=0), "sensorless_cbf_recovery")
        assert accepted == (mode == "v4_fixed"), mode


def test_online_registration_avoids_a_shifted_vessel_that_the_fixed_barrier_enters():
    """Closed loop on a v5 development seed, past the fixed 0.50 mm reserve."""
    fault = Shifted(seed=4003, vessel_shift_xyz_m=(.0012, 0., .0003))
    rows, clearance = {}, {}
    for mode in ("v4_fixed", "rgb_online"):
        envs = []

        def factory(*args, **kwargs):
            envs.append(TissueEnvironment(*args, duration_s=1.3, plant_model="mismatched", **kwargs))
            return envs[-1]

        rows[mode] = run_case("sensorless_cbf_recovery", "vessel_out_of_margin", fault, None, factory,
                              partial(estimator_factory), controller_factory, regrasp_mode="staged",
                              registration_mode=mode)
        clearance[mode] = envs[0].env.evaluator.min_clearance_m
        assert rows[mode].extra["qp_failures"] == 0 and not rows[mode].rase_escalated
    assert rows["v4_fixed"].nogo_violated and not rows["rgb_online"].nogo_violated
    assert clearance["rgb_online"] > .0003 > 0. > clearance["v4_fixed"]
