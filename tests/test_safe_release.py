"""Paired, sensorless release trials on the 2 kHz flap plant."""
import numpy as np
import pytest

from dvrk_tissue_recovery.bench.integration import estimator_factory
from dvrk_tissue_recovery.bench.policy import ActionChunkedBC, scripted_demos
from dvrk_tissue_recovery.contracts import FaultSpec, SafetyTier
from dvrk_tissue_recovery.control import ReleasePhase, StripController
from dvrk_tissue_recovery.sim import DVRKTissueEnv


def _trial(policy, safe, monkeypatch):
    # Same stiff flap, policy, seed and 1.2 s loading history in both arms.
    # No contact wrench, material parameters or simulator state enter control.
    fault = FaultSpec(seed=0, stiffness_yield_shift=True, young_scale=1.10)
    env = DVRKTissueEnv(fault_spec=fault)
    try:
        obs = env.reset()
        estimate = estimator_factory()
        # Preload both trials identically before testing the stop under high tension.
        loader = StripController(recovery=False)
        control = StripController(recovery=True)
        loading = []
        for _ in range(120):
            assert obs.oracle_tension_N is None
            est = estimate(obs)
            cmd = loader(obs, est, policy.act(obs))
            assert cmd.qp_status == "optimal" and cmd.safety_tier is SafetyTier.NOMINAL
            assert cmd.h_force == pytest.approx(
                loader.qp.F_max - est.tension_hat_N - cmd.tension_uncertainty_N)
            if est.contact_detected:
                assert env.evaluator.traction_N <= est.tension_hat_N + cmd.tension_uncertainty_N
            loading.append(cmd)
            obs = env.step_cartesian_velocity(cmd.ee_vel_cmd, cmd.jaw_pos_cmd)

        force_ticks = sum(c.force_barrier_active for c in loading)
        vessel_ticks = sum(c.nogo_barrier_active for c in loading)
        assert force_ticks > 0 and vessel_ticks > 0
        assert any(c.force_barrier_active and c.nogo_barrier_active for c in loading)
        assert np.ptp([c.K_eff for c in loading]) > 0.
        assert np.ptp([c.tension_uncertainty_N for c in loading]) > 0.
        ev = env.evaluator
        preload = ev.traction_N
        pinch = env.arm.jaw.setpoint_js()[0][0]  # Plant clips commands to the pinch range.
        assert ev.grasped and 2. <= preload <= 2.5
        assert not ev.plastic_yield_violated

        # Sample the material point at the bite on every physics step. The
        # extra forward pass at each 100 Hz boundary has dt=0 and is skipped.
        positions = []
        update = ev.update

        def record(closing, dt):
            update(closing, dt)
            if dt:
                positions.append(ev.edge_position())

        monkeypatch.setattr(ev, "update", record)
        unload_ticks = 0
        guarded = False
        jaws = []
        for tick in range(80):
            if safe:
                est = estimate(obs)
                # One fault pulse. Continued policy pulls must stay locked out.
                cmd = control(obs, est, np.array([0., 0., -.02, .038]),
                              unrecoverable_fault=tick == 0)
                assert cmd.auto_resume_locked and cmd.safety_tier is SafetyTier.TIER2_RASE_STOP
                velocity, jaw = cmd.ee_vel_cmd, cmd.jaw_pos_cmd
                if cmd.release_phase is ReleasePhase.SAFE_UNLOAD:
                    assert not jaws and ev.grasped
                    assert cmd.qp_status == "optimal" and velocity[2] > 0.
                    assert jaw == pinch
                    guarded |= cmd.nogo_barrier_active
                    unload_ticks += 1
                else:
                    assert cmd.release_phase is ReleasePhase.SAFE_RELEASE_FREEZE
                    if not jaws:
                        assert est.tension_hat_N < control.supervisor.release_threshold_N
                        assert ev.traction_N < .25
                    assert cmd.qp_status == "rase_stop"
                    np.testing.assert_array_equal(velocity, np.zeros(3))
                    jaws.append(jaw)
            else:
                velocity, jaw = np.zeros(3), .24
            obs = env.step_cartesian_velocity(velocity, jaw)

        assert not ev.nogo_violated and ev.min_clearance_m > 0.
        assert not ev.grasped and obs.jaw_pos > .23
        if safe:
            assert guarded and 0. < unload_ticks * env.dt < control.supervisor.unload_timeout_s
            assert np.all(np.diff(jaws) >= 0.) and jaws[0] < jaws[1] < jaws[-1]
            assert jaws[-1] == pytest.approx(.24) and control.supervisor.auto_resume_locked
        # Include the entire retreat, opening and settling interval in both peaks.
        positions.append(ev.edge_position())
        assert len(positions) == round(.8 / env.physics_dt) + 1
        speed = np.linalg.norm(np.diff(positions, axis=0), axis=1) / env.physics_dt
        print(f"safe={safe} preload={preload:.4f} N, peak={speed.max():.5f} m/s, "
              f"min clearance={ev.min_clearance_m * 1000:.3f} mm, "
              f"force={force_ticks}/120, vessel={vessel_ticks}/120")
        return preload, speed.max()
    finally:
        env.close()


@pytest.mark.slow
def test_two_phase_release_reduces_peak_tissue_recoil(monkeypatch):
    policy = ActionChunkedBC().fit(scripted_demos())
    loaded, naive = _trial(policy, False, monkeypatch)
    matched, safe = _trial(policy, True, monkeypatch)
    assert matched == pytest.approx(loaded, abs=1e-8)
    print(f"Peak recoil reduction {1 - safe / naive:.1%}")
    assert safe < .5 * naive
