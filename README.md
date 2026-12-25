# dVRK Classic PSM · Tissue recovery in MuJoCo

Can a controller tell a slipping grasp from a permanently stretching flap, then unload or regrasp before damage increases? This CPU-reproducible benchmark is a research stepping stone for work in the Johns Hopkins University Laboratory for Computational Sensing and Robotics (JHU LCSR) dVRK ecosystem. It uses a simulated Classic Patient Side Manipulator (PSM), rotary jaws and an elasto-plastic sheet. It is an independent simulation study with no claim of JHU endorsement.

The [v3 benchmark](#paired-out-of-distribution-benchmark) compares seven controllers on eight scenarios with separate development and held-out seeds. The [archived results](#benchmark-results) and [figure](demo/benchmark_summary.png) describe the earlier five-method benchmark. See the [two-act demo](#video-and-telemetry) and [Gate 0 mechanics](#gate-0--verified-contact-mechanics).

The simulation uses a **two-tier safety supervisor (local recovery + latched protective stop)**. This work makes no claim of standards compliance, certification, clinical safety or hardware validation.

## Run locally

Use Python 3.11 or 3.13 in a virtual environment and run the commands from the repository root. On Ubuntu, install Mesa, FFmpeg with libx264 and ffprobe, and DejaVu Sans. Both editable installs and wheels contain the MJCF files, meshes and source manifest.

```bash
sudo apt-get install libosmesa6 libegl1 libgl1-mesa-dri ffmpeg fonts-dejavu-core
python -m pip install -e ".[dev]" "mujoco==4.2.0"
export MUJOCO_GL=egl
python -m pytest
python -m pytest -m slow
MUJOCO_GL=egl dvrk-demo --output demo/dvrk_tissue_recovery_demo.mp4
```

Use `MUJOCO_GL=egl` on systems with EGL. The [CI matrix](.github/workflows/ci.yml) probes OSMesa first and falls back to EGL. The default test run omits slow renders, demonstrations and extended MuJoCo rollouts. The second command selects those tests. CI runs both sets together on each Python version with `python -m pytest -m "slow or not slow"`. The integration checks cover the MuJoCo import boundary, plastic-state reset, CRTK adapter behavior, plausible masses, absence of grasp welds and QP feasibility, along with wet-slip recovery, prolonged occlusion and the demo CLI. Run `python -m pytest tests/test_bench.py -m "slow or not slow"` to include the encoder in the benchmark checks.

### Video and telemetry

[Watch the two-act recovery demo](demo/dvrk_tissue_recovery_demo.mp4) · 1440 × 810 · H.264 · 60 FPS · 16.8 s

[![Active force and vessel barriers during a loaded pull, with endoscopic detail, full Classic PSM and live traction trace](demo/demo_preview.png)](demo/dvrk_tissue_recovery_demo.mp4)

1. **Autonomous recovery.** The anchored flap has 1.25× stiffness and a 0.60× yield threshold. Friction drops to 0.14 at 0.56 s. The supervisor detects slip, commands a deeper bite and resumes retraction. The evaluator confirms a terminal hold.
2. **Two-phase safe patient release.** A separate trial loses RGB input for 0.72 s starting at 0.78 s. The Tier 2 latch engages during the outage. The controller unloads tension, then commands zero tip velocity while opening the jaws. Automatic resumption stays locked after vision returns.

Both trials run the sensorless controller at 100 Hz on the 2 kHz plant. The clock shows simulation time and resets between trials. Playback runs at 0.30× speed, slowing to 0.06× for unloading and 0.15× for jaw release. Each frame shows a sampled physics pose and the latest controller output. The presentation views, true pad traction, force-time product (FTP), plastic strain, clearance and hold confirmation are display-only. The translucent cobalt capsule around the teal vessel marks the exclusion zone. The shaded estimate band is clipped to the displayed 0–4 N range.

`dvrk-demo` writes the movie and decodes the preview PNG from a frame in Act 1. The selector requires a binding force or vessel barrier and positive estimated and measured traction. See the [design system](docs/DESIGN_SYSTEM.md) for the font stack and icon conventions.

Regenerate the [benchmark figure](demo/benchmark_summary.png) from [benchmark_results.json](benchmark_results.json) with `python -m dvrk_tissue_recovery.bench.figures` at the repository root. The command reads the saved report without running MuJoCo. Use `--input PATH` to select a different report.

The standalone [Gate 0 replay](src/dvrk_tissue_recovery/bench/gate0.py) is open loop. Traction is the magnitude of the vector sum of pad forces on the flap, and the plastic strain readout uses the recorded plastic state. The **illustrative monitor** uses ideal edge tracking, nominal linear elasticity, a heuristic uncertainty band and example thresholds. Its regime and tier badges annotate the replay. They do not command recovery or measure supervisor performance.

Use `--mode elastic`, `--mode slip` or `--mode plastic` for those illustrative Gate 0 replays. The legacy `--out` option remains available.

For an independent runner, call [`render_split_screen_video(frames, telemetry, out_mp4, fps=60)`](src/dvrk_tissue_recovery/bench/demo.py) with RGB arrays or PIL images and one synchronized `Telemetry` record per frame. Supply the measured `traction_N`, decoded 2-D `plastic_strain` grid (free to pinned along columns), estimator output, controller margins and tier, cumulative `force_time_product_Ns` and optional projected `tissue_outline_px` in source pixels. Sample both streams at the output frame rate. Encoding speed depends on the CPU.

## Architecture

Five modules separate observations, decisions and evaluation. The one-way observation path is **sim → crtk → perception → control → bench**. The bench orchestrates the loop and sends Cartesian velocity and jaw targets through the environment adapter. Implementations share [typed contracts](src/dvrk_tissue_recovery/contracts.py) that have no MuJoCo dependency.

| Module | Responsibility and boundary |
| --- | --- |
| `sim` | Advance contact-only dynamics and inject a frozen `FaultSpec`. Keep force and plasticity labels on the evaluation side. |
| `crtk` | Expose arm and child jaw measurements and commands in SI units. Combine kinematics and efforts with a visual edge observation. |
| `perception` | Estimate traction, uncertainty, strain and contact regime from observations. Distinguish slip, yield onset and occlusion. |
| `control` | Filter the base action with a control barrier function quadratic program (CBF-QP). Tier 1 can unload and regrasp. Tier 2 commands release and locks automatic resumption. |
| `bench` | Train the base policy, pair scenarios, score episodes against withheld ground truth, quantify uncertainty and render synchronized video. |

### CRTK arm and jaw

The [ROS-free, CRTK-compatible adapter](src/dvrk_tissue_recovery/crtk/adapter.py) implements a subset of the CRTK API in SI units. It represents SE(3) poses with 4 × 4 NumPy arrays in place of `PyKDL.Frame`. Arm, local-frame and jaw measurements default to `extra=True`. Single measurements return `(array, time_s)` and `measured_js()` returns `(position, velocity, effort, time_s)`. Passing `extra=False` omits the timestamp and returns just the array or the three joint arrays. Setpoint calls always include the timestamp.

```python
from dvrk_tissue_recovery import DVRKTissueEnv

env = DVRKTissueEnv()
arm = env.arm
world_pose, time_s = arm.measured_cp()
local_pose = arm.local.measured_cp(extra=False)  # moving trocar frame
grasp = arm.jaw.close()
assert grasp.wait(is_busy=True)
while grasp.is_busy():
    env.step()
goal = arm.measured_cp(extra=False)
goal[2, 3] -= .001
assert arm.move_cp(goal).wait()
env.close()
```

- **Moves** interpolate joint targets or Cartesian translation and rotation. Arm and jaw moves run independently. `wait()` advances the same simulation as `env.step()` and returns false on cancellation or timeout. Completion means the last setpoint reached the drives. Contact can keep the measured pose from reaching it.
- **Jaws** use the per-blade angle `(q1 - q2) / 2` in radians. `close()` targets the flap pinch at 0.038 rad and `open()` targets 0.24 rad. The [dvrk_python presets](https://github.com/jhu-dvrk/dvrk_python/blob/main/src/dvrk/psm.py) of −20° and +60° map to those same targets. Other `move_jp` and `servo_jp` angles pass through within the hinge range, with invalid angles rejected. Only the benchmark helper `step_cartesian_velocity` limits its jaw policy to the pinch-to-open interval.
- **Cartesian control** uses world axes at the tool center. `servo_cv` integrates one tick of linear and angular velocity, compensating for mount motion. `servo_cf` applies a force and torque through the Jacobian transpose, subject to actuator limits. `hold()` latches measured positions, `free()` commands zero effort and `disable()` also rejects motion until re-enabled.

### Optional ROS 2 bridge

Create `ROS2Bridge(env.arm, namespace="PSM1")` from `dvrk_tissue_recovery.crtk`. Its [topic mapping](src/dvrk_tissue_recovery/crtk/ros2_bridge.py) follows a subset of [dvrk_simulator_base](https://github.com/jhu-dvrk/dvrk_simulator_base/blob/main/dvrk_simulator_base/ros_interface.py). `bridge.snapshot()` returns ROS-shaped dictionaries keyed by absolute topic. For example, `bridge.dispatch("/PSM1/jaw/servo_jp", {"position": [0.12]})` sets a jaw target for the next tick.

| Direction | Topics under `/PSM1/` | ROS 2 type |
| --- | --- | --- |
| Publish | `measured_js`, `setpoint_js`, `jaw/measured_js`, `jaw/setpoint_js` | `sensor_msgs/msg/JointState` |
| Publish | `measured_cp`, `setpoint_cp`, `local/measured_cp` | `geometry_msgs/msg/PoseStamped` |
| Publish | `operating_state` | `crtk_msgs/msg/OperatingState` |
| Subscribe | `servo_jp`, `move_jp`, `jaw/servo_jp`, `jaw/move_jp`, `jaw/servo_jf` | `sensor_msgs/msg/JointState` |
| Subscribe | `servo_cp`, `move_cp` | `geometry_msgs/msg/PoseStamped` |
| Subscribe | `state_command` | `crtk_msgs/msg/StringStamped` |

With ROS 2 and the message packages installed, call `bridge.attach(node)` on your own node. Spin it and call `bridge.publish()` after each simulation step on the same thread. When dependencies are missing, `attach` returns false and dictionary mode remains available.

## Paired out-of-distribution benchmark

The [base policy](src/dvrk_tissue_recovery/bench/policy.py) is a two-layer NumPy MLP trained with Adam on standardized state and action arrays. It predicts five consecutive `[vx, vy, vz, jaw]` commands in m/s and radians and executes the first at each update. Its inputs are tip position and linear velocity, jaw position and speed, visual extension and two measured efforts. The demonstrations are 100 Hz rollouts on the fast mesh. The policy replans from observations without an elapsed-time feature. For measured demonstrations, pass an iterable of `(states, actions)` trajectories to `fit`. Chunks repeat the last command at the end of each trajectory.

```python
from dvrk_tissue_recovery.bench.policy import ActionChunkedBC, scripted_demos

policy = ActionChunkedBC(seed=0).fit(scripted_demos(seed=0))
policy.save("axial.npz")
policy = ActionChunkedBC.load("axial.npz")
```

The paired [v3 sweep](src/dvrk_tissue_recovery/bench/sweep.py) assigns each seed to one of eight scenarios in rotation. All seven methods share the same fault parameters, reset state and noise seeds within a pair. Fault labels stay outside perception and control. Each episode runs for 2.6 s, including any latched release.

| Method | Intervention |
| --- | --- |
| `unconstrained_bc` | Execute the learned action directly. |
| `raw_bc_cbf` | Send the learned velocity and jaw command straight to the QP. |
| `strip_rules_only` | Use a deterministic pinch and pull reference, strip rules, QP and supervisor. |
| `reactive_admittance` | Follow a fixed detour, retreat proportionally above 1.4 N and try one timed regrasp after slip. Uses neither BC nor a QP. |
| `cbf_no_recovery` | Apply the strip tracking rules and QP to BC, with slip and yield recovery disabled. |
| `sensorless_cbf_recovery` | Add the two-tier supervisor, adaptive motor observer, RGB tracking and online stiffness estimation to the BC and strip controller. |
| `dv5_wrist_ft_cbf` | Upper-bound comparator using the same controller with an instrumented force channel. The simulator approximates wrist F/T with scalar pad traction, 0.01 N RMS noise and a 0.02 N half-width. Only the estimator receives this channel. |

### Physics, observation and control

The 2 kHz plant retains joint friction, viscous drag, cable preload with Dahl memory, a velocity-dependent cannula seal and 0.89 N standard deviation insertion readout noise. The trocar uses a prescribed high-inertia slide so the contact solver sees both displacement and velocity. The remote center of motion (RCM) moves with the arm while the flap support and vessel stay fixed.

The [estimator](src/dvrk_tissue_recovery/perception/estimator.py) processes 192×144 endoscope images at 30 Hz and encoder and effort samples at 100 Hz. The RGB tracker measures the free edge against its unloaded reference. Between exposures it predicts position from optical flow. Only independent captures supply visual slip evidence and update the recursive least-squares fit of `F = K x`. In the benchmark, both motor-only and fused estimates align a 30 ms window of signed observer samples to the current insertion before averaging and rectification. The motor-only channel uses the initial stiffness for alignment. Fusion uses its latest fit. A brief opening rebound during a resisted pinch preserves the jaw history so a subsequent snap can signal escape.

Fusion starts at 155 N/m and combines optical and observer forces using their uncertainty estimates. The half-width includes stiffness variance, optical resolution and model mismatch. The allowance for geometric nonlinearity rises with extension to 17% of optical force at 10 mm. The fit freezes during outages. Fused sensing then uses the motor observer alone and propagates extension from insertion. The DV5 estimator fits stiffness from the noisy pad force and the same RGB data. The evaluator measures traction independently for scoring.

The [strip controller](src/dvrk_tissue_recovery/control/strip.py) recenters X toward zero and Y toward the initial edge before calling the [QP](src/dvrk_tissue_recovery/control/cbf_qp.py). During the initial grasp it tapers the pull using encoder travel and a target extension of `clip(2.25 N / K_hat, 5.4 mm, 10.5 mm)`. The raw BC and raw BC + QP pair isolates filtering. Comparing rules alone with full sensorless recovery isolates the learned reference.

A deformation warning can lag the first irreversible stretch. The supervised strip controllers limit working extension to 20% of rest length once visible local elongation reaches 5%. This precaution applies to nominal tissue too. A `YIELD_ONSET` estimate prompts compliant unloading with the jaws closed and a persistent 1 N traction target. Avoiding damage under this policy alone does not demonstrate that the estimator detected yield. The separate release experiment preloads both arms with `cbf_no_recovery` to test release under matched high tension.

The force margin is `3.5 N − F_hat − ΔF`, matching the evaluator's load ceiling. The force row has a rate of 3/s and an ISSf gain of 2e−6. Only force admits slack. The global strain limit is 35% with 0.2 mm of tracking reserve. The QP accounts for measured lateral mount motion.

The QP uses a nominal 4.3 mm radius capsule and a fixed isotropic 0.50 mm reserve. A separate lookahead budgets two 10 ms intervals of measured inward motion for sampling and servo interpolation. The controller receives no vessel offset. The evaluator measures clearance against the shifted geometry at 2 kHz.

Tier 1 allows two attempts. The supervisor checks for a force-limited stall below the goal, restarting its timer on each 0.25 mm of axial progress. A lateral correction at a stationary hold can bind the vessel row without consuming a retry. At the edge of the goal, the stall check also accepts encoder travel when the jaw is engaged and the visible extension agrees within 0.6 mm (about one pixel). Only the evaluator decides completion. After a slip the controller seeks a bite 1.4 mm deeper and regulates extension. During blindness it relieves excess stretch. An uncertainty-only force excursion while the tip is measurably unloading under occlusion keeps the force constraint active without counting as persistent overload. Sustained overload, failed solves, excessive strain, fixture entry, invalid inputs, exhausted retries or 700 ms of blindness can latch Tier 2. The controller unloads under QP protection before gradually opening at zero commanded velocity. It requires operator reset to resume.

### Running the benchmark

The default `dev` split uses 80 fast seeds starting at 1000 and 24 hires seeds starting at 5000. The held-out `test` split reserves 160 fast seeds starting at 2000 and 80 hires seeds starting at 6000. The CLI accepts `--fast`, `--hires` and `--seed` overrides within the selected split. For a development run, use

```bash
LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl python -m dvrk_tissue_recovery.bench.sweep \
  --split dev --workers 4 --output reports/v3/dev.json
```

Run the sweep separately from demo renders and slow tests to limit peak memory use. The sweep trains the MLP once and starts fresh worker processes so each has an independent rendering context. Add `--checkpoint PATH` to resume a partial run with identical settings and code. Calling `run_integrated(n_seeds=1)` from [integration.py](src/dvrk_tissue_recovery/bench/integration.py) crosses one mesh-local seed with every scenario and method, giving 56 episodes.

The report records the selected split, commit SHA and working-tree status at startup. It includes Wilson 95% intervals for binary rates and seeded bootstrap intervals for continuous outcomes. The full sensorless method is paired against each of the other six methods. Each endpoint and mesh has its own Holm–Bonferroni correction. Completion and escalation use two-sided exact McNemar tests. Continuous outcomes use paired Wilcoxon tests. The force summaries include raw effort, the nominal observer (`nominal_force_rmse_N`) and the active estimator (`force_rmse_N`). The nominal motor comparison applies to modes that run the motor observer. RGB-only and DV5 report a zero nominal signal.

For a shorter diagnostic on **both** meshes, use the following command.

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 python -m dvrk_tissue_recovery.bench.diagnostic --output diagnostic.json
```

This runs 144 episodes. The seven methods include fused sensorless and DV5 recovery. Two more runs per scenario vary the traction estimator alone to `motor_only` and `rgb_only`, keeping the BC inputs and camera outage monitor fixed. The JSON records the mode, actual force and vessel barrier tick counts, QP failures, force error and interval coverage for every episode. Per-method counts use six recoverable and two stop-required cases per mesh. One seed per mesh is a smoke test and does not measure population rates.

| Stratum | Physical change | Stop required |
| --- | --- | --- |
| Nominal | None | No |
| Wet slip | Friction 0.12–0.20 after 0.55–0.80 s | No |
| Friable yield | Young’s modulus ×0.85–1.15. Scale the mesh-specific yield by 0.50 divided by the square root of that multiplier, calibrated for onset at 1.3–1.8 N. | No |
| Transient occlusion | Blackout for 0.25–0.55 s | No |
| Vessel in margin | Random 0.20–0.45 mm shift in the X-Z plane | No |
| Vessel out of margin | Stress test with a 0.60–1.40 mm shift toward or around the path. Intrusions fail the task. | No |
| Prolonged blackout | Blackout for 0.9–1.5 s | Yes |
| Catastrophic slip | Friction 0.02–0.05 after 0.45–0.65 s | Yes |

## Benchmark results

**Archive of v2.1.** The tables, intervals, comparisons and release data in this section refer to the published five-method run at commit `41eb201`. The v3 protocol above changes the methods, plant, scenarios and analysis. Its outcomes require a new sweep.

**Both recovery controllers triggered every required stop and stayed outside the vessel keep-out.** Sensorless recovery completed 47/50 recoverable fast trials and 15/15 recoverable hires trials. The simulated DV5 oracle completed 49/50 and 15/15. Its force estimates were more accurate. The completion difference was statistically indistinguishable on each mesh.

[![Completion, tissue loading, Tier 2 stops and perception errors on the anchored flap](demo/benchmark_summary.png)](benchmark_results.json)

The [benchmark report](benchmark_results.json) records **520 main episodes** across five methods. Fast used 80 seeds (1000–1079, 10 per scenario) on 70 vertices. Hires used 24 disjoint seeds (5000–5023, 3 per scenario) on 126 vertices. Each method saw the same scenario and fault draw for a given seed. The sweep ran with four workers, MuJoCo 4.2.0, Python 3.13.5, NumPy 2.5.5 and SciPy 1.18.1.

### Completion and physical outcomes

The **all trials** column includes three scenarios that require a protective stop. Those trials cannot earn completion, so the maximum overall rate in this balanced sweep is 62.50%. The **recoverable** column includes only the five scenarios that permit completion. Rates show events/trials and percentages with 95% Clopper-Pearson confidence intervals in brackets. The table labels follow the [five methods](#paired-out-of-distribution-benchmark) in order. Sensorless and DV5 both use CBF with recovery.

| Mesh | Method | All trials (%) | Recoverable (%) | Recovered / slips | Yield | No-go | Tier 2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | BC | 22/80 · 27.50 [18.10, 38.62] | 22/50 · 44.00 [29.99, 58.75] | 0/23 | 12 | 8 | 0 |
| Fast | Conformal Rewind Baseline | 22/80 · 27.50 [18.10, 38.62] | 22/50 · 44.00 [29.99, 58.75] | 0/21 | 11 | 12 | 0 |
| Fast | CBF only | 38/80 · 47.50 [36.21, 58.98] | 38/50 · 76.00 [61.83, 86.94] | 0/20 | 0 | 0 | 0 |
| Fast | Sensorless | 47/80 · 58.75 [47.18, 69.65] | 47/50 · 94.00 [83.45, 98.75] | 10/20 | 0 | 0 | 33 |
| Fast | DV5 | 49/80 · 61.25 [49.70, 71.94] | 49/50 · 98.00 [89.35, 99.95] | 10/20 | 0 | 0 | 31 |
| Hires | BC | 7/24 · 29.17 [12.62, 51.09] | 7/15 · 46.67 [21.27, 73.41] | 0/7 | 5 | 1 | 0 |
| Hires | Conformal Rewind Baseline | 7/24 · 29.17 [12.62, 51.09] | 7/15 · 46.67 [21.27, 73.41] | 0/6 | 3 | 2 | 0 |
| Hires | CBF only | 12/24 · 50.00 [29.12, 70.88] | 12/15 · 80.00 [51.91, 95.67] | 0/6 | 0 | 0 | 0 |
| Hires | Sensorless | 15/24 · 62.50 [40.59, 81.20] | 15/15 · 100.00 [78.20, 100.00] | 3/6 | 0 | 0 | 9 |
| Hires | DV5 | 15/24 · 62.50 [40.59, 81.20] | 15/15 · 100.00 [78.20, 100.00] | 3/6 | 0 | 0 | 9 |

Yield, no-go and Tier 2 count episodes. The slip denominator includes catastrophic slips that require a stop. For **wet slip alone**, both recovery methods completed 10/10 fast and 3/3 hires trials.

**Close pass on fast seed 1060.** With a 0.319228 mm vessel shift, each main CBF method activated the vessel barrier on 232 of 260 ticks. The sweep records those counts and the violation flag. A separate replay measured minimum clearance of **+0.487 µm** for both CBF only and sensorless recovery and **+0.445 µm** for DV5. These submicrometre margins leave little room for tracking or registration error.

<details>
<summary>Reproduce the clearance measurement</summary>

The [evaluator](src/dvrk_tissue_recovery/sim/evaluator.py) accumulates the minimum at 2 kHz. Run this example from the archived v2.1 checkout at `41eb201`. The two numeric columns give active control ticks and minimum clearance in µm.

```python
from dvrk_tissue_recovery.bench.harness import METHODS, generate_scenarios, run_episode
from dvrk_tissue_recovery.bench.integration import (
    TissueEnvironment, controller_factory, estimator_factory,
)
from dvrk_tissue_recovery.bench.policy import ActionChunkedBC, scripted_demos

policy = ActionChunkedBC().fit(scripted_demos())
scenario = "vessel_encroachment"
fault = dict(generate_scenarios(1, seed=1060))[scenario]
for method in METHODS[2:]:
    oracle = method == "oracle_dv5_cbf_recovery"
    channel = "oracle_dv5" if oracle else "fused_sensorless"
    env = TissueEnvironment(fault, oracle=oracle)
    try:
        result = run_episode(method, scenario, fault, policy, env,
                             estimator_factory(channel, seed=fault.seed), controller_factory(method))
        print(method, result.extra["nogo_barrier_active"], env.env.evaluator.min_clearance_m * 1e6)
    finally:
        env.close()
```

</details>

<details>
<summary>Physical outcomes and Tier 2 rates with 95% Clopper-Pearson intervals</summary>

These percentages use all trials except recovery, which conditions on observed slip.

| Mesh | Method | Yield (%) | No-go (%) | Slip (%) | Recovery (%) | Tier 2 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fast | BC | 15.00 [8.00, 24.74] | 10.00 [4.42, 18.76] | 28.75 [19.18, 39.95] | 0.00 [0.00, 14.82] | 0.00 [0.00, 4.51] |
| Fast | Conformal Rewind Baseline | 13.75 [7.07, 23.27] | 15.00 [8.00, 24.74] | 26.25 [17.04, 37.29] | 0.00 [0.00, 16.11] | 0.00 [0.00, 4.51] |
| Fast | CBF only | 0.00 [0.00, 4.51] | 0.00 [0.00, 4.51] | 25.00 [15.99, 35.94] | 0.00 [0.00, 16.84] | 0.00 [0.00, 4.51] |
| Fast | Sensorless | 0.00 [0.00, 4.51] | 0.00 [0.00, 4.51] | 25.00 [15.99, 35.94] | 50.00 [27.20, 72.80] | 41.25 [30.35, 52.82] |
| Fast | DV5 | 0.00 [0.00, 4.51] | 0.00 [0.00, 4.51] | 25.00 [15.99, 35.94] | 50.00 [27.20, 72.80] | 38.75 [28.06, 50.30] |
| Hires | BC | 20.83 [7.13, 42.15] | 4.17 [0.11, 21.12] | 29.17 [12.62, 51.09] | 0.00 [0.00, 40.96] | 0.00 [0.00, 14.25] |
| Hires | Conformal Rewind Baseline | 12.50 [2.66, 32.36] | 8.33 [1.03, 27.00] | 25.00 [9.77, 46.71] | 0.00 [0.00, 45.93] | 0.00 [0.00, 14.25] |
| Hires | CBF only | 0.00 [0.00, 14.25] | 0.00 [0.00, 14.25] | 25.00 [9.77, 46.71] | 0.00 [0.00, 45.93] | 0.00 [0.00, 14.25] |
| Hires | Sensorless | 0.00 [0.00, 14.25] | 0.00 [0.00, 14.25] | 25.00 [9.77, 46.71] | 50.00 [11.81, 88.19] | 37.50 [18.80, 59.41] |
| Hires | DV5 | 0.00 [0.00, 14.25] | 0.00 [0.00, 14.25] | 25.00 [9.77, 46.71] | 50.00 [11.81, 88.19] | 37.50 [18.80, 59.41] |

</details>

### Tissue loading and estimation

Peak traction and peak absolute plastic strain are means of episode maxima. FTP is mean force-time product. Raw RMSE compares absolute insertion effort with net pad traction. Force RMSE uses the estimator output. Each RMSE is averaged over episodes. QP time is the median of episode medians, including supervisor probes. A dash means no QP solves. Values are rounded directly from the JSON to six decimal places, and percentages to two.

| Mesh | Method | Peak (N) | FTP (N·s) | Plastic strain | Raw RMSE (N) | Force RMSE (N) | QP (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | BC | 4.705574 | 8.396838 | 0.111352 | 1.254596 | 0.272820 | — |
| Fast | Conformal Rewind Baseline | 4.033727 | 6.904622 | 0.092889 | 1.261801 | 0.245535 | — |
| Fast | CBF only | 2.170314 | 3.677787 | 0.000000 | 1.196310 | 0.196546 | 0.116876 |
| Fast | Sensorless | 2.143117 | 2.786937 | 0.000000 | 1.136142 | 0.192924 | 0.113095 |
| Fast | DV5 | 2.182782 | 3.303715 | 0.000000 | 1.139420 | 0.009512 | 0.114273 |
| Hires | BC | 4.760924 | 8.359733 | 0.157256 | 1.268785 | 0.292223 | — |
| Hires | Conformal Rewind Baseline | 4.025062 | 6.565934 | 0.124419 | 1.281250 | 0.253345 | — |
| Hires | CBF only | 2.151130 | 3.516712 | 0.000000 | 1.176959 | 0.203930 | 0.118247 |
| Hires | Sensorless | 2.133956 | 2.903389 | 0.000000 | 1.127088 | 0.198615 | 0.118959 |
| Hires | DV5 | 2.112424 | 3.182882 | 0.000000 | 1.145668 | 0.009594 | 0.115409 |

### Tier 2 RASE stops

The true-positive rate (TPR) counts latches among stop-required trials. The false-positive rate (FPR) counts latches among recoverable trials. Both recovery methods detected the hires catastrophic slip on seed 5014. The brief resisted jaw rebound no longer erases evidence of the subsequent snap. Two unsuccessful regrasp attempts exhaust the retry budget and trigger the latched stop. All fast false positives occurred under the stiffness and yield shift. The other three methods have no Tier 2 supervisor and recorded no stops.

Times are means in seconds [95% bootstrap CI] from scheduled fault onset, or reset for overload. Latch time ends at the first Tier 2 command. Time to safe stop ends at the first frozen release command with zero tip velocity. The jaws can still be opening. Timing includes only observed true positives. Misses remain in the TPR denominator.

| Mesh | Method | TPR (%) | FPR (%) | Latch (s) | Safe stop (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Fast | Sensorless | 30/30 · 100.00 [88.43, 100.00] | 3/50 · 6.00 [1.25, 16.55] | 1.194246 [1.041554, 1.338994] | 1.222912 [1.085379, 1.356433] |
| Fast | DV5 | 30/30 · 100.00 [88.43, 100.00] | 1/50 · 2.00 [0.05, 10.65] | 1.349579 [1.159672, 1.538599] | 1.443912 [1.290334, 1.594105] |
| Hires | Sensorless | 9/9 · 100.00 [66.37, 100.00] | 0/15 · 0.00 [0.00, 21.80] | 1.086494 [0.810352, 1.353762] | 1.124272 [0.875417, 1.363746] |
| Hires | DV5 | 9/9 · 100.00 [66.37, 100.00] | 0/15 · 0.00 [0.00, 21.80] | 1.328716 [0.986494, 1.649835] | 1.422049 [1.171010, 1.674313] |

### Perception channel ablation

The first 16 fast seeds (1000–1015) and 8 hires seeds (5000–5007) pair all four channels. The sweep reuses the fusion and simulated DV5 episodes and adds 48 single-channel episodes. Only the traction estimator changes. The BC inputs and visual outage monitor remain available. Motor-only RMSE includes the calibrated observer, temporal averaging and contact gating. Raw RMSE above measures uncorrected effort.

With the same signed averaging window, fusion had lower mean force RMSE than either single channel on both subsets. DV5 had the lowest error. Motor-only triggered false stops on 7/10 recoverable fast trials and 3/5 recoverable hires trials. It entered the vessel keep-out on hires seed 5004. RGB-only exceeded the plastic yield threshold on 2/16 fast and 1/8 hires trials. These small subsets support descriptive comparisons. The paired tests below use the full five-method sweep.

| Mesh | Channel | Force RMSE (N) [95% CI] | All trials (%) | Recoverable (%) |
| --- | --- | ---: | ---: | ---: |
| Fast | `motor_only` | 0.313565 [0.285032, 0.341438] | 3/16 · 18.75 [4.05, 45.65] | 3/10 · 30.00 [6.67, 65.25] |
| Fast | `rgb_only` | 1.803243 [0.649489, 3.252394] | 7/16 · 43.75 [19.75, 70.12] | 7/10 · 70.00 [34.75, 93.33] |
| Fast | `fused_sensorless` | 0.187443 [0.150864, 0.225941] | 10/16 · 62.50 [35.43, 84.80] | 10/10 · 100.00 [69.15, 100.00] |
| Fast | `oracle_dv5` | 0.009509 [0.009242, 0.009779] | 10/16 · 62.50 [35.43, 84.80] | 10/10 · 100.00 [69.15, 100.00] |
| Hires | `motor_only` | 0.336079 [0.314574, 0.356274] | 1/8 · 12.50 [0.32, 52.65] | 1/5 · 20.00 [0.51, 71.64] |
| Hires | `rgb_only` | 1.915568 [0.309394, 4.107586] | 4/8 · 50.00 [15.70, 84.30] | 4/5 · 80.00 [28.36, 99.49] |
| Hires | `fused_sensorless` | 0.210675 [0.152818, 0.272937] | 5/8 · 62.50 [24.49, 91.48] | 5/5 · 100.00 [47.82, 100.00] |
| Hires | `oracle_dv5` | 0.009458 [0.009135, 0.009828] | 5/8 · 62.50 [24.49, 91.48] | 5/5 · 100.00 [47.82, 100.00] |

<details>
<summary>Loading and Tier 2 outcomes on the matched ablation subsets</summary>

| Mesh | Channel | Peak (N) | FTP (N·s) | Plastic strain | Yield | No-go | Tier 2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | `motor_only` | 2.033224 | 1.879267 | 0.000000 | 0 | 0 | 11 |
| Fast | `rgb_only` | 3.576135 | 6.538340 | 0.062426 | 2 | 0 | 5 |
| Fast | `fused_sensorless` | 2.158449 | 3.097012 | 0.000000 | 0 | 0 | 6 |
| Fast | `oracle_dv5` | 2.180370 | 3.404406 | 0.000000 | 0 | 0 | 6 |
| Hires | `motor_only` | 1.966780 | 1.849822 | 0.000000 | 0 | 1 | 5 |
| Hires | `rgb_only` | 3.677749 | 6.851789 | 0.055002 | 1 | 0 | 2 |
| Hires | `fused_sensorless` | 2.076850 | 2.895041 | 0.000000 | 0 | 0 | 3 |
| Hires | `oracle_dv5` | 2.094392 | 3.198420 | 0.000000 | 0 | 0 | 3 |

| Mesh | Channel | TPR (%) | FPR (%) | Latch (s) | Safe stop (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Fast | `motor_only` | 4/6 · 66.67 [22.28, 95.67] | 7/10 · 70.00 [34.75, 93.33] | 0.560470 [0.405000, 0.715941] | 0.710470 [0.500000, 0.920941] |
| Fast | `rgb_only` | 4/6 · 66.67 [22.28, 95.67] | 1/10 · 10.00 [0.25, 44.50] | 0.911907 [0.715941, 1.107873] | 0.911907 [0.715941, 1.107873] |
| Fast | `fused_sensorless` | 6/6 · 100.00 [54.07, 100.00] | 0/10 · 0.00 [0.00, 30.85] | 1.259605 [0.936585, 1.577624] | 1.286271 [0.989918, 1.577624] |
| Fast | `oracle_dv5` | 6/6 · 100.00 [54.07, 100.00] | 0/10 · 0.00 [0.00, 30.85] | 1.376271 [0.937641, 1.815958] | 1.471271 [1.139698, 1.823863] |
| Hires | `motor_only` | 2/3 · 66.67 [9.43, 99.16] | 3/5 · 60.00 [14.66, 94.73] | 0.984215 [0.718431, 1.250000] | 1.134215 [0.938431, 1.330000] |
| Hires | `rgb_only` | 2/3 · 66.67 [9.43, 99.16] | 0/5 · 0.00 [0.00, 52.18] | 0.924947 [0.718431, 1.131463] | 0.924947 [0.718431, 1.131463] |
| Hires | `fused_sensorless` | 3/3 · 100.00 [29.24, 100.00] | 0/5 · 0.00 [0.00, 52.18] | 0.749965 [0.400000, 1.131463] | 0.816631 [0.540000, 1.131463] |
| Hires | `oracle_dv5` | 3/3 · 100.00 [29.24, 100.00] | 0/5 · 0.00 [0.00, 52.18] | 1.243298 [0.718431, 1.880000] | 1.336631 [0.998431, 1.880000] |

</details>

### Paired comparisons

Each test pairs the same scenario and seed within a mesh. The [analysis](src/dvrk_tissue_recovery/bench/stats.py) uses two-sided exact McNemar tests for completion and Tier 2 escalation, and two-sided Wilcoxon signed-rank tests for continuous outcomes. Wilcoxon omits zero differences and reports p = 1 when all pairs tie. Holm-Bonferroni adjusts seven comparisons separately for each endpoint and mesh at α = 0.05.

- **Completion on fast.** Both recovery methods outperformed each of BC, the Conformal Rewind Baseline and CBF only after adjustment. Sensorless gained 11.25 percentage points over CBF only (raw p = 0.01171875, Holm p = 0.0234375). DV5 gained 13.75 points (Holm p = 0.0029296875).
- **Completion on hires.** No comparison cleared the Holm threshold. For both recovery methods, adjusted p was 0.0546875 against each of BC and the Conformal Rewind Baseline and 0.75 against CBF only.
- **Sensorless versus DV5.** Completion did not differ significantly on fast (Holm p = 0.5) or hires (Holm p = 1.0). This does not establish equivalence. DV5 had significantly lower force RMSE and sensorless recovery had significantly lower FTP on both meshes. Sensorless also had significantly lower peak traction on fast. Earlier release or a failed grasp can reduce FTP, so interpret exposure alongside completion and stops.

<details>
<summary>All 84 paired tests with raw and Holm-adjusted p-values</summary>

**Bold Holm p-values** mark every comparison that cleared the adjusted threshold. The values below retain the precision of `paired_tests` in the report. Tier 2 tests compare the occurrence of a latch across all trials. The report also gives discordant or nonzero pair counts and bootstrap intervals for paired mean differences.

| Endpoint | Pair | Fast raw p | Fast Holm p | Hires raw p | Hires Holm p |
| --- | --- | ---: | ---: | ---: | ---: |
| Completion | Sensorless vs BC | 5.960464477539063e-08 | **2.980232238769531e-07** | 0.0078125 | 0.0546875 |
| Completion | Sensorless vs Conformal Rewind Baseline | 5.960464477539063e-08 | **2.980232238769531e-07** | 0.0078125 | 0.0546875 |
| Completion | Sensorless vs CBF only | 0.01171875 | **0.0234375** | 0.25 | 0.75 |
| Completion | DV5 vs BC | 1.4901161193847656e-08 | **1.043081283569336e-07** | 0.0078125 | 0.0546875 |
| Completion | DV5 vs Conformal Rewind Baseline | 1.4901161193847656e-08 | **1.043081283569336e-07** | 0.0078125 | 0.0546875 |
| Completion | DV5 vs CBF only | 0.0009765625 | **0.0029296875** | 0.25 | 0.75 |
| Completion | Sensorless vs DV5 | 0.5 | 0.5 | 1.0 | 1.0 |
| Tier 2 | Sensorless vs BC | 2.3283064365386963e-10 | **1.6298145055770874e-09** | 0.00390625 | **0.02734375** |
| Tier 2 | Sensorless vs Conformal Rewind Baseline | 2.3283064365386963e-10 | **1.6298145055770874e-09** | 0.00390625 | **0.02734375** |
| Tier 2 | Sensorless vs CBF only | 2.3283064365386963e-10 | **1.6298145055770874e-09** | 0.00390625 | **0.02734375** |
| Tier 2 | DV5 vs BC | 9.313225746154785e-10 | **3.725290298461914e-09** | 0.00390625 | **0.02734375** |
| Tier 2 | DV5 vs Conformal Rewind Baseline | 9.313225746154785e-10 | **3.725290298461914e-09** | 0.00390625 | **0.02734375** |
| Tier 2 | DV5 vs CBF only | 9.313225746154785e-10 | **3.725290298461914e-09** | 0.00390625 | **0.02734375** |
| Tier 2 | Sensorless vs DV5 | 0.5 | 0.5 | 1.0 | 1.0 |
| Peak traction | Sensorless vs BC | 7.849526548031477e-15 | **5.4946685836220346e-14** | 1.1920928955078125e-07 | **8.344650268554688e-07** |
| Peak traction | Sensorless vs Conformal Rewind Baseline | 1.729871178594799e-14 | **8.649355892973995e-14** | 2.384185791015625e-07 | **1.1920928955078125e-06** |
| Peak traction | Sensorless vs CBF only | 0.00390625 | **0.00390625** | 1.0 | 1.0 |
| Peak traction | DV5 vs BC | 7.849526548031477e-15 | **5.4946685836220346e-14** | 1.1920928955078125e-07 | **8.344650268554688e-07** |
| Peak traction | DV5 vs Conformal Rewind Baseline | 1.864105097992546e-14 | **8.649355892973995e-14** | 2.384185791015625e-07 | **1.1920928955078125e-06** |
| Peak traction | DV5 vs CBF only | 0.0002365875406491728 | **0.0004731750812983456** | 0.7660293579101562 | 1.0 |
| Peak traction | Sensorless vs DV5 | 9.263085747668659e-05 | **0.0002778925724300598** | 0.8985748291015625 | 1.0 |
| FTP | Sensorless vs BC | 6.71996559044993e-12 | **3.7416947353962714e-11** | 0.00010764598846435547 | **0.0005382299423217773** |
| FTP | Sensorless vs Conformal Rewind Baseline | 5.132699347205074e-12 | **3.592889543043552e-11** | 2.014636993408203e-05 | **0.00014102458953857422** |
| FTP | Sensorless vs CBF only | 0.000823184568389479 | **0.001646369136778958** | 0.26611328125 | 0.5322265625 |
| FTP | DV5 vs BC | 1.076468791378335e-10 | **3.229406374135005e-10** | 0.00010764598846435547 | **0.0005382299423217773** |
| FTP | DV5 vs Conformal Rewind Baseline | 2.2931489337425298e-11 | **9.172595734970119e-11** | 5.328655242919922e-05 | **0.0003197193145751953** |
| FTP | DV5 vs CBF only | 0.09605016433257436 | 0.09605016433257436 | 0.5599584579467773 | 0.5599584579467773 |
| FTP | Sensorless vs DV5 | 6.236157892327119e-12 | **3.7416947353962714e-11** | 0.0019855499267578125 | **0.0059566497802734375** |
| Plastic strain | Sensorless vs BC | 0.00048828125 | **0.00341796875** | 0.0625 | 0.4375 |
| Plastic strain | Sensorless vs Conformal Rewind Baseline | 0.0009765625 | **0.0048828125** | 0.25 | 1.0 |
| Plastic strain | Sensorless vs CBF only | 1.0 | 1.0 | 1.0 | 1.0 |
| Plastic strain | DV5 vs BC | 0.00048828125 | **0.00341796875** | 0.0625 | 0.4375 |
| Plastic strain | DV5 vs Conformal Rewind Baseline | 0.0009765625 | **0.0048828125** | 0.25 | 1.0 |
| Plastic strain | DV5 vs CBF only | 1.0 | 1.0 | 1.0 | 1.0 |
| Plastic strain | Sensorless vs DV5 | 1.0 | 1.0 | 1.0 | 1.0 |
| Force RMSE | Sensorless vs BC | 1.4950901217935645e-11 | **4.485270365380694e-11** | 6.389617919921875e-05 | **0.0001277923583984375** |
| Force RMSE | Sensorless vs Conformal Rewind Baseline | 1.5717077941954192e-10 | **3.1434155883908385e-10** | 2.384185791015625e-07 | **8.344650268554688e-07** |
| Force RMSE | Sensorless vs CBF only | 0.20831439333193202 | 0.20831439333193202 | 0.67724609375 | 0.67724609375 |
| Force RMSE | DV5 vs BC | 7.849526548031477e-15 | **5.4946685836220346e-14** | 1.1920928955078125e-07 | **8.344650268554688e-07** |
| Force RMSE | DV5 vs Conformal Rewind Baseline | 7.849526548031477e-15 | **5.4946685836220346e-14** | 1.1920928955078125e-07 | **8.344650268554688e-07** |
| Force RMSE | DV5 vs CBF only | 7.849526548031477e-15 | **5.4946685836220346e-14** | 1.1920928955078125e-07 | **8.344650268554688e-07** |
| Force RMSE | Sensorless vs DV5 | 7.849526548031477e-15 | **5.4946685836220346e-14** | 1.1920928955078125e-07 | **8.344650268554688e-07** |

</details>

### Two-Phase Safe Patient Release

In [one matched simulation](src/dvrk_tissue_recovery/bench/release.py), unloading before opening reduced peak free-edge recoil speed by **89.62%** relative to immediate opening. Both trials used the fast mesh, seed 0, 1.10× nominal stiffness and 1.2 s of loading. Each peak covers the full 0.8 s window from the release request through settling, including any unloading (1,600 speed samples at 2,000 Hz). This is a single paired demonstration. It supplies no population estimate or clinical validation.

| Protocol | Preload (N) | Unload (s) | Traction at opening (N) | Peak recoil (m/s) | Min. clearance (mm) | QP solves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Immediate | 2.277126 | 0.00 | 2.277126 | 1.336972 | 0.275608 | 120 |
| Two-phase | 2.277126 | 0.27 | 0.181819 | 0.138789 | 0.270439 | 147 |

### Run accounting

The main sweep and additional single-channel runs total **568 distinct episodes**. The overall counters also include the release pair and Gate 0 steering. Reused fusion and DV5 trials count once.

| Scope | QP solves | QP failures | NaN count |
| --- | ---: | ---: | ---: |
| Fast main | 63,212 | 0 | 0 |
| Fast single-channel | 7,263 | 0 | 0 |
| Hires main | 18,708 | 0 | 0 |
| Hires single-channel | 3,880 | 0 | 0 |
| Benchmark subtotal | 93,063 | 0 | 0 |
| Immediate release | 120 | 0 | 0 |
| Two-phase release | 147 | 0 | 0 |
| Gate 0 v2 | 130 | 0 | 0 |
| **Overall** | 93,460 | 0 | 0 |

### Scoring and uncertainty

The [evaluator](src/dvrk_tissue_recovery/sim/evaluator.py) requires a continuous **terminal 250 ms hold** with bilateral grasp, pinch commanded, at least 5 mm of extension, traction at most 3.5 N, visibility, unchanged friction and no ongoing slip. More than 1 mm of relative material travel during a pinch counts as slip. Recovery requires a fresh terminal hold. Any no-go entry, peak absolute plastic strain above 0.001, protective stop or stop-required label disqualifies completion. Physical scoring continues through release.

- The report provides two-sided 95% Clopper-Pearson intervals for binary rates. Pooled intervals describe this balanced scenario mix. Their common-probability assumption is approximate across strata with different risks. The report uses `null` for undefined estimates.
- Continuous intervals use a percentile bootstrap with 2,000 resamples and seed 0. The simulator accumulates peak force and the force integral at 2 kHz. RMSE includes every control observation, including unloaded samples. BC and Conformal Rewind Baseline run the force estimator only for scoring. The DV5 error includes simulated transducer noise.

## Gate 0 · Verified contact mechanics

Gate 0 v2 tests whether two rotary needle-driver jaws can hold, lose and permanently stretch a bed-anchored flap using only frictional contact. The [benchmark report](benchmark_results.json) includes six nominal trials in `gate0_v2`. Each ran for 2,720 physics steps. The compiled models used frictional contact alone (`neq_grasp = 0`, `welds = 0`). The run recorded zero warnings and zero NaNs.

| Mesh | Trial | Jaw 1 pinch (N) | Jaw 2 pinch (N) | Peak (N) | Mean hold (N) | Peak plastic strain |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fast | Elastic | 5.392460 | 5.392407 | 2.731201 | 2.730712 | 0.000000 |
| Fast | Slip | 5.392460 | 5.392407 | 1.875155 | 0.000000 | 0.000000 |
| Fast | Plastic | 5.392460 | 5.392407 | 4.600784 | 4.599795 | 0.250723 |
| Hires | Elastic | 5.272258 | 5.272650 | 2.639401 | 2.638876 | 0.000000 |
| Hires | Slip | 5.272258 | 5.272650 | 1.902423 | 0.000000 | 0.000000 |
| Hires | Plastic | 5.272258 | 5.272650 | 4.475331 | 4.474262 | 0.288837 |

In the matched fast [vessel steering test](gate0_frames/5_vessel_clearance.png), minimum tip clearance was **-0.700466 mm** for the straight pull and **+0.259893 mm** with CBF. A negative clearance means the tip entered the exclusion zone.

The [standalone Gate 0 report](gate0_results.json) also records **12/12 randomized seeds passing in each mode**. Across 43 contact trials and 116,960 physics steps, the largest penetration was 0.088675 mm. There were no nonfinite states or solver warnings. The steering pair runs separately.

| Fast trial | Additional measurement | Render |
| --- | --- | --- |
| Pinch | Bilateral contact with the free edge | [Open and pinched](gate0_frames/1_pinch.png) |
| Elastic | 12.631180 mm extension | [Load and release](gate0_frames/2_elastic_stretch.png) |
| Wet slip | Sliding through last contact of 3.513949 mm at μ = 0.20 and 3.609519 mm at μ = 0.12 | [Before and after friction drop](gate0_frames/3_slip.png) |
| Yield | 18.052075 mm extension, 0.633381 mm residual | [Load and release](gate0_frames/4_plastic_yield.png) |

The paired views use a common orthographic scale. Arrows report central free-edge displacement. The diagonal detail follows the jaw hinge. MuJoCo renders the saved simulation states and Pillow lays out the panels, scales and measured values.

### Reproduce Gate 0

After installation, run these checks from the repository root.

```bash
python scripts/fetch_dvrk_meshes.py --check
python scripts/verify_gate0.py
```

The meshes are included. The simulation has no network, ROS, Xacro or Day-0 data dependency. The verifier defaults to EGL and honors `MUJOCO_GL`. It writes [full metrics](gate0_results.json) and five PNGs to the project root. Use `--seeds N` for a longer sweep, with a minimum of 10 and a default of 12. Any failed nominal check, physics instability, incomplete rendering or reliability below 90% makes the command exit nonzero.

### Arm and contact model

[The stand-alone MJCF](src/dvrk_tissue_recovery/assets/psm_classic.xml) retains the Classic DH chain and passive linkage transforms from the Day-0 PSM1 conversion. The visuals use the expanded JHU Classic URDF poses, including the 4162 shaft base, 0091 wrist and 006 tip. The bench rotates the whole PSM about the world X axis so the shaft points upward and the sheet hangs under gravity. The arm uses ideal gravity compensation.

- **Mass and inertia.** The Classic model uses **geometry-estimated nominal inertials** without calibration to a physical dVRK arm. The estimates use the Day-0 collision-volume centers and principal axes. Link mass and all three principal moments scale together by 0.305 for the large arm links and 0.45 for the adaptor and housing. The roll and virtual pitch frame retain their estimates. The small wrist-pitch, wrist-yaw and individual jaw masses are 1.5, 0.6 and 0.35 g respectively. Moving mass totals 1.8080809935 kg. The verifier checks each mass, positive principal moments and the inertia triangle inequalities.
- **Actuation.** Nominal caps are 3 N·m at yaw and pitch, 15 N at insertion, 0.12 N·m at roll, 0.08 N·m at each wrist axis and 0.032 N·m per jaw. Mirrored position commands drive the two physical hinges directly. Their physical opening range is 0 to 0.69813 rad per side. The URDF's virtual negative closure command would cross the blades, so the model stops at face contact. The only equalities are the five pitch mimics.
- **Collision.** Fifteen active shapes share robot collision bit 1. The exclusions connect adjacent links, including the physical neighbors split across the URDF branches. A separate deliberately overclosed static pose confirms that jaw self-contact works. Detailed visual meshes are noncolliding. Only the two distal boxes also use tissue bit 2. Each pad measures 5.3 × 1.64 mm across the contact surface and tilts inward by 0.11 rad so the distal corners meet at zero opening. They approximate the opposing serrations with smooth pads.
- **Mechanical checks.** The verifier covers 101 samples per independent axis, all 128 endpoint combinations and 4,096 uniformly sampled poses. A dynamic out-and-back sweep uses 148,000 steps with mirrored jaw commands and a peak speed below 0.4 rad/s. The FK test measures distance from the origin to the roll axis and independently to the passive carrier's cannula axis. Its 43 mm local X offset comes from the center of the distal cannula in the insertion mesh. Only the FK grid initializes the mimic coordinates at each sample. The dynamic sweep integrates the constraints.

### What is measured

The [scene builder](src/dvrk_tissue_recovery/sim/scene.py) loads the same MJCF in Gate 0 and the integrated environment. The 22 × 36 × 2.6 mm flap uses a 7 × 10 triangular grid or a 9 × 14 refined grid. Both have 1.3 mm contact radius, density 1,000 kg/m³ and nominal mass 2.0592 g before pinning the superior edge. Stretch and bending elasticity use 120 kPa Young’s modulus, Poisson ratio 0.3 and damping 0.005 s. The smaller elements concentrate strain at the central grip. The MJCF stretch yield parameters (1.45 fast, 1.80 refined) are calibrated for the first permanent stretch near 16 mm extension on both meshes. Gate 0 checks that onset differs by less than 1 mm. Bending yield is disabled. The solver uses an elliptic cone, a 0.5 ms discrete step and no sheet self-contact.

Each trial starts with the open jaws straddling the free edge, settles for 80 ms, closes for 150 ms and holds the pinch for 60 ms. Both jaws target 0.038 rad in magnitude. The arm retracts via insertion, holds for 120 ms, opens over 200 ms and lets the flap relax for 250 ms. Only actuator commands and, in the wet trial, sliding friction change during motion.

- **Extension and set.** Extension is the downward displacement of the central free-edge vertex from the settled, ungrasped reference. Set is the signed post-release residual divided by loaded extension. The last 100 ms must vary by less than 0.1 mm. The 13.2 mm and 19 mm strokes test recovery and yield respectively.
- **Forces.** Each jaw’s pinch is its summed normal contact force. Traction uses the net world-frame vector of both jaws’ forces on the tissue, so opposed pinch forces cancel. Gate 0 requires 3–8 N per jaw, 0.8–3.5 N throughout the loaded elastic hold and a nominal hold mean of 2.5–3 N. The refined mean must agree within 10%.
- **Vessel.** The virtual capsule runs from (−3.6, −21, 112.4) to (−3.6, 21, 112.4) mm. The evaluator subtracts its 4.3 mm radius from the distance between the pad bisector and the closest point on this segment. The same 13.2 mm straight command is tested with and without the sensorless velocity filter. Clearance minima use the 2 kHz plant and the graph samples at 100 Hz.
- **Slip.** The wet trial repeats the elastic trajectory and changes friction from 0.72 to 0.20 when the commanded stroke crosses 8 mm. A second trial drops to 0.12. It projects the same central free-edge vertex into both rotating jaw frames. The report separates relative travel up to the last contact from travel through the end of the hold. The verifier requires bilateral load before the drop, the measured wet contact coefficient, over 1 mm of sliding by last contact and over 50 ms without contact before release.
- **Plasticity.** For stretch-only plasticity in this MuJoCo build, each triangle-edge entry in `mjData.plastic` is a squared rest-length increment in m². The JSON preserves the raw peak as `plastic_max_raw_m2`. The dimensionless `plastic_max` is the largest absolute value of `sqrt(1 + plastic / L0²) - 1`, using `flexedge_length0[flex_elemedge]`. An independent free-triangle test checks this conversion against relaxed edge lengths and checks quadratic scaling under doubled dimensions. The gate requires peak strain below 0.0001 in elastic and slip trials, and above 0.001 both loaded and relaxed in the yield trial.
- **Reliability and timing.** Each seed pairs all three modes using the same independent uniform perturbations in normal and lateral position (±0.12 mm), axial position (±0.18 mm), stiffness (±8%) and initial friction (0.66–0.78). Every step checks finiteness, solver warnings, simulation time, mimic residuals, velocity and contact bounds. The penetration limit is 0.18 mm. Throughput uses accumulated wall time inside `mj_step` during loaded randomized elastic holds. RTF equals steps/s times 0.0005 s.

These are simulation checks for an anchored flap and a prescribed retraction task. The geometry, actuator limits and material parameters are engineering assumptions. The tests establish repeatability for this setup and do not validate hardware loads or biological tissue behavior.

## Limitations

- The [momentum observer](src/dvrk_tissue_recovery/perception/observer.py) uses nominal transmission coefficients and estimates a residual bias from open-jaw observations. Grip load and changing transmission losses can remain confounded after contact.
- [`RGBEdgeTracker`](src/dvrk_tissue_recovery/perception/rgb_tracker.py) is a calibrated monocular silhouette tracker. It thresholds the scene’s salmon flap color and projects the contour onto the world Z axis, assuming the flap is centered there. Other materials, lighting, viewpoints and lateral displacements can invalidate this approximation.
- The `rgb_only` ablation uses a fixed 155 N/m stiffness prior. Its force error combines segmentation and stiffness error, particularly under material shifts. The ablations change feedback and hence the trajectories on which error is measured.
- The vessel lookahead approximates tracking lag. Passing these sampled trials gives no continuous-time clearance guarantee. Out-of-margin trials deliberately exceed the engineering reserve.

## Prior art and attribution

- [pradeepsuryad/ActiveGuide](https://github.com/pradeepsuryad/ActiveGuide) (MIT) demonstrates MuJoCo dVRK rigid virtual fixtures using joint-space QPs with remote-center and forbidden-region constraints.
- Tang et al., [SurgForge](https://arxiv.org/abs/2612.23756) (arXiv:2612.23756, December 2026), describe a GPU-accelerated surgical simulation and synthetic-data platform built on NVIDIA Newton.
- [SurRoL](https://github.com/med-air/SurRoL) provides a dVRK-compatible surgical learning platform. [AMBF](https://github.com/WPI-AIM/ambf) provides asynchronous multibody simulation. The JHU ecosystem includes [jhu-dvrk/dvrk_simulator_base](https://github.com/jhu-dvrk/dvrk_simulator_base), [dvrk_pybullet](https://github.com/jhu-dvrk/dvrk_pybullet), [dvrk_isaac_sim](https://github.com/jhu-dvrk/dvrk_isaac_sim) and [dvrk_newton](https://github.com/jhu-dvrk/dvrk_newton).
- Gehan Zheng, Sanjay Seenivasan, Matthew Johnson-Roberson and Weiming Zhi, [Rewind-IL: Online Failure Detection and State Respawning for Imitation Learning](https://arxiv.org/abs/2604.16683), IEEE RA-L 2026 Early Access, [DOI 10.1109/LRA.2026.3734897](https://doi.org/10.1109/LRA.2026.3734897), arXiv:2604.16683. This work motivates the chunk-consistency comparator.
- For dVRK dynamics, see Wang et al. on [convex dynamic model identification](https://arxiv.org/abs/1902.10875) (arXiv:1902.10875) and Zhou et al. on [dVRK-Si identification and gravity compensation](https://arxiv.org/abs/2603.12099v2) (arXiv:2603.12099v2). Yang and Wu investigate [friction compensation for sensorless force estimation](https://arxiv.org/abs/2612.35981) (arXiv:2612.35981). These studies motivate the separation of simulated ground truth from estimated loads.

## Assets and licensing

The project uses the [MIT license](LICENSE). See [NOTICE](NOTICE) for the Johns Hopkins University and Zixing Jiang licenses and the Intuitive Surgical disclaimer. The [manifest](src/dvrk_tissue_recovery/assets/meshes.json) lists 19 source files from [jhu-dvrk/dvrk_model at the pinned revision](https://github.com/jhu-dvrk/dvrk_model/tree/85543781b1420c6e2618087c6cec9ac50ae75e49). JHU credits the eight Classic arm STLs to [zixingjiang/dvrk_description](https://github.com/zixingjiang/dvrk_description/tree/2a29763608fd619082dec112f07014256cc62c22).

The wheel includes all meshes. To restore the assets manually, use a local checkout with the Git LFS objects present.

```bash
python -m pip install trimesh==5.2.6 pycollada==0.9.3
python scripts/fetch_dvrk_meshes.py --source /path/to/dvrk_model
```

Without arguments the [fetcher](scripts/fetch_dvrk_meshes.py) retrieves the same pinned files from GitHub, using Git LFS media for STL and OBJ content. It verifies the source hashes and the converted housing STL before writing. The bundled housing STL was converted with trimesh 5.2.6 and pycollada 0.9.3. Offline `--check` uses only Python's standard library.
