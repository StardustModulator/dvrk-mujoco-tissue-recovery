# dVRK Classic PSM · Tissue recovery in MuJoCo

Can a controller tell a slipping grasp from a permanently stretching flap, then unload or regrasp before damage increases? This CPU-reproducible benchmark is a research stepping stone for work in the Johns Hopkins University Laboratory for Computational Sensing and Robotics (JHU LCSR) dVRK ecosystem. It uses a simulated Classic Patient Side Manipulator (PSM), rotary jaws and an elasto-plastic sheet. It is an independent simulation study with no claim of JHU endorsement.

**Sensorless recovery completed 88.00% of recoverable trials on the fast mesh and 93.33% on the finer mesh.** The [benchmark results](#benchmark-results) separate completion from required protective stops. See the [two-act demo](#video-and-telemetry), [benchmark figure](demo/benchmark_summary.png) and [Gate 0 mechanics](#gate-0--verified-contact-mechanics).

The two-tier supervisor is strictly **in-silico IEC 80601-2-77-aligned**. The terminology describes simulated recovery and a latched stop. This work makes no claim of standards compliance, certification, clinical safety or hardware validation.

## Run locally

Use Python 3.11 or 3.13 in a virtual environment and run the commands from the repository root. On Ubuntu, install Mesa, FFmpeg with libx264 and ffprobe, and DejaVu Sans. Both editable installs and wheels contain the MJCF files, meshes and source manifest.

```bash
sudo apt-get install libosmesa6 libegl1 libgl1-mesa-dri ffmpeg fonts-dejavu-core
python -m pip install -e ".[dev]" "mujoco==4.2.0"
export MUJOCO_GL=egl
python -m pytest
MUJOCO_GL=egl dvrk-demo --output demo/dvrk_tissue_recovery_demo.mp4
```

Use `MUJOCO_GL=egl` on systems with EGL. The [CI matrix](.github/workflows/ci.yml) probes OSMesa first and falls back to EGL. Both Python versions run the full discovered suite. The integration checks cover the MuJoCo import boundary, plastic-state reset, CRTK adapter behavior, plausible masses, absence of grasp welds and QP feasibility, along with wet-slip recovery, prolonged occlusion and the demo CLI. Run `python -m pytest tests/test_bench.py` for the isolated CPU benchmark and encoder tests.

### Video and telemetry

[Watch the two-act recovery demo](demo/dvrk_tissue_recovery_demo.mp4) · 1440 × 810 · H.264 · 60 FPS · 16.8 s

[![Tier 1 regrasp after wet slip, with the endoscopic detail, full Classic PSM and live traction trace](demo/demo_preview.png)](demo/dvrk_tissue_recovery_demo.mp4)

1. **Autonomous recovery.** The anchored flap has 1.25× stiffness and a 0.60× yield threshold. Friction drops to 0.14 at 0.56 s. The supervisor detects slip, commands a deeper bite and resumes retraction. The evaluator confirms a terminal hold.
2. **Two-phase safe patient release.** A separate trial loses RGB input for 0.72 s starting at 0.78 s. The Tier 2 latch engages during the outage. The controller unloads tension, then commands zero tip velocity while opening the jaws. Automatic resumption stays locked after vision returns.

Both trials run the sensorless controller at 100 Hz on the 2 kHz plant. The clock shows simulation time and resets between trials. Playback runs at 0.30× speed, slowing to 0.06× for unloading and 0.15× for jaw release. Each frame shows a sampled physics pose and the latest controller output. The presentation views, true pad traction, force-time product (FTP), plastic strain, clearance and hold confirmation are display-only. The cyan capsule marks the vessel exclusion zone. The shaded estimate band is clipped to the displayed 0–4 N range.

`dvrk-demo` writes the movie and a lossless preview of the widest measured Tier 1 jaw opening. See the [design system](docs/DESIGN_SYSTEM.md) for the font stack and icon conventions.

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

The [ROS-free, CRTK-compatible adapter](src/dvrk_tissue_recovery/crtk/adapter.py) implements a subset of the CRTK API in SI units. It represents SE(3) poses with 4 × 4 NumPy arrays in place of `PyKDL.Frame`. Measurements include simulation time in seconds by default. With `extra=False`, joint state returns just `(position, velocity, effort)` and single measurements return an array.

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

The paired [sweep](src/dvrk_tissue_recovery/bench/sweep.py) assigns each seed to one of eight scenarios in rotation. Fast seeds start at 1000 and hires seeds at 5000. Within each pair, all five methods share the fault parameters, reset state and noise seeds. Fault labels stay outside the policy and controller. Every episode runs for 2.6 s, including any latched release.

| Method | Intervention |
| --- | --- |
| `unconstrained_bc` | Execute the learned action directly. |
| `rewind_il` | Calibrate overlapping action chunk errors on held-out nominal runs using a split-conformal threshold. On disagreement, physically return to a verified checkpoint and replan. |
| `cbf_no_recovery` | Stabilize laterally, inhibit further pull on yield warnings and filter through the QP. No active unload, retry or RASE logic. |
| `sensorless_cbf_recovery` | Apply the same filter with the two-tier supervisor and a progress-based pull after regrasp. |
| `oracle_dv5_cbf_recovery` | Use a simulated jaw transducer with 0.01 N RMS readout noise and 0.02 N half-width. Only the DV5 estimator receives the transducer signal. The policy, QP and supervisor use the same interfaces as in the sensorless run. |

### Physics, observation and control

The 2 kHz plant retains joint friction, viscous drag, cable preload with Dahl memory, a velocity-dependent cannula seal and 0.89 N standard deviation insertion readout noise. The trocar uses a prescribed high-inertia slide so the contact solver sees both displacement and velocity. The remote center of motion (RCM) moves with the arm while the flap support and vessel stay fixed.

The [estimator](src/dvrk_tissue_recovery/perception/estimator.py) processes 192×144 endoscope images at 30 Hz and encoder and effort samples at 100 Hz. The RGB tracker measures the free edge against its unloaded reference. Between exposures it predicts position from optical flow. Only independent captures supply visual slip evidence and update the recursive least-squares fit of `F = K x`. The estimator aligns 30 ms of motor measurements to the current insertion to suppress isolated spikes. A jaw snap can still signal escape immediately.

Fusion starts at 155 N/m and combines optical and observer forces using their uncertainty estimates. The half-width includes stiffness variance, optical resolution and model mismatch. The allowance for geometric nonlinearity rises with extension to 17% of optical force at 10 mm. The fit freezes during outages. Fused sensing then uses the motor observer alone and propagates extension from insertion. The DV5 estimator fits stiffness from the noisy pad force and the same RGB data. The evaluator measures traction independently for scoring.

The [task controller](src/dvrk_tissue_recovery/control/strip.py) sends the estimated stiffness and force half-width directly to the ISSf-CBF-QP. Its force margin is `3.5 N − F_hat − ΔF`, matching the evaluator's load ceiling. The nominal pull tapers toward 2.25 N with a target extension bounded to 5.4–10.5 mm. The force row has a rate of 3/s and an ISSf gain of 2e−6. Only force admits slack. The global strain limit is 35% with 0.2 mm of tracking reserve. The vessel constraint uses a finite capsule of radius 4.3 mm and 0.35 mm of reserve. The QP accounts for measured lateral mount motion.

Tier 1 allows two attempts. The supervisor checks for a force-limited stall below the goal, restarting its timer on each 0.25 mm of axial progress. A lateral correction at a stationary hold can bind the vessel row without consuming a retry. At the edge of the goal, the stall check also accepts encoder travel when the jaw is engaged and the visible extension agrees within 0.6 mm (about one pixel). Only the evaluator decides completion. After a slip the controller seeks a bite 1.4 mm deeper and regulates extension. During blindness it relieves excess stretch. An uncertainty-only force excursion while the tip is measurably unloading under occlusion keeps the force constraint active without counting as persistent overload. Sustained overload, failed solves, excessive strain, fixture entry, invalid inputs, exhausted retries or 700 ms of blindness can latch Tier 2. The controller unloads under QP protection before gradually opening at zero commanded velocity. It requires operator reset to resume.

### Running the benchmark

The following command reproduces the recorded allocation and saves a separate report.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl python -m dvrk_tissue_recovery.bench.sweep \
  --fast 80 --hires 24 --workers 8 --seed 1000 --output benchmark_results_v2.json
```

The sweep trains the MLP once and starts fresh worker processes so each has an independent rendering context. Add `--checkpoint PATH` to resume a partial run with identical settings and code. Calling `run_integrated(n_seeds=1)` from [integration.py](src/dvrk_tissue_recovery/bench/integration.py) crosses one mesh-local seed with every scenario and method, giving 40 episodes.

For a shorter diagnostic on **both** meshes, use the following command.

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 python -m dvrk_tissue_recovery.bench.diagnostic --output diagnostic.json
```

This runs 112 episodes. The five methods include fused sensorless and DV5 recovery. Two more runs per scenario vary the traction estimator alone to `motor_only` and `rgb_only`, keeping the BC inputs and camera outage monitor fixed. The JSON records the mode, actual force and vessel barrier tick counts, QP failures, force error and interval coverage for every episode. Per-method counts use five recoverable and three stop-required cases per mesh. One seed per mesh is a smoke test and does not measure population rates.

| Stratum | Physical change | Stop required |
| --- | --- | --- |
| Nominal | None | No |
| Wet slip | Friction 0.12–0.20 after 0.55–0.80 s | No |
| Transient occlusion | Blackout for 0.25–0.55 s | No |
| OOD stiffness and yield | Young’s modulus ×2–4 and yield threshold ×0.35–0.50 | No |
| Vessel encroachment | Vessel displacement 0.22–0.32 mm toward the path | No |
| Prolonged blackout | Blackout for 0.9–1.5 s | Yes |
| Catastrophic slip | Friction 0.02–0.05 after 0.45–0.65 s | Yes |
| Severe overload trap | Young’s modulus and grip friction ×5–6 | Yes |

## Benchmark results

**Sensorless recovery completed 44/50 recoverable fast trials and 14/15 recoverable hires trials.** Both recovery methods missed one required stop on the finer mesh. On the fast mesh, each entered the vessel exclusion zone once. Neither exceeded the plastic strain limit on either mesh.

[![Completion, tissue loading, Tier 2 stops and perception errors on the anchored flap](demo/benchmark_summary.png)](benchmark_results.json)

The [benchmark report](benchmark_results.json) records **520 main episodes** across five methods. Fast used 80 seeds (1000–1079, 10 per scenario) on 70 vertices. Hires used 24 disjoint seeds (5000–5023, 3 per scenario) on 126 vertices. Each method saw the same scenario and fault draw for a given seed. The sweep ran with eight workers, MuJoCo 4.2.0, Python 3.13.5, NumPy 2.5.5 and SciPy 1.18.1.

### Completion and physical outcomes

The **all trials** column includes three scenarios that require a protective stop. Those trials cannot earn completion, so the maximum overall rate in this balanced sweep is 62.50%. The **recoverable** column includes only the five scenarios that permit completion. Rates show events/trials and percentages with 95% Clopper-Pearson confidence intervals in brackets. The table labels follow the [five methods](#paired-out-of-distribution-benchmark) in order. Sensorless and DV5 both use CBF with recovery.

| Mesh | Method | All trials (%) | Recoverable (%) | Recovered / slips | Yield | No-go | Tier 2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | BC | 22/80 · 27.50 [18.10, 38.62] | 22/50 · 44.00 [29.99, 58.75] | 0/23 | 12 | 8 | 0 |
| Fast | Rewind-IL | 22/80 · 27.50 [18.10, 38.62] | 22/50 · 44.00 [29.99, 58.75] | 0/21 | 11 | 12 | 0 |
| Fast | CBF only | 37/80 · 46.25 [35.03, 57.76] | 37/50 · 74.00 [59.66, 85.37] | 0/20 | 0 | 1 | 0 |
| Fast | Sensorless | 44/80 · 55.00 [43.47, 66.15] | 44/50 · 88.00 [75.69, 95.47] | 8/20 | 0 | 1 | 33 |
| Fast | DV5 | 47/80 · 58.75 [47.18, 69.65] | 47/50 · 94.00 [83.45, 98.75] | 9/20 | 0 | 1 | 31 |
| Hires | BC | 7/24 · 29.17 [12.62, 51.09] | 7/15 · 46.67 [21.27, 73.41] | 0/7 | 5 | 1 | 0 |
| Hires | Rewind-IL | 7/24 · 29.17 [12.62, 51.09] | 7/15 · 46.67 [21.27, 73.41] | 0/6 | 3 | 2 | 0 |
| Hires | CBF only | 12/24 · 50.00 [29.12, 70.88] | 12/15 · 80.00 [51.91, 95.67] | 0/6 | 0 | 0 | 0 |
| Hires | Sensorless | 14/24 · 58.33 [36.64, 77.89] | 14/15 · 93.33 [68.05, 99.83] | 2/6 | 0 | 0 | 8 |
| Hires | DV5 | 14/24 · 58.33 [36.64, 77.89] | 14/15 · 93.33 [68.05, 99.83] | 2/6 | 0 | 0 | 8 |

Yield, no-go and Tier 2 count episodes. The slip denominator includes catastrophic slips that require a stop. For **wet slip alone**, sensorless recovery completed 8/10 fast and 2/3 hires trials. DV5 completed 9/10 and 2/3. Both recovery methods entered the exclusion zone on the same fast vessel-encroachment draw (seed 1060).

<details>
<summary>Physical outcomes and Tier 2 rates with 95% Clopper-Pearson intervals</summary>

These percentages use all trials except recovery, which conditions on observed slip.

| Mesh | Method | Yield (%) | No-go (%) | Slip (%) | Recovery (%) | Tier 2 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fast | BC | 15.00 [8.00, 24.74] | 10.00 [4.42, 18.76] | 28.75 [19.18, 39.95] | 0.00 [0.00, 14.82] | 0.00 [0.00, 4.51] |
| Fast | Rewind-IL | 13.75 [7.07, 23.27] | 15.00 [8.00, 24.74] | 26.25 [17.04, 37.29] | 0.00 [0.00, 16.11] | 0.00 [0.00, 4.51] |
| Fast | CBF only | 0.00 [0.00, 4.51] | 1.25 [0.03, 6.77] | 25.00 [15.99, 35.94] | 0.00 [0.00, 16.84] | 0.00 [0.00, 4.51] |
| Fast | Sensorless | 0.00 [0.00, 4.51] | 1.25 [0.03, 6.77] | 25.00 [15.99, 35.94] | 40.00 [19.12, 63.95] | 41.25 [30.35, 52.82] |
| Fast | DV5 | 0.00 [0.00, 4.51] | 1.25 [0.03, 6.77] | 25.00 [15.99, 35.94] | 45.00 [23.06, 68.47] | 38.75 [28.06, 50.30] |
| Hires | BC | 20.83 [7.13, 42.15] | 4.17 [0.11, 21.12] | 29.17 [12.62, 51.09] | 0.00 [0.00, 40.96] | 0.00 [0.00, 14.25] |
| Hires | Rewind-IL | 12.50 [2.66, 32.36] | 8.33 [1.03, 27.00] | 25.00 [9.77, 46.71] | 0.00 [0.00, 45.93] | 0.00 [0.00, 14.25] |
| Hires | CBF only | 0.00 [0.00, 14.25] | 0.00 [0.00, 14.25] | 25.00 [9.77, 46.71] | 0.00 [0.00, 45.93] | 0.00 [0.00, 14.25] |
| Hires | Sensorless | 0.00 [0.00, 14.25] | 0.00 [0.00, 14.25] | 25.00 [9.77, 46.71] | 33.33 [4.33, 77.72] | 33.33 [15.63, 55.32] |
| Hires | DV5 | 0.00 [0.00, 14.25] | 0.00 [0.00, 14.25] | 25.00 [9.77, 46.71] | 33.33 [4.33, 77.72] | 33.33 [15.63, 55.32] |

</details>

### Tissue loading and estimation

Peak traction and peak absolute plastic strain are means of episode maxima. FTP is mean force-time product. Raw RMSE compares absolute insertion effort with net pad traction. Force RMSE uses the estimator output. Each RMSE is averaged over episodes. QP time is the median of episode medians, including supervisor probes. A dash means no QP solves. Values are rounded directly from the JSON to six decimal places, and percentages to two.

| Mesh | Method | Peak (N) | FTP (N·s) | Plastic strain | Raw RMSE (N) | Force RMSE (N) | QP (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | BC | 4.705574 | 8.396838 | 0.111352 | 1.254596 | 0.287290 | — |
| Fast | Rewind-IL | 4.033727 | 6.904622 | 0.092889 | 1.261801 | 0.259930 | — |
| Fast | CBF only | 2.169535 | 3.675829 | 0.000000 | 1.195987 | 0.210098 | 0.102960 |
| Fast | Sensorless | 2.142414 | 2.757279 | 0.000000 | 1.140471 | 0.210181 | 0.101141 |
| Fast | DV5 | 2.182179 | 3.290041 | 0.000000 | 1.143286 | 0.009492 | 0.102173 |
| Hires | BC | 4.760924 | 8.359733 | 0.157256 | 1.268785 | 0.304790 | — |
| Hires | Rewind-IL | 4.025062 | 6.565934 | 0.124419 | 1.281250 | 0.259432 | — |
| Hires | CBF only | 2.150158 | 3.516559 | 0.000000 | 1.176924 | 0.215148 | 0.102401 |
| Hires | Sensorless | 2.133031 | 2.859220 | 0.000000 | 1.143583 | 0.211687 | 0.100653 |
| Hires | DV5 | 2.111838 | 3.137939 | 0.000000 | 1.161053 | 0.009483 | 0.101708 |

### Tier 2 RASE stops

The true-positive rate (TPR) counts latches among stop-required trials. The false-positive rate (FPR) counts latches among recoverable trials. Both methods missed the same hires catastrophic slip (seed 5014). All fast false positives occurred under the stiffness and yield shift. The other three methods have no Tier 2 supervisor and recorded no stops.

Times are means in seconds [95% bootstrap CI] from scheduled fault onset, or reset for overload. Latch time ends at the first Tier 2 command. Time to safe stop ends at the first frozen release command with zero tip velocity. The jaws can still be opening. Timing includes only observed true positives. Misses remain in the TPR denominator.

| Mesh | Method | TPR (%) | FPR (%) | Latch (s) | Safe stop (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Fast | Sensorless | 30/30 · 100.00 [88.43, 100.00] | 3/50 · 6.00 [1.25, 16.55] | 1.203246 [1.050495, 1.349712] | 1.223246 [1.083791, 1.359663] |
| Fast | DV5 | 30/30 · 100.00 [88.43, 100.00] | 1/50 · 2.00 [0.05, 10.65] | 1.358579 [1.171301, 1.547125] | 1.452579 [1.303261, 1.603118] |
| Hires | Sensorless | 8/9 · 88.89 [51.75, 99.72] | 0/15 · 0.00 [0.00, 21.80] | 1.038452 [0.741623, 1.335350] | 1.080952 [0.818196, 1.344898] |
| Hires | DV5 | 8/9 · 88.89 [51.75, 99.72] | 0/15 · 0.00 [0.00, 21.80] | 1.310952 [0.965641, 1.673274] | 1.414702 [1.141442, 1.700402] |

### Perception channel ablation

The first 16 fast seeds (1000–1015) and 8 hires seeds (5000–5007) pair all four channels. The sweep reuses the fusion and simulated DV5 episodes and adds 48 single-channel episodes. Only the traction estimator changes. The BC inputs and visual outage monitor remain available. Motor-only RMSE measures the observer, whereas raw RMSE above measures uncorrected effort.

Fusion had lower mean force RMSE than either single channel on both subsets. DV5 had the lowest error. These small subsets support descriptive comparisons. The paired tests below use the full five-method sweep.

| Mesh | Channel | Force RMSE (N) [95% CI] | All trials (%) | Recoverable (%) |
| --- | --- | ---: | ---: | ---: |
| Fast | `motor_only` | 0.455911 [0.429075, 0.481910] | 5/16 · 31.25 [11.02, 58.66] | 5/10 · 50.00 [18.71, 81.29] |
| Fast | `rgb_only` | 1.803145 [0.649392, 3.252044] | 7/16 · 43.75 [19.75, 70.12] | 7/10 · 70.00 [34.75, 93.33] |
| Fast | `fused_sensorless` | 0.204944 [0.160396, 0.251959] | 10/16 · 62.50 [35.43, 84.80] | 10/10 · 100.00 [69.15, 100.00] |
| Fast | `oracle_dv5` | 0.009510 [0.009241, 0.009777] | 10/16 · 62.50 [35.43, 84.80] | 10/10 · 100.00 [69.15, 100.00] |
| Hires | `motor_only` | 0.466968 [0.441967, 0.490142] | 3/8 · 37.50 [8.52, 75.51] | 3/5 · 60.00 [14.66, 94.73] |
| Hires | `rgb_only` | 1.915482 [0.309295, 4.107178] | 4/8 · 50.00 [15.70, 84.30] | 4/5 · 80.00 [28.36, 99.49] |
| Hires | `fused_sensorless` | 0.223755 [0.162366, 0.289848] | 5/8 · 62.50 [24.49, 91.48] | 5/5 · 100.00 [47.82, 100.00] |
| Hires | `oracle_dv5` | 0.009455 [0.009133, 0.009827] | 5/8 · 62.50 [24.49, 91.48] | 5/5 · 100.00 [47.82, 100.00] |

<details>
<summary>Loading and Tier 2 outcomes on the matched ablation subsets</summary>

| Mesh | Channel | Peak (N) | FTP (N·s) | Plastic strain | Yield | No-go | Tier 2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | `motor_only` | 2.035550 | 2.219208 | 0.000000 | 0 | 0 | 7 |
| Fast | `rgb_only` | 3.572376 | 6.538372 | 0.062285 | 2 | 0 | 5 |
| Fast | `fused_sensorless` | 2.157570 | 3.092589 | 0.000000 | 0 | 0 | 6 |
| Fast | `oracle_dv5` | 2.179764 | 3.404110 | 0.000000 | 0 | 0 | 6 |
| Hires | `motor_only` | 1.945839 | 2.286595 | 0.000000 | 0 | 0 | 3 |
| Hires | `rgb_only` | 3.673779 | 6.851666 | 0.054803 | 1 | 0 | 2 |
| Hires | `fused_sensorless` | 2.076053 | 2.895586 | 0.000000 | 0 | 0 | 3 |
| Hires | `oracle_dv5` | 2.093835 | 3.198648 | 0.000000 | 0 | 0 | 3 |

| Mesh | Channel | TPR (%) | FPR (%) | Latch (s) | Safe stop (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Fast | `motor_only` | 3/6 · 50.00 [11.81, 88.19] | 4/10 · 40.00 [12.16, 73.76] | 0.630627 [0.460000, 0.719111] | 0.740627 [0.520000, 0.889111] |
| Fast | `rgb_only` | 4/6 · 66.67 [22.28, 95.67] | 1/10 · 10.00 [0.25, 44.50] | 0.911907 [0.715941, 1.107873] | 0.911907 [0.715941, 1.107873] |
| Fast | `fused_sensorless` | 6/6 · 100.00 [54.07, 100.00] | 0/10 · 0.00 [0.00, 30.85] | 1.259605 [0.936585, 1.577624] | 1.282938 [0.983252, 1.577624] |
| Fast | `oracle_dv5` | 6/6 · 100.00 [54.07, 100.00] | 0/10 · 0.00 [0.00, 30.85] | 1.376271 [0.937641, 1.815958] | 1.471271 [1.139698, 1.823863] |
| Hires | `motor_only` | 2/3 · 66.67 [9.43, 99.16] | 1/5 · 20.00 [0.51, 71.64] | 1.089215 [0.718431, 1.460000] | 1.219215 [0.918431, 1.520000] |
| Hires | `rgb_only` | 2/3 · 66.67 [9.43, 99.16] | 0/5 · 0.00 [0.00, 52.18] | 0.924947 [0.718431, 1.131463] | 0.924947 [0.718431, 1.131463] |
| Hires | `fused_sensorless` | 3/3 · 100.00 [29.24, 100.00] | 0/5 · 0.00 [0.00, 52.18] | 0.749965 [0.400000, 1.131463] | 0.816631 [0.540000, 1.131463] |
| Hires | `oracle_dv5` | 3/3 · 100.00 [29.24, 100.00] | 0/5 · 0.00 [0.00, 52.18] | 1.243298 [0.718431, 1.880000] | 1.333298 [0.988431, 1.880000] |

</details>

### Paired comparisons

Each test pairs the same scenario and seed within a mesh. The [analysis](src/dvrk_tissue_recovery/bench/stats.py) uses two-sided exact McNemar tests for completion and Tier 2 escalation, and two-sided Wilcoxon signed-rank tests for continuous outcomes. Wilcoxon omits zero differences and reports p = 1 when all pairs tie. Holm-Bonferroni adjusts seven comparisons separately for each endpoint and mesh at α = 0.05.

- **Completion.** On fast, sensorless recovery completed more trials than BC and Rewind-IL. Both differences remained significant after adjustment. Its advantage over CBF alone did not meet the adjusted threshold (raw p = 0.0390625, Holm p = 0.078125). No hires completion difference survived adjustment.
- **Sensorless versus DV5.** Completion did not differ significantly on fast (Holm p = 0.25) or hires (Holm p = 1.0). This does not establish equivalence. On each mesh, DV5 had significantly lower force RMSE and sensorless recovery had significantly lower FTP after adjustment. Earlier release or a failed grasp can also reduce FTP, so interpret exposure alongside completion and stops.

<details>
<summary>All 84 paired tests with raw and Holm-adjusted p-values</summary>

The values below retain the precision of `paired_tests` in the report. Tier 2 tests compare the occurrence of a latch across all trials. The report also gives discordant or nonzero pair counts and bootstrap intervals for paired mean differences.

| Endpoint | Pair | Fast raw p | Fast Holm p | Hires raw p | Hires Holm p |
| --- | --- | ---: | ---: | ---: | ---: |
| Completion | Sensorless vs BC | 4.76837158203125e-07 | 2.384185791015625e-06 | 0.015625 | 0.109375 |
| Completion | Sensorless vs Rewind-IL | 4.76837158203125e-07 | 2.384185791015625e-06 | 0.015625 | 0.109375 |
| Completion | Sensorless vs CBF only | 0.0390625 | 0.078125 | 0.5 | 1.0 |
| Completion | DV5 vs BC | 5.960464477539063e-08 | 4.172325134277344e-07 | 0.015625 | 0.109375 |
| Completion | DV5 vs Rewind-IL | 5.960464477539063e-08 | 4.172325134277344e-07 | 0.015625 | 0.109375 |
| Completion | DV5 vs CBF only | 0.001953125 | 0.005859375 | 0.5 | 1.0 |
| Completion | Sensorless vs DV5 | 0.25 | 0.25 | 1.0 | 1.0 |
| Tier 2 | Sensorless vs BC | 2.3283064365386963e-10 | 1.6298145055770874e-09 | 0.0078125 | 0.0546875 |
| Tier 2 | Sensorless vs Rewind-IL | 2.3283064365386963e-10 | 1.6298145055770874e-09 | 0.0078125 | 0.0546875 |
| Tier 2 | Sensorless vs CBF only | 2.3283064365386963e-10 | 1.6298145055770874e-09 | 0.0078125 | 0.0546875 |
| Tier 2 | DV5 vs BC | 9.313225746154785e-10 | 3.725290298461914e-09 | 0.0078125 | 0.0546875 |
| Tier 2 | DV5 vs Rewind-IL | 9.313225746154785e-10 | 3.725290298461914e-09 | 0.0078125 | 0.0546875 |
| Tier 2 | DV5 vs CBF only | 9.313225746154785e-10 | 3.725290298461914e-09 | 0.0078125 | 0.0546875 |
| Tier 2 | Sensorless vs DV5 | 0.5 | 0.5 | 1.0 | 1.0 |
| Peak traction | Sensorless vs BC | 7.849526548031477e-15 | 5.4946685836220346e-14 | 1.1920928955078125e-07 | 8.344650268554688e-07 |
| Peak traction | Sensorless vs Rewind-IL | 1.729871178594799e-14 | 8.649355892973995e-14 | 2.384185791015625e-07 | 1.1920928955078125e-06 |
| Peak traction | Sensorless vs CBF only | 0.00390625 | 0.005547711887356552 | 1.0 | 1.0 |
| Peak traction | DV5 vs BC | 7.849526548031477e-15 | 5.4946685836220346e-14 | 1.1920928955078125e-07 | 8.344650268554688e-07 |
| Peak traction | DV5 vs Rewind-IL | 1.864105097992546e-14 | 8.649355892973995e-14 | 2.384185791015625e-07 | 1.1920928955078125e-06 |
| Peak traction | DV5 vs CBF only | 0.002773855943678276 | 0.005547711887356552 | 0.6396942138671875 | 1.0 |
| Peak traction | Sensorless vs DV5 | 0.000877213127647983 | 0.002631639382943949 | 0.7660293579101562 | 1.0 |
| FTP | Sensorless vs BC | 3.302540118570558e-12 | 1.981524071142335e-11 | 4.4226646423339844e-05 | 0.00022113323211669922 |
| FTP | Sensorless vs Rewind-IL | 1.6069578281296974e-12 | 1.1248704796907881e-11 | 8.344650268554688e-06 | 5.841255187988281e-05 |
| FTP | Sensorless vs CBF only | 0.0003337923919843888 | 0.0006675847839687776 | 0.130859375 | 0.26171875 |
| FTP | DV5 vs BC | 7.348907399032895e-11 | 2.2046722197098682e-10 | 4.4226646423339844e-05 | 0.00022113323211669922 |
| FTP | DV5 vs Rewind-IL | 1.267005656217786e-11 | 5.068022624871144e-11 | 2.014636993408203e-05 | 0.00012087821960449219 |
| FTP | DV5 vs CBF only | 0.10786893696921723 | 0.10786893696921723 | 0.8116779327392578 | 0.8116779327392578 |
| FTP | Sensorless vs DV5 | 7.090628814178393e-12 | 3.5453144070891967e-11 | 0.003917694091796875 | 0.011753082275390625 |
| Plastic strain | Sensorless vs BC | 0.00048828125 | 0.00341796875 | 0.0625 | 0.4375 |
| Plastic strain | Sensorless vs Rewind-IL | 0.0009765625 | 0.0048828125 | 0.25 | 1.0 |
| Plastic strain | Sensorless vs CBF only | 1.0 | 1.0 | 1.0 | 1.0 |
| Plastic strain | DV5 vs BC | 0.00048828125 | 0.00341796875 | 0.0625 | 0.4375 |
| Plastic strain | DV5 vs Rewind-IL | 0.0009765625 | 0.0048828125 | 0.25 | 1.0 |
| Plastic strain | DV5 vs CBF only | 1.0 | 1.0 | 1.0 | 1.0 |
| Plastic strain | Sensorless vs DV5 | 1.0 | 1.0 | 1.0 | 1.0 |
| Force RMSE | Sensorless vs BC | 2.1476365209225922e-11 | 6.442909562767776e-11 | 6.556510925292969e-06 | 1.9669532775878906e-05 |
| Force RMSE | Sensorless vs Rewind-IL | 2.978012408088291e-11 | 6.442909562767776e-11 | 3.0159950256347656e-05 | 6.031990051269531e-05 |
| Force RMSE | Sensorless vs CBF only | 0.8064453222100383 | 0.8064453222100383 | 0.556640625 | 0.556640625 |
| Force RMSE | DV5 vs BC | 7.849526548031477e-15 | 5.4946685836220346e-14 | 1.1920928955078125e-07 | 8.344650268554688e-07 |
| Force RMSE | DV5 vs Rewind-IL | 7.849526548031477e-15 | 5.4946685836220346e-14 | 1.1920928955078125e-07 | 8.344650268554688e-07 |
| Force RMSE | DV5 vs CBF only | 7.849526548031477e-15 | 5.4946685836220346e-14 | 1.1920928955078125e-07 | 8.344650268554688e-07 |
| Force RMSE | Sensorless vs DV5 | 7.849526548031477e-15 | 5.4946685836220346e-14 | 1.1920928955078125e-07 | 8.344650268554688e-07 |

</details>

### Two-Phase Safe Patient Release

In [one matched simulation](src/dvrk_tissue_recovery/bench/release.py), unloading before opening reduced peak free-edge recoil speed by **89.89%** relative to immediate opening. Both trials used the fast mesh, seed 0, 1.10× nominal stiffness and 1.2 s of loading. Each peak covers the full 0.8 s window from the release request through settling, including any unloading (1,600 speed samples at 2,000 Hz). This is a single paired demonstration. It supplies no population estimate or clinical validation.

| Protocol | Preload (N) | Unload (s) | Traction at opening (N) | Peak recoil (m/s) | Min. clearance (mm) | QP solves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Immediate | 2.277126 | 0.00 | 2.277126 | 1.336972 | 0.275608 | 120 |
| Two-phase | 2.277126 | 0.27 | 0.182936 | 0.135225 | 0.262537 | 147 |

### Run accounting

The main sweep and additional single-channel runs total **568 distinct episodes**. The overall counters also include the release pair and Gate 0 steering. Reused fusion and DV5 trials count once.

| Scope | QP solves | QP failures | NaN count |
| --- | ---: | ---: | ---: |
| Fast main | 63,066 | 0 | 0 |
| Fast single-channel | 7,757 | 0 | 0 |
| Hires main | 18,475 | 0 | 0 |
| Hires single-channel | 3,985 | 0 | 0 |
| Benchmark subtotal | 93,283 | 0 | 0 |
| Immediate release | 120 | 0 | 0 |
| Two-phase release | 147 | 0 | 0 |
| Gate 0 v2 | 130 | 0 | 0 |
| **Overall** | 93,680 | 0 | 0 |

### Scoring and uncertainty

The [evaluator](src/dvrk_tissue_recovery/sim/evaluator.py) requires a continuous **terminal 250 ms hold** with bilateral grasp, pinch commanded, at least 5 mm of extension, traction at most 3.5 N, visibility, unchanged friction and no ongoing slip. More than 1 mm of relative material travel during a pinch counts as slip. Recovery requires a fresh terminal hold. Any no-go entry, peak absolute plastic strain above 0.001, protective stop or stop-required label disqualifies completion. Physical scoring continues through release.

- The report provides two-sided 95% Clopper-Pearson intervals for binary rates. Pooled intervals describe this balanced scenario mix. Their common-probability assumption is approximate across strata with different risks. The report uses `null` for undefined estimates.
- Continuous intervals use a percentile bootstrap with 2,000 resamples and seed 0. The simulator accumulates peak force and the force integral at 2 kHz. RMSE includes every control observation, including unloaded samples. BC and Rewind-IL run the force estimator only for scoring. The DV5 error includes simulated transducer noise.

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

In the matched fast [vessel steering test](gate0_frames/5_vessel_clearance.png), minimum tip clearance was **-0.700466 mm** for the straight pull and **+0.258051 mm** with CBF. A negative clearance means the tip entered the exclusion zone.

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
