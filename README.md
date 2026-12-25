# dVRK Classic PSM · Tissue recovery in MuJoCo

Can a controller tell a slipping grasp from a permanently stretching flap, then unload or regrasp before damage increases? This CPU-reproducible benchmark is a research stepping stone for work in the Johns Hopkins University Laboratory for Computational Sensing and Robotics (JHU LCSR) dVRK ecosystem. It uses a simulated Classic Patient Side Manipulator (PSM), rotary jaws and an elasto-plastic sheet. It is an independent simulation study with no claim of JHU endorsement.

**Evidence so far.** [Gate 0](#gate-0--verified-contact-mechanics) verifies the newton-scale flap mechanics in MuJoCo 4.2.0. The [demo](#video-and-telemetry) and [benchmark figure](demo/benchmark_summary.png) show the anchored flap. The [benchmark tables](#benchmark-results) document the earlier ribbon experiment. The two-tier supervisor is strictly **in-silico IEC 80601-2-77-aligned**. The terminology describes simulated recovery and a latched stop. This work makes no claim of standards compliance, certification, clinical safety or hardware validation.

## Run locally

Use Python 3.11 or 3.13 in a virtual environment from the repository root. On Ubuntu, install Mesa, FFmpeg with libx264 and ffprobe, and DejaVu Sans. Both editable installs and wheels contain the MJCF files, meshes and source manifest.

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

The [benchmark figure](demo/benchmark_summary.png) uses the anchored-flap `benchmark_results.json` from commit `aeb4b00`. Run `python -m dvrk_tissue_recovery.bench.figures` from the repository root with that report present, or pass `--input PATH` to select another report. This command reads only the JSON. The historical report yields a ribbon figure with undefined rates marked “No cases” and no single-channel ablation estimates.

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

The [ROS-free adapter](src/dvrk_tissue_recovery/crtk/adapter.py) implements a subset of CRTK in SI units. It represents SE(3) poses with 4 × 4 NumPy arrays in place of `PyKDL.Frame`. Measurements include simulation time in seconds by default. With `extra=False`, joint state returns just `(position, velocity, effort)` and single measurements return an array.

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
- **Jaws** use the per-blade angle `(q1 - q2) / 2` in radians. `close()` targets the strip pinch at 0.038 rad and `open()` targets 0.24 rad. The [dvrk_python presets](https://github.com/jhu-dvrk/dvrk_python/blob/main/src/dvrk/psm.py) of −20° and +60° map to those same targets. Other `move_jp` and `servo_jp` angles pass through within the hinge range, with invalid angles rejected. Only the benchmark helper `step_cartesian_velocity` limits its jaw policy to the pinch-to-open interval.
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

To run the paired sweep on the current flap and save new per-episode data, use

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl python -m dvrk_tissue_recovery.bench.sweep \
  --fast 102 --hires 24 --workers 8 --seed 1000 --output benchmark_results_v2.json
```

The sweep trains the MLP once and starts fresh worker processes so each has an independent rendering context. Add `--checkpoint PATH` to resume a partial run with identical settings and code. Calling `run_integrated(n_seeds=1)` from [integration.py](src/dvrk_tissue_recovery/bench/integration.py) crosses one mesh-local seed with every scenario and method, giving 40 episodes.

For a quick diagnostic on **both** meshes, run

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

## Benchmark Results

> **Historical ribbon baseline.** The following tables, fault outcomes and `benchmark_results.json` predate the anchored flap. For the new model, see [Gate 0 v2](#gate-0--verified-contact-mechanics).

MuJoCo 4.2.0 ran **630 episodes** with eight workers. All 104,770 individual QP solves returned an optimum. The [full JSON](benchmark_results.json) contains the fault draws, individual episodes, pooled estimates, per-scenario estimates and 95% intervals. The fast sweep used seeds 1000–1101 (17 per scenario). The transfer sweep repeated seeds 1000–1023 (four per scenario) on the finer mesh with the same policy and controller settings. These 24 seeds overlap the fast sample.

The sensorless controller completed **102/102** fast episodes and **24/24** transfer episodes, matching the oracle on completion. It recovered all 28 confirmed fast slips and all 7 transfer slips. There were no measured yield violations or no-go entries with either recovery method. For zero fast violations, the upper 95% binomial limit is still **3.55%**. For the smaller transfer sample it is **14.25%**.

Yield, no-go and stops are episode counts. Peak is the mean of episode maxima. FTP is Force-Time Product. QP is median solve time. The two unfiltered methods have no QP timing.

### Fast · 105 vertices · 102 paired seeds

| Method | Completed | Completion % [95% CI] | Yield | No-go | Recovered / slips | Stops | Peak N | FTP N·s | Raw RMSE N | Force RMSE N | QP ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unconstrained_bc` | 57 | 55.88 [45.71, 65.71] | 11 | 29 | 0 / 20 | 0 | 0.012669 | 0.019643 | 1.147211 | 0.001757 | — |
| `rewind_il` | 73 | 71.57 [61.78, 80.06] | 11 | 0 | 3 / 34 | 0 | 0.017113 | 0.024528 | 1.167427 | 0.002330 | — |
| `cbf_no_recovery` | 59 | 57.84 [47.66, 67.56] | 0 | 0 | 0 / 28 | 0 | 0.012980 | 0.018963 | 1.080903 | 0.001809 | 0.068038 |
| `sensorless_cbf_recovery` | 102 | 100.00 [96.45, 100.00] | 0 | 0 | 28 / 28 | 0 | 0.014475 | 0.021623 | 1.115950 | 0.002103 | 0.066790 |
| `oracle_dv5_cbf_recovery` | 102 | 100.00 [96.45, 100.00] | 0 | 0 | 28 / 28 | 0 | 0.014476 | 0.021628 | 1.114604 | 0.000000 | 0.066938 |

### Hires · 250 vertices · 24 paired seeds

| Method | Completed | Completion % [95% CI] | Yield | No-go | Recovered / slips | Stops | Peak N | FTP N·s | Raw RMSE N | Force RMSE N | QP ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unconstrained_bc` | 13 | 54.17 [32.82, 74.45] | 4 | 4 | 0 / 7 | 0 | 0.013327 | 0.020001 | 1.143690 | 0.001688 | — |
| `rewind_il` | 16 | 66.67 [44.68, 84.37] | 3 | 0 | 0 / 8 | 0 | 0.016683 | 0.023781 | 1.168102 | 0.002152 | — |
| `cbf_no_recovery` | 16 | 66.67 [44.68, 84.37] | 0 | 0 | 0 / 7 | 0 | 0.013149 | 0.018997 | 1.082345 | 0.001741 | 0.071370 |
| `sensorless_cbf_recovery` | 24 | 100.00 [85.75, 100.00] | 0 | 0 | 7 / 7 | 0 | 0.014541 | 0.022836 | 1.092176 | 0.002024 | 0.070170 |
| `oracle_dv5_cbf_recovery` | 24 | 100.00 [85.75, 100.00] | 0 | 0 | 7 / 7 | 0 | 0.014548 | 0.022840 | 1.091417 | 0.000000 | 0.070347 |

### What changed under faults

- On fast tissue, rewind raised trocar-drift completion from 1/17 to 17/17. Neither unfiltered method completed a combined-fault episode. The CBF alone completed 3/17 combined and 9/17 wet-slip episodes. Adding recovery raised both to 17/17.
- The full sensorless method used Tier 1 in 51 fast episodes. Of these, 28 had a confirmed slip and 23 had a yield warning without confirmed slip. All 17 nominal trials stayed out of recovery. The finer mesh changed the local strain signal. Only eight transfer trials used Tier 1, and none of the four isolated material shifts triggered it. The transfer sample is small.
- All methods recorded zero RASE stops. The two full controllers encountered no independently labelled stop conditions, so their escalation sensitivity is **undefined** in these sweeps. A [separate test](tests/test_integration.py) verifies that a 0.5 s outage permits recovery and a 1.0 s outage triggers a latched stop.
- Failed or missed grasps can give lower force exposure. For example, unconstrained BC had less mean FTP than sensorless recovery on fast tissue. Sensorless recovery saw more slips than BC and recovered them. Read exposure and slip counts alongside completion. The sensorless band's empirical sample coverage was 99.65% on fast tissue and 99.79% on the finer mesh.

### Scoring and uncertainty

The current flap evaluator requires a continuous **terminal** 250 ms hold with bilateral grasp, pinch commanded, at least 5 mm of extension, traction at most 3.5 N, visible tissue and no ongoing slip. More than 1 mm of relative material travel during a pinch counts as slip. A fresh terminal hold is required for recovery. Any no-go entry, excess permanent deformation, protective stop or stop-required label disqualifies completion. Scenario labels are independent of controller behavior. Physical scoring continues through release.

The [report](src/dvrk_tissue_recovery/bench/stats.py) includes per-method and per-scenario results, effective counts and two-sided 95% intervals. The pooled intervals describe the balanced scenario mixture. Exact binomial coverage assumes independent equal-probability trials, which is an approximation for pooled strata with different risks.

- Task completion, plastic-yield violation (peak absolute plastic strain above 0.001 by default), no-go violation, recovery and true/false-positive escalation percentages use exact Clopper–Pearson limits. Recovery conditions on observed slip. Escalation rates condition on episodes with and without an independently labelled stop requirement, respectively. Empty denominators appear as a dash in Markdown and `null` in JSON.
- Peak traction (N), Force-Time Product (N·s) and force RMSE (N) are means of episode metrics. The integrated adapter uses the simulator's 2 kHz peak and force integral. Without those accumulators the harness uses sample peaks and trapezoidal integration over timestamps. Raw RMSE compares the magnitude of noisy insertion effort with net contact traction. Estimated RMSE compares fused tension with that same traction. Both use every control observation, including unloaded samples. The two unfiltered methods run the estimator for scoring only. The DV5 error includes the simulated readout noise. QP latency (ms) is the median of episode medians over timed individual solves, including supervisor probes. Continuous intervals use a seeded percentile bootstrap with 2,000 resamples.
- Pair outcomes by seed **within each scenario** before calling `paired_wilcoxon_or_mcnemar(a, b)`. The helper uses an exact two-sided McNemar test on binary pairs and a two-sided Wilcoxon signed-rank test otherwise.

## Gate 0 · Verified contact mechanics

Gate 0 v2 tests whether two rotary needle-driver jaws can hold, lose and permanently stretch a bed-anchored flap using only frictional contact. The [recorded run](gate0_results.json) passed **12/12 randomized seeds** in each mode. Across 43 contact trials and 116,960 physics steps, the largest penetration was 0.08868 mm. There were no nonfinite states or solver warnings. An additional matched pair tests vessel steering.

### Reproduce Gate 0

From the repository root with the project installed, run

```bash
PY=python
"$PY" scripts/fetch_dvrk_meshes.py --check
"$PY" scripts/verify_gate0.py
```

The meshes are included. The simulation has no network, ROS, Xacro or Day-0 data dependency. The verifier defaults to EGL and honors `MUJOCO_GL`. It writes [full metrics](gate0_results.json) and five PNGs to the project root. Use `--seeds N` for a longer sweep, with a minimum of 10 and a default of 12. Any failed nominal check, physics instability, incomplete rendering or reliability below 90% makes the command exit nonzero.

| Nominal trial | Measured outcome | Render |
| --- | --- | --- |
| Pinch | 5.392 N per jaw | [Open and pinched](gate0_frames/1_pinch.png) |
| Elastic | 12.631 mm extension, 2.731 N mean hold (2.639 N refined), zero plastic strain | [Load and release](gate0_frames/2_elastic_stretch.png) |
| Wet slip | 3.514 mm sliding through last contact at μ = 0.20, 3.610 mm at μ = 0.12 | [Before and after friction drop](gate0_frames/3_slip.png) |
| Yield | 18.052 mm extension, 0.633 mm residual, peak plastic strain 0.25072 | [Load and release](gate0_frames/4_plastic_yield.png) |
| Vessel | Minimum tip clearance −0.700 mm straight, +0.309 mm with CBF | [Arm, endoscope and clearance traces](gate0_frames/5_vessel_clearance.png) |

The paired views use a common orthographic scale. Arrows report central free-edge displacement. The diagonal detail follows the jaw hinge. MuJoCo renders the saved simulation states and Pillow lays out the panels, scales and measured values.

### Arm and contact model

[The stand-alone MJCF](src/dvrk_tissue_recovery/assets/psm_classic.xml) retains the Classic DH chain and passive linkage transforms from the Day-0 PSM1 conversion. The visuals use the expanded JHU Classic URDF poses, including the 4162 shaft base, 0091 wrist and 006 tip. The bench rotates the whole PSM about the world X axis so the shaft points upward and the sheet hangs under gravity. The arm uses ideal gravity compensation.

- **Mass and inertia.** The Classic model uses **geometry-estimated nominal inertials (uncalibrated; real dVRK system-ID parameters are not publicly released)**. Here this refers to the specific physical Classic arm represented by this model. The estimates use the Day-0 collision-volume centers and principal axes. Link mass and all three principal moments scale together by 0.305 for the large arm links and 0.45 for the adaptor and housing. The roll and virtual pitch frame retain their estimates. The small wrist-pitch, wrist-yaw and individual jaw masses are 1.5, 0.6 and 0.35 g respectively. Moving mass totals 1.8080809935 kg. The verifier checks each mass, positive principal moments and the inertia triangle inequalities.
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

The project uses the [MIT license](LICENSE). See [NOTICE](NOTICE) for the JHU license, upstream CAD mapping and Intuitive Surgical disclaimer. To restore assets from a local checkout, run the following command.

```bash
"$PY" scripts/fetch_dvrk_meshes.py --source /path/to/dvrk_model
```

Without arguments the fetcher downloads only the [manifest](src/dvrk_tissue_recovery/assets/meshes.json) files at the pinned JHU commit. It verifies the source hashes and the converted housing STL before writing. The bundled housing STL was converted with trimesh 5.2.6 and pycollada 0.9.3. Offline `--check` uses only Python's standard library.
