# dVRK Classic PSM · Tissue recovery in MuJoCo

Can a controller tell a slipping grasp from a permanently stretching strip, then unload or regrasp before damage increases? This CPU-reproducible benchmark is a research stepping stone for work in the Johns Hopkins University Laboratory for Computational Sensing and Robotics (JHU LCSR) dVRK ecosystem. It uses a simulated Classic Patient Side Manipulator (PSM), rotary jaws and an elasto-plastic sheet. It is an independent simulation study with no claim of JHU endorsement.

**Evidence so far.** [Gate 0](#gate-0--verified-contact-mechanics) verifies the contact mechanics in MuJoCo 4.2.0. [Benchmark Results](#benchmark-results) are pending integration. The two-tier supervisor is strictly **in-silico IEC 80601-2-77-aligned**. The terminology describes simulated recovery and a latched stop. This work makes no claim of standards compliance, certification, clinical safety or hardware validation.

## Run locally

Use Python 3.11 or 3.13 in a virtual environment from the repository root. On Ubuntu, install Mesa, FFmpeg with libx264 and ffprobe, and DejaVu Sans. The editable install keeps the bundled MJCF and mesh paths available.

```bash
sudo apt-get install libosmesa6 libegl1 libgl1-mesa-dri ffmpeg fonts-dejavu-core
python -m pip install -e ".[dev]" "mujoco==4.2.0"
export MUJOCO_GL=osmesa
python -m pytest
dvrk-demo --out dvrk-demo.mp4
```

Use `MUJOCO_GL=egl` on systems with EGL. The [CI matrix](.github/workflows/ci.yml) probes OSMesa first and falls back to EGL. Both Python versions run the full discovered suite. The integration checks cover the MuJoCo import boundary, plastic-state reset, CRTK interface parity, plausible masses, absence of grasp welds and QP feasibility as those modules land. Run `python -m pytest tests/test_bench.py` for the isolated CPU benchmark and encoder tests.

### Video and telemetry

`dvrk-demo` renders a 1280 × 720 H.264 MP4 at **60 FPS**. Select `--mode elastic`, `--mode slip` or the default `--mode plastic`. The left view tracks the jaw hinge and projects the tissue boundary onto the simulated close-up. Each heatmap cell shows the largest absolute plastic strain across its two triangles. The time plots show tension with its uncertainty band, contact traction, the force and strain margins, and cumulative Force-Time Product.

The standalone [Gate 0 replay](src/dvrk_tissue_recovery/bench/gate0.py) is open loop. Traction is the sum of tangential contact magnitudes, and the heatmap uses the recorded plastic state. The **illustrative monitor** uses ideal edge tracking, nominal linear elasticity, a heuristic uncertainty band and example thresholds. Its regime and tier badges annotate the replay. They do not command recovery or measure supervisor performance.

With the simulator, perception and control modules installed, `dvrk-demo --mode sensorless --out closed-loop.mp4` records the nominal sensorless controller and actual supervisor decisions, including any early stop. The camera uses the simulator's endoscope. Each 60 Hz frame pairs the nearest 100 Hz control sample with its matching image and vertex strain field.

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

## Paired out-of-distribution benchmark

The [base policy](src/dvrk_tissue_recovery/bench/policy.py) is a two-layer NumPy MLP trained with Adam on standardized state and action arrays. It predicts five consecutive `[vx, vy, vz, jaw]` commands in m/s and radians and executes the first at each update. The axial state uses elapsed time, jaw angle, visual extension and vertical tool speed. The supplied 100 Hz kinematic demonstrations close, pull downward and hold. Perturbing the measured state while predicting the next command discourages copying the current jaw angle and velocity. They provide a fast training baseline without PyTorch or simulator-derived force labels. For measured demonstrations, pass an iterable of `(states, actions)` trajectories to `fit`. Chunks repeat the last command at the end of each trajectory.

```python
from dvrk_tissue_recovery.bench.policy import ActionChunkedBC, scripted_demos

policy = ActionChunkedBC(seed=0).fit(scripted_demos(seed=0))
policy.save("axial.npz")
policy = ActionChunkedBC.load("axial.npz")
```

The [harness](src/dvrk_tissue_recovery/bench/harness.py) crosses **100 paired seeds × 6 scenarios × 5 methods** by default. For each seed, every method receives the same immutable fault specification and fresh component instances. Scenarios are nominal, wet slip, stiffness/yield shift, sinusoidal trocar drift (5–15 mm at 0.2–0.3 Hz), visual occlusion and a combined episode reusing all four fault draws.

| Method | Intervention |
| --- | --- |
| `unconstrained_bc` | Execute the base policy directly. |
| `rewind_il` | State-only Rewind-IL adaptation. Overlapping chunk disagreement triggers a servo return to a buffered pose. It omits semantic checkpoint selection and conformal calibration from the paper. |
| `cbf_no_recovery` | Filter the same policy with the CBF-QP, with active unload and regrasp disabled. |
| `sensorless_cbf_recovery` | Use the estimator uncertainty and both supervisor tiers. |
| `oracle_dv5_cbf_recovery` | Substitute true simulator traction with zero force uncertainty. This idealized comparator does not model da Vinci 5 hardware. |

### Running the benchmark

After integration, the [MuJoCo adapters](src/dvrk_tissue_recovery/bench/integration.py) connect the simulator, sensorless estimator and safety controllers. The default run uses 1.5 s episodes, including any latched release. For a smoke test, set `n_seeds=1`.

```python
from dvrk_tissue_recovery.bench.integration import run_integrated
from dvrk_tissue_recovery.bench.stats import format_json, format_markdown

episodes = run_integrated(n_seeds=100, seed=0)
print(format_markdown(episodes))
report = format_json(episodes)
```

The environment adapter supplies `reset()` and `step(ee_vel_cmd, jaw_pos_cmd)`, both returning a [`Sample`](src/dvrk_tissue_recovery/bench/harness.py). Its independent labels specify completion, slip, recovery, no-go entry and whether a stop is warranted. `estimator_factory()` returns a callable from `CRTKObservation` to `EstimatorOutput`. `controller_factory(method)` configures the three CBF variants and returns a callable from `(observation, estimate, action)` to `CBFCommand`. Wrap native component methods at these boundaries. [The mock environment test](tests/test_bench.py) demonstrates `run_benchmark(env_factory, estimator_factory, controller_factory, policy)`.

The integrated adapter labels an episode as requiring a stop if it detects plastic yield, no-go entry, traction above 0.025 N for 100 ms or visual occlusion for 300 ms. Overload and occlusion durations use the control clock. The label freezes at the first stop so a later fault cannot justify an earlier escalation. These thresholds are simulation conventions for scoring. Recovery requires a confirmed slip followed by a grasp and task completion. The harness keeps the oracle channel empty for the sensorless estimator and replaces the force and uncertainty only for the oracle controller.

## Benchmark Results

**Pending the integrated MuJoCo run.** Populate this section with the per-scenario tables and raw paired observations after integration. Mock episodes test bookkeeping only. Gate 0 measures contact mechanics under prescribed motion and supplies no controller comparison.

**Integration caveat.** In an initial smoke test with the default components, the sensorless force estimate and its uncertainty exceeded the 0.025 N controller threshold before contact. The recovery supervisor stopped early and the filter-only variant produced large contact loads. Check the estimator and controller scales together before interpreting comparative results.

The [report](src/dvrk_tissue_recovery/bench/stats.py) groups episodes by scenario and method, preserving the seed as the sampling unit. Each cell includes its effective count and a two-sided 95% confidence interval.

- Task completion, plastic-yield violation (peak absolute plastic strain above 0.001 by default), no-go violation, recovery and true/false-positive escalation percentages use exact Clopper–Pearson limits. Recovery conditions on observed slip. Escalation rates condition on episodes with and without an independently labelled stop requirement, respectively. Empty denominators appear as a dash in Markdown and `null` in JSON.
- Peak traction (N), Force-Time Product (N·s) and force RMSE (N) are means of episode metrics. The integrated adapter uses the simulator's 2 kHz peak and force integral. Without those accumulators the harness uses sample peaks and trapezoidal integration over timestamps. The two unfiltered methods run the estimator for scoring only. Oracle force RMSE is zero by construction. QP latency (ms) is the median of episode medians where a solve was timed. Continuous intervals use a seeded percentile bootstrap with 2,000 resamples.
- Pair outcomes by seed **within each scenario** before calling `paired_wilcoxon_or_mcnemar(a, b)`. The helper uses an exact two-sided McNemar test on binary pairs and a two-sided Wilcoxon signed-rank test otherwise.

## Gate 0 · Verified contact mechanics

This experiment tests whether two rotary needle-driver jaws can hold, lose and permanently stretch a suspended strip using only frictional contact. All three nominal trials use the same arm, closing command and initial material parameters.

The [recorded run](gate0_results.json) passed all **12/12 paired seeds** in each mode, with 39 trials including nominal runs, 98,280 coupled steps, zero nonfinite runs and zero warnings. Maximum penetration was 0.07489 mm. Randomized elastic holds achieved 1,848.8 steps/s (0.9244× real time) on the original machine. That timing covers only `mj_step` during loaded holds.

### Reproduce Gate 0

From the repository root with the project installed, run

```bash
PY=python
"$PY" scripts/fetch_dvrk_meshes.py --check
"$PY" scripts/verify_gate0.py
```

The meshes are included. The simulation has no network, ROS, Xacro or Day-0 data dependency. The verifier defaults to EGL and honors `MUJOCO_GL`. It writes [full metrics](gate0_results.json) and four PNGs to the project root. Use `--seeds N` for a longer sweep, with a minimum of 10 and a default of 12. Any failed nominal check, physics instability, incomplete rendering or reliability below 90% makes the command exit nonzero.

| Nominal trial | Measured outcome | Render |
| --- | --- | --- |
| Pinch | About 51 mN per rotary jaw | [Open and pinched](gate0_frames/1_pinch.png) |
| Elastic | 6.8554 mm stretch, 0.00044% set, zero plastic strain | [Load and release](gate0_frames/2_elastic_stretch.png) |
| Wet slip | 1.3063 mm of sliding through last contact, 6.9882 mm total relative travel | [Before and after friction drop](gate0_frames/3_slip.png) |
| Yield | 16.2396 mm stretch, 5.8177 mm residual, 35.824% set | [Load and release](gate0_frames/4_plastic_yield.png) |

The paired views use a common orthographic scale. Arrows report the mean free-edge displacement. The diagonal detail follows the jaw hinge. Gauge marks follow material vertices. MuJoCo renders the saved simulation states and Pillow lays out the panels, scales and measured values.

### Arm and contact model

[The stand-alone MJCF](assets/psm_classic.xml) retains the Classic DH chain and passive linkage transforms from the Day-0 PSM1 conversion. The visuals use the expanded JHU Classic URDF poses, including the 4162 shaft base, 0091 wrist and 006 tip. The bench rotates the whole PSM about the world X axis so the shaft points upward and the sheet hangs under gravity. The arm uses ideal gravity compensation.

- **Mass and inertia.** The Classic model uses **geometry-estimated nominal inertials (uncalibrated; real dVRK system-ID parameters are not publicly released)**. Here this refers to the specific physical Classic arm represented by this model. The estimates use the Day-0 collision-volume centers and principal axes. Link mass and all three principal moments scale together by 0.305 for the large arm links and 0.45 for the adaptor and housing. The roll and virtual pitch frame retain their estimates. The small wrist-pitch, wrist-yaw and individual jaw masses are 1.5, 0.6 and 0.35 g respectively. Moving mass totals 1.8080809935 kg. The verifier checks each mass, positive principal moments and the inertia triangle inequalities.
- **Actuation.** Nominal caps are 3 N·m at yaw and pitch, 15 N at insertion, 0.12 N·m at roll, 0.08 N·m at each wrist axis and 0.015 N·m per jaw. Mirrored position commands drive the two physical hinges directly. Their physical opening range is 0 to 0.69813 rad per side. The URDF's virtual negative closure command would cross the blades, so the model stops at face contact. The only equalities are the five pitch mimics.
- **Collision.** Fifteen active shapes share robot collision bit 1. The exclusions connect adjacent links, including the physical neighbors split across the URDF branches. A separate deliberately overclosed static pose confirms that jaw self-contact works. Detailed visual meshes are noncolliding. Only the two distal boxes also use tissue bit 2. Each spans 4.25–9.55 mm along jaw-local Y and 1.64 mm across the bite. Their inner faces meet at local X = 0. They approximate the opposing serrations with smooth pads.
- **Mechanical checks.** The verifier covers 101 samples per independent axis, all 128 endpoint combinations and 4,096 uniformly sampled poses. A dynamic out-and-back sweep uses 148,000 steps with mirrored jaw commands and a peak speed below 0.4 rad/s. The FK test measures distance from the origin to the roll axis and independently to the passive carrier's cannula axis. Its 43 mm local X offset comes from the center of the distal cannula in the insertion mesh. Only the FK grid initializes the mimic coordinates at each sample. The dynamic sweep integrates the constraints.

### What is measured

The [scene builder](src/dvrk_tissue_recovery/scene.py) makes a 5 × 21 triangular flex grid spanning 3.08 × 36 mm, with 0.74 mm thickness, 0.37 mm contact radius and nominal density 1,000 kg/m³. Only the top row is pinned. Stretch and bending elasticity use 30 kPa Young's modulus, Poisson ratio 0.3 and damping 0.005 s. Stretch yield is 0.4 and bending yield is disabled. Contact uses the sheet's higher friction priority, an elliptic cone and a 0.5 ms discrete step. Sheet self-contact is omitted for this uniaxial test.

Each trial starts with the open jaws straddling the free edge, settles for 80 ms, closes for 150 ms and holds the pinch for 60 ms. Both jaws target 0.038 rad in magnitude. The arm retracts via insertion, holds for 120 ms, opens over 200 ms and lets the strip relax for 250 ms. Only actuator commands and, in the wet trial, sliding friction change during motion.

- **Extension and set.** Extension is the downward displacement of the mean of the five free-edge vertices from the settled, ungrasped reference. Set is the signed post-release residual divided by loaded extension. The last 100 ms must vary by less than 0.1 mm. The 7 mm and 16.5 mm strokes test recovery and yield respectively.
- **Slip.** The wet trial repeats the elastic trajectory and changes friction from 0.72 to 0.20 when the commanded stroke crosses 5 mm. It projects the same central free-edge vertex into both rotating jaw frames. The report separates relative travel up to the last contact from travel through the end of the hold. The verifier requires bilateral load before the drop, the measured wet contact coefficient, over 1 mm of sliding by last contact and over 50 ms without contact before release.
- **Plasticity.** For stretch-only plasticity in this MuJoCo build, each triangle-edge entry in `mjData.plastic` is a squared rest-length increment in m². The JSON preserves the raw peak as `plastic_max_raw_m2`. The dimensionless `plastic_max` is the largest absolute value of `sqrt(1 + plastic / L0²) - 1`, using `flexedge_length0[flex_elemedge]`. An independent free-triangle test checks this conversion against relaxed edge lengths and checks quadratic scaling under doubled dimensions. The gate requires peak strain below 0.0001 in elastic and slip trials, and above 0.001 both loaded and relaxed in the yield trial.
- **Reliability and timing.** Each seed pairs all three modes using the same independent uniform perturbations in normal and lateral position (±0.12 mm), axial position (±0.18 mm), stiffness (±8%) and initial friction (0.66–0.78). Every step checks finiteness, solver warnings, simulation time, mimic residuals, velocity and contact bounds. The penetration limit is 0.18 mm. Throughput uses accumulated wall time inside `mj_step` during loaded randomized elastic holds. RTF equals steps/s times 0.0005 s.

These are simulation checks for a narrow strip and a prescribed axial pull. The geometry, actuator limits and material parameters are engineering assumptions. The tests establish repeatability for this setup and do not validate hardware loads or biological tissue behavior.

## Prior art and attribution

- [pradeepsuryad/ActiveGuide](https://github.com/pradeepsuryad/ActiveGuide) (MIT) demonstrates MuJoCo dVRK rigid virtual fixtures using joint-space QPs with remote-center and forbidden-region constraints.
- Tang et al., [SurgForge](https://arxiv.org/abs/2612.23756) (arXiv:2612.23756, December 2026), describe a GPU-accelerated surgical simulation and synthetic-data platform built on NVIDIA Newton.
- [SurRoL](https://github.com/med-air/SurRoL) provides a dVRK-compatible surgical learning platform. [AMBF](https://github.com/WPI-AIM/ambf) provides asynchronous multibody simulation. The JHU ecosystem includes [jhu-dvrk/dvrk_simulator_base](https://github.com/jhu-dvrk/dvrk_simulator_base), [dvrk_pybullet](https://github.com/jhu-dvrk/dvrk_pybullet), [dvrk_isaac_sim](https://github.com/jhu-dvrk/dvrk_isaac_sim) and [dvrk_newton](https://github.com/jhu-dvrk/dvrk_newton).
- Gehan Zheng, Sanjay Seenivasan, Matthew Johnson-Roberson and Weiming Zhi, [Rewind-IL: Online Failure Detection and State Respawning for Imitation Learning](https://arxiv.org/abs/2604.16683), IEEE RA-L 2026 Early Access, [DOI 10.1109/LRA.2026.3734897](https://doi.org/10.1109/LRA.2026.3734897), arXiv:2604.16683. This work motivates the chunk-consistency comparator.
- For dVRK dynamics, see Wang et al. on [convex dynamic model identification](https://arxiv.org/abs/1902.10875) (arXiv:1902.10875) and Zhou et al. on [dVRK-Si identification and gravity compensation](https://arxiv.org/abs/2603.12099v2) (arXiv:2603.12099v2). Yang and Wu investigate [friction compensation for sensorless force estimation](https://arxiv.org/abs/2612.35981) (arXiv:2612.35981). These studies motivate the separation of simulated ground truth from estimated loads.

## Assets and licensing

The project uses the [MIT license](LICENSE). See [NOTICE](NOTICE) for the JHU and Zixing Jiang licenses, upstream CAD mapping and Intuitive Surgical disclaimer. To restore assets from a local checkout, run the following command.

```bash
"$PY" scripts/fetch_dvrk_meshes.py --source /workspace/dvrk-mujoco-day0/dvrk_model
```

Without arguments the fetcher downloads only the [manifest](assets/meshes.json) files at the pinned JHU commit. It verifies the source hashes and the converted housing STL before writing. Conversion uses trimesh 5.2.6 and pycollada 0.9.3 from the supplied environment. Offline `--check` uses only Python's standard library.
