# Classic PSM tissue recovery · Gate 0

This local MuJoCo experiment tests whether two rotary needle-driver jaws can hold, lose and permanently stretch a suspended strip using only frictional contact. The same arm, closing command and tissue parameters are used in all three nominal trials.

## Reproduce

Run from this directory with the supplied Python 3.13 environment.

```bash
PY=/workspace/dvrk-mujoco-day0/.venv/bin/python
"$PY" scripts/fetch_dvrk_meshes.py --check
MUJOCO_GL=egl "$PY" scripts/verify_gate0.py
```

The meshes are included. The simulation has no network, ROS, Xacro or Day-0 data dependency. For a separate Python environment, install `requirements.txt` and provide an EGL implementation. The verifier defaults to EGL and honors `MUJOCO_GL`. It writes [full metrics](gate0_results.json) and four PNGs to the project root. Use `--seeds N` for a longer sweep, with a minimum of 10 and a default of 12. Any failed nominal check, physics instability, incomplete rendering or reliability below 90% makes the command exit nonzero.

| Nominal trial | Measured outcome | Render |
| --- | --- | --- |
| Pinch | About 51 mN per rotary jaw | [Open and pinched](gate0_frames/1_pinch.png) |
| Elastic | 6.8554 mm stretch, 0.00044% set, zero plastic strain | [Load and release](gate0_frames/2_elastic_stretch.png) |
| Wet slip | 1.3063 mm of sliding through last contact, 6.9882 mm total relative travel | [Before and after friction drop](gate0_frames/3_slip.png) |
| Yield | 16.2396 mm stretch, 5.8177 mm residual, 35.824% set | [Load and release](gate0_frames/4_plastic_yield.png) |

The paired views use a common orthographic scale. Arrows report the mean free-edge displacement. The diagonal detail follows the jaw hinge. Gauge marks follow material vertices. MuJoCo renders the saved simulation states and Pillow lays out the panels, scales and measured values.

## Arm and contact model

[The stand-alone MJCF](assets/psm_classic.xml) retains the Classic DH chain and passive linkage transforms from the Day-0 PSM1 conversion. The visuals use the expanded JHU Classic URDF poses, including the 4162 shaft base, 0091 wrist and 006 tip. The bench rotates the whole PSM about the world X axis so the shaft points upward and the sheet hangs under gravity. The arm uses ideal gravity compensation.

- **Mass and inertia.** The geometry-estimated nominal inertials use the Day-0 collision-volume centers and principal axes. Link mass and all three principal moments scale together by 0.305 for the large arm links and 0.45 for the adaptor and housing. The roll and virtual pitch frame retain their estimates. The small wrist-pitch, wrist-yaw and individual jaw masses are 1.5, 0.6 and 0.35 g respectively. Moving mass totals 1.8080809935 kg. The verifier checks each mass, positive principal moments and the inertia triangle inequalities.
- **Actuation.** Nominal caps are 3 N·m at yaw and pitch, 15 N at insertion, 0.12 N·m at roll, 0.08 N·m at each wrist axis and 0.015 N·m per jaw. Mirrored position commands drive the two physical hinges directly. Their physical opening range is 0 to 0.69813 rad per side. The URDF's virtual negative closure command would cross the blades, so the model stops at face contact. The only equalities are the five pitch mimics.
- **Collision.** Fifteen active shapes share robot collision bit 1. The exclusions connect adjacent links, including the physical neighbors split across the URDF branches. A separate deliberately overclosed static pose confirms that jaw self-contact works. Detailed visual meshes are noncolliding. Only the two distal boxes also use tissue bit 2. Each spans 4.25–9.55 mm along jaw-local Y and 1.64 mm across the bite. Their inner faces meet at local X = 0. They approximate the opposing serrations with smooth pads.
- **Mechanical checks.** The verifier covers 101 samples per independent axis, all 128 endpoint combinations and 4,096 uniformly sampled poses. A dynamic out-and-back sweep uses 148,000 steps with mirrored jaw commands and a peak speed below 0.4 rad/s. The FK test measures distance from the origin to the roll axis and independently to the passive carrier's cannula axis. Its 43 mm local X offset comes from the center of the distal cannula in the insertion mesh. Only the FK grid initializes the mimic coordinates at each sample. The dynamic sweep integrates the constraints.

## What is measured

The [scene builder](dvrk_tissue_recovery/scene.py) makes a 5 × 21 triangular flex grid spanning 3.08 × 36 mm, with 0.74 mm thickness, 0.37 mm contact radius and nominal density 1,000 kg/m³. Only the top row is pinned. Stretch and bending elasticity use 30 kPa Young's modulus, Poisson ratio 0.3 and damping 0.005 s. Stretch yield is 0.4 and bending yield is disabled. Contact uses the sheet's higher friction priority, an elliptic cone and a 0.5 ms discrete step. Sheet self-contact is omitted for this uniaxial test.

Each trial starts with the open jaws straddling the free edge, settles for 80 ms, closes for 150 ms and holds the pinch for 60 ms. Both jaws target 0.038 rad in magnitude. The arm retracts via insertion, holds for 120 ms, opens over 200 ms and lets the strip relax for 250 ms. Only actuator commands and, in the wet trial, sliding friction change during motion.

- **Extension and set.** Extension is the downward displacement of the mean of the five free-edge vertices from the settled, ungrasped reference. Set is the signed post-release residual divided by loaded extension. The last 100 ms must vary by less than 0.1 mm. The 7 mm and 16.5 mm strokes test recovery and yield respectively.
- **Slip.** The wet trial repeats the elastic trajectory and changes friction from 0.72 to 0.20 when the commanded stroke crosses 5 mm. It projects the same central free-edge vertex into both rotating jaw frames. The report separates relative travel up to the last contact from travel through the end of the hold. The verifier requires bilateral load before the drop, the measured wet contact coefficient, over 1 mm of sliding by last contact and over 50 ms without contact before release.
- **Plasticity.** For stretch-only plasticity in this MuJoCo build, each triangle-edge entry in `mjData.plastic` is a squared rest-length increment in m². The JSON preserves the raw peak as `plastic_max_raw_m2`. The dimensionless `plastic_max` is the largest absolute value of `sqrt(1 + plastic / L0²) - 1`, using `flexedge_length0[flex_elemedge]`. An independent free-triangle test checks this conversion against relaxed edge lengths and checks quadratic scaling under doubled dimensions. The gate requires peak strain below 0.0001 in elastic and slip trials, and above 0.001 both loaded and relaxed in the yield trial.
- **Reliability and timing.** Each seed pairs all three modes using the same independent uniform perturbations in normal and lateral position (±0.12 mm), axial position (±0.18 mm), stiffness (±8%) and initial friction (0.66–0.78). Every step checks finiteness, solver warnings, simulation time, mimic residuals, velocity and contact bounds. The penetration limit is 0.18 mm. Throughput uses accumulated wall time inside `mj_step` during loaded randomized elastic holds. RTF equals steps/s times 0.0005 s.

These are simulation checks for a narrow strip and a prescribed axial pull. The geometry, actuator limits and material parameters are engineering assumptions. The tests establish repeatability for this setup and do not validate hardware loads or biological tissue behavior.

## Assets and licensing

The project uses the [MIT license](LICENSE). See [NOTICE](NOTICE) for the JHU and Zixing Jiang licenses, upstream CAD mapping and Intuitive Surgical disclaimer. To restore assets from a local checkout, run the following command.

```bash
"$PY" scripts/fetch_dvrk_meshes.py --source /workspace/dvrk-mujoco-day0/dvrk_model
```

Without arguments the fetcher downloads only the [manifest](assets/meshes.json) files at the pinned JHU commit. It verifies the source hashes and the converted housing STL before writing. Conversion uses trimesh 5.2.6 and pycollada 0.9.3 from the supplied environment. Offline `--check` uses only Python's standard library.
