# dVRK tissue recovery

In MuJoCo 4.2.0, the controller uses a simulated Classic dVRK PSM to pull back an elasto-plastic flap, regrip after a slip and release tension if the camera stays dark.

## v4.0 Stage 1 · development only

The primary controller, `sensorless_cbf_recovery`, uses a scripted pinch and pull, an RGB and motor estimator with online stiffness estimation, a CBF-QP and a two-tier supervisor.
The [dev results](results/benchmark_results_dev.json) cover 80 fast seeds (1000–1079) and 24 hires seeds (5000–5023), one scenario per seed.
Calibration used these same seeds. The v4 held-out ranges (3000–3159 and 7000–7079) remain reserved.

- **Policy audit.** `bc_cbf_recovery` replaces the scripted reference with the BC network under the same supervisor. Only this comparator, `unconstrained_bc` and `raw_bc_cbf` use learned actions in the sweep. `strip_rules_only` retains the previous direct return and visual hold servo. `cbf_no_recovery` uses the scripted reference and disables supervision.
- **Physical slip.** Wet contact permanently drops friction to a uniform draw from 0.090–0.105. Catastrophic slips use 0.005–0.020. Slip requires over 1 mm of measured material travel against the pads during a commanded pinch. The new recovery opens and recenters before taking a deeper bite, then regulates displacement from that bite. A failed retry latches a protective stop.
- **Fair stop comparison.** `simple_backoff_stop` adds the shared 0.70 s timer and latched unload and release to `reactive_admittance`. It also stops if its single regrasp fails. Blackout durations are uniform on adjoining intervals of 0.30–0.70 s and 0.70–1.35 s. The first visible sample resets the timer. Detection is quantized to 100 Hz.
- **Scoring.** `actual_slip_recovery` reports safe recoveries divided by physical slips, with counts and Wilson intervals. An empty denominator has a null estimate. Use `by_scenario` to distinguish wet-contact recovery from all slips, which include catastrophic events. A peak plastic strain of at least 0.001 disqualifies completion. `episodes[].extra` records the six event fields, the observed blind time and the physical terminal hold before protocol exclusions.
- **Inference.** The sweep pairs outcomes by scenario and seed. Recovery comparisons use pairs where both arms slipped. Holm adjustment covers the eight method comparisons separately per endpoint for each mesh and the pooled set. The pooled set weights each paired seed equally. These development comparisons are exploratory.

Run the development sweep from the repository root with the environment below active.

```bash
MUJOCO_GL=egl MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python -m dvrk_tissue_recovery.bench.sweep --split dev --output results/benchmark_results_dev.json
```

## Archived v3.0 single-shot held-out test results

The [test report](results/benchmark_results_test.json) records a clean checkout of **`v3.0-frozen` / `61f7693`**.
The benchmark cycled through eight scenarios, assigning one per seed and testing all seven methods on it.
**Fast** used n=160 seeds **2000–2159** and **hires** used n=80 seeds **6000–6079**.
The v3 dev seeds stayed strictly separate from this single-shot test (fast 1000–1079, hires 5000–5023).
All figures and tables in the following v3 sections describe the archived protocol.

### Completion and safety

Brackets give Wilson 95% confidence intervals in percent. Overall completion counts required stops as incomplete.
Recoverable completion covers the six scenarios without a required stop, including the out-of-margin stress test.

| Mesh | Method | Overall [95% CI] | Recoverable [95% CI] | Plastic yield | No-go | Tier-2 TPR / FPR |
|---|---|---:|---:|---:|---:|---:|
| fast | `unconstrained_bc` | 33.1% [26.3–40.7] | 44.2% [35.6–53.1] | 13.8% | 16.9% | 0.0% / 0.0% |
| fast | `raw_bc_cbf` | 37.5% [30.4–45.2] | 50.0% [41.2–58.8] | 12.5% | 12.5% | 0.0% / 0.0% |
| fast | `strip_rules_only` | 59.4% [51.6–66.7] | 79.2% [71.1–85.5] | 0.0% | 11.9% | 100.0% / 0.0% |
| fast | `reactive_admittance` | 59.4% [51.6–66.7] | 79.2% [71.1–85.5] | 0.0% | 12.5% | 0.0% / 0.0% |
| fast | `cbf_no_recovery` | 38.1% [31.0–45.8] | 50.8% [42.0–59.6] | 12.5% | 12.5% | 0.0% / 0.0% |
| fast | **`sensorless_cbf_recovery`** | **60.0% [52.3–67.3]** | 80.0% [72.0–86.2] | 0.0% | 11.9% | 100.0% / 0.8% |
| fast | `dv5_wrist_ft_cbf` | 61.9% [54.2–69.0] | 82.5% [74.7–88.3] | 0.0% | 11.9% | 100.0% / 0.8% |
| hires | `unconstrained_bc` | 37.5% [27.7–48.5] | 50.0% [37.7–62.3] | 13.8% | 12.5% | 0.0% / 0.0% |
| hires | `raw_bc_cbf` | 37.5% [27.7–48.5] | 50.0% [37.7–62.3] | 12.5% | 12.5% | 0.0% / 0.0% |
| hires | `strip_rules_only` | 61.2% [50.3–71.2] | 81.7% [70.1–89.4] | 0.0% | 12.5% | 100.0% / 0.0% |
| hires | `reactive_admittance` | 61.2% [50.3–71.2] | 81.7% [70.1–89.4] | 0.0% | 12.5% | 0.0% / 0.0% |
| hires | `cbf_no_recovery` | 37.5% [27.7–48.5] | 50.0% [37.7–62.3] | 12.5% | 12.5% | 0.0% / 0.0% |
| hires | **`sensorless_cbf_recovery`** | **61.2% [50.3–71.2]** | 81.7% [70.1–89.4] | 0.0% | 12.5% | 100.0% / 0.0% |
| hires | `dv5_wrist_ft_cbf` | 61.2% [50.3–71.2] | 81.7% [70.1–89.4] | 0.0% | 12.5% | 100.0% / 0.0% |

Yield and no-go rates count episodes with any permanent strain above 0.1% or any entry into the vessel exclusion zone, respectively.
Tier-2 true-positive rate (TPR) uses the 40 fast and 20 hires episodes requiring a stop.
False-positive rate (FPR) uses the remaining 120 fast and 60 hires episodes.

**Sensorless recovery triggered every required stop** and made one unnecessary stop on fast.
Its main weakness was [vessel registration](#what-breaks--limitations). The tip entered the exclusion zone in 19 of 20 fast trials and all 10 hires trials with out-of-margin shifts.

### Force estimation and tissue loading

Each value is a mean across episodes. Force RMSE is the root mean square error against simulated traction.
Peak traction is the maximum within each episode. The force-time product (FTP) integrates traction over the episode.

| Mesh | Method | Adaptive RMSE (N) | Nominal RMSE (N) | Peak traction (N) | FTP (N·s) |
|---|---|---:|---:|---:|---:|
| fast | `unconstrained_bc` | 0.28 | 0.58 | 2.70 | 4.56 |
| fast | `raw_bc_cbf` | 0.27 | 0.56 | 2.30 | 3.88 |
| fast | `strip_rules_only` | 0.26 | 0.58 | 1.24 | 2.26 |
| fast | `reactive_admittance` | 0.26 | 0.58 | 1.27 | 2.50 |
| fast | `cbf_no_recovery` | 0.26 | 0.56 | 1.96 | 3.20 |
| fast | **`sensorless_cbf_recovery`** | 0.26 | 0.58 | 1.24 | 2.26 |
| fast | `dv5_wrist_ft_cbf` | 0.01 | 0.97* | 1.24 | 2.30 |
| hires | `unconstrained_bc` | 0.28 | 0.58 | 2.69 | 4.53 |
| hires | `raw_bc_cbf` | 0.25 | 0.56 | 2.30 | 3.88 |
| hires | `strip_rules_only` | 0.24 | 0.57 | 1.19 | 2.22 |
| hires | `reactive_admittance` | 0.24 | 0.58 | 1.22 | 2.45 |
| hires | `cbf_no_recovery` | 0.24 | 0.56 | 1.93 | 3.13 |
| hires | **`sensorless_cbf_recovery`** | 0.23 | 0.57 | 1.19 | 2.21 |
| hires | `dv5_wrist_ft_cbf` | 0.01 | 0.94* | 1.19 | 2.25 |

The adaptive column reports the active estimator, including the simulated wrist force/torque (F/T) oracle for `dv5_wrist_ft_cbf`.
The nominal observer uses motor effort before bias correction or camera fusion.

\* The oracle bypasses the motor observer. Its nominal field reports the error of a constant zero prediction.

### Paired comparisons

Each cell gives **raw p / Holm-adjusted p** for `sensorless_cbf_recovery` against the listed method.
The exact two-sided McNemar tests pair outcomes by scenario and seed. Holm–Bonferroni adjusts the six comparisons separately for each endpoint and mesh.
The Tier-2 endpoint counts every latched stop, including false positives.

| Comparator | Completion, fast | Completion, hires | Tier-2 latch, fast | Tier-2 latch, hires |
|---|---:|---:|---:|---:|
| `unconstrained_bc` | 1.6e-11 / 9.6e-11 | 3.8e-6 / 2.3e-5 | 9.1e-13 / 5.5e-12 | 1.9e-6 / 1.1e-5 |
| `raw_bc_cbf` | 5.6e-9 / 2.8e-8 | 3.8e-6 / 2.3e-5 | 9.1e-13 / 5.5e-12 | 1.9e-6 / 1.1e-5 |
| `strip_rules_only` | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 |
| `reactive_admittance` | 1.0 / 1.0 | 1.0 / 1.0 | 9.1e-13 / 5.5e-12 | 1.9e-6 / 1.1e-5 |
| `cbf_no_recovery` | 1.0e-8 / 4.2e-8 | 3.8e-6 / 2.3e-5 | 9.1e-13 / 5.5e-12 | 1.9e-6 / 1.1e-5 |
| `dv5_wrist_ft_cbf` | 0.25 / 0.75 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 |

## What breaks / Limitations

- **The fixed 0.50 mm vessel margin fails under larger shifts.** When the true vessel shifts 0.60–1.40 mm, every controller enters the no-go zone in 95.0–100.0% of trials.
- **Friction limits force estimation.** Unmodeled transmission and seal friction in the simulated plant leave the fixed nominal observer at 0.58 N RMSE on fast and 0.57 N on hires.
  Online bias adaptation with camera fusion reduces this to 0.26 N and 0.23 N, still well above the 0.01 N wrist F/T oracle. This comparison measures the combined effect of adaptation and fusion.
  On the paired subset in FIG. 04, RGB only beats sensorless fusion on force RMSE (0.19 N vs 0.30 N fast, n=16; 0.18 N vs 0.21 N hires, n=8), because RGB only does not refit stiffness and keeps the fixed 155 N/m prior, while fusion mixes in motor estimates that unmodeled friction corrupts on clean visible frames.
  Motor effort still carries the estimate when vision drops: on those paired seeds, RGB only rises to 0.39 N on both meshes under transient occlusion and to 0.45 N fast / 0.43 N hires in prolonged blackout, while sensorless fusion stays at 0.29 N / 0.30 N and 0.25 N / 0.25 N.
- **Removing the neural net barely changes completion.** `strip_rules_only` bypasses the MLP and retains the shield, CBF-QP and supervisor.
  Its completion rates (59.4% fast, 61.2% hires) tie `sensorless_cbf_recovery` (60.0%, 61.2%) in the paired tests (p = 1.0 on both meshes).
  The results support attributing the gains to the deterministic controller, though the tests cannot establish exact equivalence.
- **Completion alone hides missed stops.** `reactive_admittance` achieves similar completion and 0.0% plastic yield on both meshes.
  On `prolonged_blackout` and `catastrophic_slip` its protective-stop TPR is 0.0%, versus 100.0% for `sensorless_cbf_recovery`.
- **The study covers simulation only.** There is no hardware validation or JHU endorsement. We make no clinical or regulatory claims.

## Scenario highlights

Each scenario has 20 fast and 10 hires trials per method. The three BC baselines below are `unconstrained_bc`, `raw_bc_cbf` and `cbf_no_recovery`.

| Scenario | Held-out observations |
|---|---|
| `friable_yield` | Sensorless recovery had 0.0% plastic yield on both meshes. All three BC baselines had 100.0%. |
| `wet_slip` | Sensorless recovery completed 90.0% on each mesh. The BC baselines completed 0.0–5.0% on fast and 0.0% on hires. |
| `vessel_in_margin` | With 0.20–0.45 mm shifts, all CBF methods had 0.0% no-go violations. Unconstrained BC reached 35.0% on fast. |
| `vessel_out_of_margin` | Every controller incurred 95.0–100.0% no-go violations on fast and 100.0% on hires. |

The friction drop in `wet_slip` did not always cause the flap to slip. After confirmed slip, the sensorless controller regained a stable hold in 3 of 5 fast trials and 0 of 1 hires trial.

![Overall completion with Wilson intervals, tissue loads, Tier-2 stop rates and force errors on the frozen test split](demo/benchmark_summary.png)

## Controller and demo

[![Watch the two sensorless trials with synchronized camera views and traction traces](demo/demo_preview.png)](demo/dvrk_tissue_recovery_demo.mp4)

[Watch the MP4](demo/dvrk_tissue_recovery_demo.mp4) to see a regrasp after a friction drop, then a blackout that triggers unloading, jaw release and a stop that requires operator reset.
These are illustrative trials separate from the test split.

1. The [task reference](src/dvrk_tissue_recovery/bench/harness.py) commands a pinch and requests a pull once contact is detected. The archived v3 demo used a [BC policy](src/dvrk_tissue_recovery/bench/policy.py) trained on five scripted demonstrations.
2. The [estimator](src/dvrk_tissue_recovery/perception/estimator.py) combines motor effort and visible flap motion. Only the oracle receives a simulated force sensor signal.
3. The [shield](src/dvrk_tissue_recovery/control/strip.py) adjusts the pull and applies a control barrier function quadratic program (CBF-QP) to limit force, strain and motion toward the vessel.
4. The [supervisor](src/dvrk_tissue_recovery/control/safety_fsm.py) can unload or regrip locally. A Tier-2 stop locks out automatic restart.

The [evaluator](src/dvrk_tissue_recovery/sim/evaluator.py) checks contact and tissue state at 2,000 Hz.
Completion requires a stable grasp for the final 250 ms with at least 5.00 mm extension, traction at or below 3.50 N and an unobstructed view.
A slip requires a fresh hold. A yield violation, vessel intrusion or protective stop disqualifies the episode.

## Run locally

Use Python 3.12 with FFmpeg, ffprobe and a headless OpenGL backend. On Ubuntu, install `ffmpeg libegl1 libgl1-mesa-dri libosmesa6 fonts-dejavu-core`.
Use `MUJOCO_GL=osmesa` if EGL is unavailable.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' 'mujoco==4.2.0' 'numpy==2.5.5' 'scipy==1.18.1'
export MUJOCO_GL=egl
pytest
dvrk-demo --output demo/dvrk_tissue_recovery_demo.mp4
python -m dvrk_tissue_recovery.bench.figures --input results/benchmark_results_test.json --output demo/benchmark_summary.png
```

The demo also writes `demo/demo_preview.png`. The figure command reads the saved test report without running the simulator.
Use `pytest -m "slow or not slow"` to include rollouts and video encoding.

### Reproduce the archived v3 benchmark

Use `dev` for iteration. To independently reproduce the frozen evaluation, run the following from the repository root with the environment above active.
A detached worktree keeps the source at the tagged revision. Separate output paths preserve both original reports.

```bash
git worktree add --detach .work/frozen v3.0-frozen
PYTHONPATH="$PWD/.work/frozen/src" python -m dvrk_tissue_recovery.bench.sweep --split dev --workers 8 --output .work/repro_dev.json
PYTHONPATH="$PWD/.work/frozen/src" python -m dvrk_tissue_recovery.bench.sweep --split test --workers 8 --output .work/repro_test.json
```

The detached v3 worktree selects the historical seed ranges. A reproduction is a separate run and leaves the single-shot results unchanged.

[MIT license](LICENSE) · [Third-party notices](NOTICE) · [Mesh provenance](src/dvrk_tissue_recovery/assets/meshes.json)
