# dVRK tissue recovery

In MuJoCo 4.2.0, the controller uses a simulated Classic dVRK PSM to pull back an elasto-plastic flap, regrip after a slip and release tension if the camera stays dark.

The latest results are from v4.0. The [v5 protocol](docs/PREREGISTRATION_v5.md) is pre-registered, and there are no v5 results yet.

## v4.0 single-shot held-out test results

The [test report](results/benchmark_results_test.json) was produced from a clean checkout of **`v4.0-frozen` / `e347493`** (`git_dirty: false`).
`git diff v4.0-frozen 2af413a -- src/ tests/` is empty, so no source or test changed between the freeze and the commit that saved this report.
The later disclosure commit changes only `README.md`, the figure-rendering script `src/dvrk_tissue_recovery/bench/figures.py` and `demo/benchmark_summary.png`. It does not change the report, and it does not rerun the benchmark.
The benchmark cycles through eight scenarios, assigns one per seed and runs all nine methods on it.
**Fast** used n=160 seeds **3000–3159** and **hires** used n=80 seeds **7000–7079**.
These ranges are disjoint from the development seeds (fast 1000–1079, hires 5000–5023).

Run provenance: the sweep started with 8 workers. At 1792 of 2208 episodes the kernel out-of-memory killer stopped it at 13:24 IST.
It was resumed from the same checkpoint with 4 workers and finished at 13:38 IST. The checkpoint validates a contiguous, correctly paired prefix, and all 2208 checkpoint rows match the saved report exactly.
The report therefore records `workers: 4`. Worker count does not enter the simulation.

**Renamed method.** `qp_supervisor_direct` was called `strip_rules_only` in v4. The old name was misleading, because the method runs the full QP and supervisor. The frozen v4 report and the `v4.0-frozen` code still use the key `strip_rules_only`. The tables below use the new name for the same data.

The summary figure now labels this run `FROZEN TEST SPLIT (v4.0-frozen, e347493)`. The figure code previously printed that badge only for the v3.0 frozen commit.

### What changed since v3

- **Policy audit.** `bc_cbf_recovery` runs the BC network under the same supervisor as `sensorless_cbf_recovery`. Only it, `unconstrained_bc` and `raw_bc_cbf` use learned actions.
- **Physical slip.** Wet contact drops friction to 0.090–0.105 and catastrophic slips to 0.005–0.020. A slip is over 1 mm of material travel against the pads during a commanded pinch. Recovery opens, recenters, takes a deeper bite and regulates displacement from that bite. A failed retry latches a protective stop.
- **Regrasp is not the same for every method.** The staged recoil-clearance regrasp (5.5 mm clearance, then a 2 mm deeper bite) is used by `sensorless_cbf_recovery`, `bc_cbf_recovery` and `dv5_wrist_ft_cbf` (`staged_regrasp=True`). `qp_supervisor_direct` runs with `staged_regrasp=False`, the old direct regrasp (1.4 mm bite, no clearance). `simple_backoff_stop` and `reactive_admittance` keep the old reactive regrasp (1.4 mm depth, no clearance). The [v5 code](#comparator-regrasp) removes this difference.
- **The slip ranges changed.** See [the v3 to v4 fault ranges](#fault-ranges-changed-between-v3-and-v4). v3 and v4 slip results are not comparable.
- **Fair stop comparison.** `simple_backoff_stop` adds the shared 0.70 s blackout timer and latched unload and release to `reactive_admittance`, and stops if its single regrasp fails.
- **Blackouts.** Transient occlusions last 0.30–0.70 s and prolonged blackouts 0.70–1.35 s, drawn uniformly.

### Fault ranges changed between v3 and v4

The `v4.0-frozen` commit (`e347493`) changed four fault ranges. The two friction ranges became both narrower and lower.

| Scenario | v3 | v4 |
|---|---:|---:|
| `wet_slip`, friction μ | 0.12–0.20 | 0.090–0.105 |
| `catastrophic_slip`, friction μ | 0.02–0.05 | 0.005–0.020 |
| `transient_occlusion`, duration | 0.25–0.55 s | 0.30–0.70 s |
| `prolonged_blackout`, duration | 0.90–1.50 s | 0.70–1.35 s |

- **Effect on the slip test.** In the v3 test, only 6 of 30 `wet_slip` trials physically slipped for `sensorless_cbf_recovery`, and it recovered 3 of them. In v4 all 30 slipped and it recovered all 30.
- **Same commit as the method.** That commit also introduced the staged regrasp. The v4 recovery rate therefore reflects a new method on a new, narrow friction range. It does not show recovery at other friction levels.

### Completion and safety

Brackets are Wilson 95% intervals. Counts are completed episodes over episodes.
Overall completion counts protective stops as incomplete. Recoverable completion covers the six scenarios without a required stop, including the out-of-margin vessel stress test.

| Mesh | Method | Overall [95% CI] | Recoverable [95% CI] | Plastic yield | No-go | Tier-2 TPR | Tier-2 FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| fast | `unconstrained_bc` | 58/160 = 36.2% [29.2–43.9] | 58/120 = 48.3% [39.6–57.2] | 22/160 | 22/160 | 0/40 | 0/120 |
| fast | `raw_bc_cbf` | 61/160 = 38.1% [31.0–45.8] | 61/120 = 50.8% [42.0–59.6] | 20/160 | 19/160 | 0/40 | 0/120 |
| fast | `bc_cbf_recovery` | 101/160 = 63.1% [55.4–70.2] | 101/120 = 84.2% [76.6–89.6] | 0/160 | 17/160 | 40/40 | 0/120 |
| fast | `qp_supervisor_direct` | 82/160 = 51.2% [43.6–58.9] | 82/120 = 68.3% [59.6–76.0] | 0/160 | 17/160 | 40/40 | 15/120 |
| fast | `reactive_admittance` | 81/160 = 50.6% [43.0–58.3] | 81/120 = 67.5% [58.7–75.2] | 0/160 | 18/160 | 0/40 | 0/120 |
| fast | `simple_backoff_stop` | 81/160 = 50.6% [43.0–58.3] | 81/120 = 67.5% [58.7–75.2] | 0/160 | 18/160 | 40/40 | 20/120 |
| fast | `cbf_no_recovery` | 60/160 = 37.5% [30.4–45.2] | 60/120 = 50.0% [41.2–58.8] | 20/160 | 20/160 | 0/40 | 0/120 |
| fast | **`sensorless_cbf_recovery`** | **102/160 = 63.8% [56.1–70.8]** | 102/120 = 85.0% [77.5–90.3] | 0/160 | 17/160 | 40/40 | 0/120 |
| fast | `dv5_wrist_ft_cbf` | 103/160 = 64.4% [56.7–71.4] | 103/120 = 85.8% [78.5–91.0] | 0/160 | 17/160 | 40/40 | 0/120 |
| hires | `unconstrained_bc` | 27/80 = 33.8% [24.3–44.6] | 27/60 = 45.0% [33.1–57.5] | 13/80 | 13/80 | 0/20 | 0/60 |
| hires | `raw_bc_cbf` | 30/80 = 37.5% [27.7–48.5] | 30/60 = 50.0% [37.7–62.3] | 10/80 | 10/80 | 0/20 | 0/60 |
| hires | `bc_cbf_recovery` | 52/80 = 65.0% [54.1–74.5] | 52/60 = 86.7% [75.8–93.1] | 0/80 | 8/80 | 20/20 | 0/60 |
| hires | `qp_supervisor_direct` | 44/80 = 55.0% [44.1–65.4] | 44/60 = 73.3% [61.0–82.9] | 0/80 | 8/80 | 20/20 | 4/60 |
| hires | `reactive_admittance` | 43/80 = 53.8% [42.9–64.3] | 43/60 = 71.7% [59.2–81.5] | 0/80 | 8/80 | 0/20 | 0/60 |
| hires | `simple_backoff_stop` | 43/80 = 53.8% [42.9–64.3] | 43/60 = 71.7% [59.2–81.5] | 0/80 | 8/80 | 20/20 | 8/60 |
| hires | `cbf_no_recovery` | 29/80 = 36.2% [26.6–47.2] | 29/60 = 48.3% [36.2–60.7] | 10/80 | 11/80 | 0/20 | 0/60 |
| hires | **`sensorless_cbf_recovery`** | **52/80 = 65.0% [54.1–74.5]** | 52/60 = 86.7% [75.8–93.1] | 0/80 | 8/80 | 20/20 | 0/60 |
| hires | `dv5_wrist_ft_cbf` | 52/80 = 65.0% [54.1–74.5] | 52/60 = 86.7% [75.8–93.1] | 0/80 | 8/80 | 20/20 | 0/60 |
| pooled | **`sensorless_cbf_recovery`** | **154/240 = 64.2% [57.9–70.0]** | 154/180 = 85.6% [79.7–89.9] | 0/240 | 25/240 | 60/60 | 0/180 |
| pooled | `bc_cbf_recovery` | 153/240 = 63.8% [57.5–69.6] | 153/180 = 85.0% [79.1–89.5] | 0/240 | 25/240 | 60/60 | 0/180 |
| pooled | `simple_backoff_stop` | 124/240 = 51.7% [45.4–57.9] | 124/180 = 68.9% [61.8–75.2] | 0/240 | 26/240 | 60/60 | 28/180 |
| pooled | `qp_supervisor_direct` | 126/240 = 52.5% [46.2–58.7] | 126/180 = 70.0% [62.9–76.2] | 0/240 | 25/240 | 60/60 | 19/180 |

Tier-2 true positives use the 40 fast and 20 hires episodes that require a stop (`prolonged_blackout` and `catastrophic_slip`). False positives use the other 120 fast and 60 hires episodes.
Every false positive from `qp_supervisor_direct` (15 fast, 4 hires) and `simple_backoff_stop` (20 fast, 8 hires) happened on `wet_slip`: these controllers stopped instead of regrasping.

### Comparator regrasp

In v4, `qp_supervisor_direct` and `simple_backoff_stop` did not use the staged regrasp. In `bench/integration.py` at `v4.0-frozen`, `qp_supervisor_direct` is built with `staged_regrasp=False`, while `sensorless_cbf_recovery`, `bc_cbf_recovery` and `dv5_wrist_ft_cbf` use the default `staged_regrasp=True`. `simple_backoff_stop` and `reactive_admittance` use the old reactive regrasp: a 1.4 mm bite and no clearance.

The staged maneuver lets the flap recoil while the jaws stay clear by 5.5 mm, then takes a 2 mm deeper bite. The old direct regrasp returns to a 1.4 mm bite with no clearance.

On `wet_slip`, friction is μ ∈ [0.090, 0.105]. Pooled wet-slip recovery is 30/30 for `sensorless_cbf_recovery`, `bc_cbf_recovery` and `dv5_wrist_ft_cbf`, and 2/30 for `qp_supervisor_direct`, `reactive_admittance` and `simple_backoff_stop`.

The pooled completion difference is +12.50 points vs `simple_backoff_stop` (124/240, Holm-adjusted p = 6.1e-8) and +11.67 points vs `qp_supervisor_direct` (126/240, Holm-adjusted p = 3.7e-8). `bc_cbf_recovery`, which uses the same staged regrasp, ties `sensorless_cbf_recovery` (153/240 vs 154/240, p = 1.0).

This held-out comparison is therefore **staged recoil-clearance regrasp vs direct regrasp under low-friction slips (μ ∈ [0.090, 0.105])**. It does not show that sensorless estimation or the CBF alone produced the +12.50 point difference. FIG. 01 marks the direct-regrasp methods with *.

Since v4, [`control/recovery.py`](src/dvrk_tissue_recovery/control/recovery.py) holds one regrasp, one retry, one blackout timer and one latched stop for all five supervised methods, and each runs with `regrasp_mode="staged"` or `"direct"`. The current code therefore does not reproduce the v4 slip results of `qp_supervisor_direct` and `simple_backoff_stop`. The timer is now 0.90 s, chosen on v5 development seeds. Use the tag for v4. With a matched mode, `qp_supervisor_direct` and `sensorless_cbf_recovery` are the same controller.

### Physical slip recovery

A physical slip is `extra.actual_slip_occurred`. On this split it matched the detected `slip_occurred` flag on every episode.
Every `wet_slip` trial (20 fast, 10 hires) and every `catastrophic_slip` trial (20 fast, 10 hires) produced a physical slip for every method.
Recovery means `extra.slip_recovered`, a safe completion after the slip. The report's `actual_slip_recovery` pools wet and catastrophic slips, and catastrophic slips were recovered by no method (0/30 pooled).

| Method | Wet slip, fast | Wet slip, hires | Wet slip, pooled [95% CI] | All physical slips, pooled |
|---|---:|---:|---:|---:|
| `unconstrained_bc` | 0/20 | 0/10 | 0/30 [0.0–11.4] | 0/60 |
| `raw_bc_cbf` | 0/20 | 0/10 | 0/30 [0.0–11.4] | 0/60 |
| `bc_cbf_recovery` | 20/20 | 10/10 | 30/30 [88.6–100.0] | 30/60 |
| `qp_supervisor_direct` | 0/20 | 2/10 | 2/30 [1.8–21.3] | 2/60 |
| `reactive_admittance` | 0/20 | 2/10 | 2/30 [1.8–21.3] | 2/60 |
| `simple_backoff_stop` | 0/20 | 2/10 | 2/30 [1.8–21.3] | 2/60 |
| `cbf_no_recovery` | 0/20 | 0/10 | 0/30 [0.0–11.4] | 0/60 |
| **`sensorless_cbf_recovery`** | **20/20** | **10/10** | **30/30 [88.6–100.0]** | 30/60 |
| `dv5_wrist_ft_cbf` | 20/20 | 10/10 | 30/30 [88.6–100.0] | 30/60 |

On catastrophic slips, `sensorless_cbf_recovery`, `bc_cbf_recovery`, `qp_supervisor_direct`, `simple_backoff_stop` and `dv5_wrist_ft_cbf` latched a protective stop in 30/30 pooled trials. The other four methods stopped in 0/30.

### Blackouts across the 0.70 s timer

Durations come from `extra.blackout_duration_s` on `transient_occlusion` and `prolonged_blackout` trials.
The held-out hires draw contained no prolonged blackout between 0.70 s and 0.90 s, so that bin is empty for hires.

| Method | Mesh | <0.55 s: completed, stopped | 0.55–0.70 s: completed, stopped | 0.70–0.90 s: stopped | >0.90 s: stopped |
|---|---|---:|---:|---:|---:|
| `sensorless_cbf_recovery` | fast | 12/12, 0/12 | 8/8, 0/8 | 5/5 | 15/15 |
| `sensorless_cbf_recovery` | hires | 6/6, 0/6 | 4/4, 0/4 | 0 trials | 10/10 |
| `simple_backoff_stop` | fast | 12/12, 0/12 | 8/8, 0/8 | 5/5 | 15/15 |
| `simple_backoff_stop` | hires | 6/6, 0/6 | 4/4, 0/4 | 0 trials | 10/10 |
| `bc_cbf_recovery` | fast | 11/12, 0/12 | 8/8, 0/8 | 5/5 | 15/15 |
| `bc_cbf_recovery` | hires | 6/6, 0/6 | 4/4, 0/4 | 0 trials | 10/10 |
| `qp_supervisor_direct` | fast | 12/12, 0/12 | 8/8, 0/8 | 5/5 | 15/15 |
| `qp_supervisor_direct` | hires | 6/6, 0/6 | 4/4, 0/4 | 0 trials | 10/10 |
| `reactive_admittance` | fast | 12/12, 0/12 | 8/8, 0/8 | 0/5 | 0/15 |
| `reactive_admittance` | hires | 6/6, 0/6 | 4/4, 0/4 | 0 trials | 0/10 |

Pooled, `sensorless_cbf_recovery` completed 18/18 occlusions under 0.55 s and 12/12 between 0.55 s and 0.70 s with no stop, and stopped in 5/5 trials from 0.70 s to 0.90 s and 25/25 trials over 0.90 s.
`simple_backoff_stop` matched it in every bin. The blackout timer therefore does not separate the sensorless controller from the fair stop baseline. The difference between them comes from slip recovery and from false stops on wet slips.

### Paired comparisons

Each cell is **raw p / Holm-adjusted p** from the exact two-sided McNemar test, paired by scenario and seed.
Holm adjustment covers the eight comparisons against `sensorless_cbf_recovery` separately per endpoint and per mesh or pooled set.
The slip endpoint is the report's `actual_slip_recovery`, conditioned on a physical slip in both arms, so its n counts wet plus catastrophic slips.

| Comparator | Completion, fast (n=160) | Completion, hires (n=80) | Completion, pooled (n=240) | Slip recovery, fast (n=40) | Slip recovery, hires (n=20) | Slip recovery, pooled (n=60) |
|---|---:|---:|---:|---:|---:|---:|
| `unconstrained_bc` | 1.3e-12 / 1.1e-11 | 6.0e-8 / 4.8e-7 | 6.1e-20 / 4.9e-19 | 1.9e-6 / 1.5e-5 | 0.0020 / 0.016 | 1.9e-9 / 1.5e-8 |
| `raw_bc_cbf` | 1.0e-11 / 6.0e-11 | 4.8e-7 / 2.9e-6 | 3.6e-18 / 2.1e-17 | 1.9e-6 / 1.5e-5 | 0.0020 / 0.016 | 1.9e-9 / 1.5e-8 |
| `bc_cbf_recovery` | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 |
| `qp_supervisor_direct` | 1.9e-6 / 9.5e-6 | 0.0078 / 0.023 | 7.5e-9 / 3.7e-8 | 1.9e-6 / 1.5e-5 | 0.0078 / 0.039 | 7.5e-9 / 3.7e-8 |
| `reactive_admittance` | 5.7e-6 / 2.3e-5 | 0.0039 / 0.020 | 1.5e-8 / 6.1e-8 | 1.9e-6 / 1.5e-5 | 0.0078 / 0.039 | 7.5e-9 / 3.7e-8 |
| `simple_backoff_stop` | 5.7e-6 / 2.3e-5 | 0.0039 / 0.020 | 1.5e-8 / 6.1e-8 | 1.9e-6 / 1.5e-5 | 0.0078 / 0.039 | 7.5e-9 / 3.7e-8 |
| `cbf_no_recovery` | 5.1e-12 / 3.6e-11 | 2.4e-7 / 1.7e-6 | 9.2e-19 / 6.5e-18 | 1.9e-6 / 1.5e-5 | 0.0020 / 0.016 | 1.9e-9 / 1.5e-8 |
| `dv5_wrist_ft_cbf` | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 |

Effect sizes, `sensorless_cbf_recovery` minus comparator, pooled completion: +28.75 points vs `unconstrained_bc`, +26.25 vs `raw_bc_cbf`, +27.08 vs `cbf_no_recovery`, +12.50 vs `reactive_admittance`, +12.50 vs `simple_backoff_stop`, +11.67 vs `qp_supervisor_direct`, +0.42 vs `bc_cbf_recovery` and -0.42 vs `dv5_wrist_ft_cbf`.
Pooled slip recovery: +50.00 points vs the three BC-style baselines without the supervisor and `cbf_no_recovery`, and +46.67 vs `qp_supervisor_direct`, `reactive_admittance` and `simple_backoff_stop`.

Restricted to wet-slip trials only, an exact McNemar test computed from the raw episodes gives the same discordant structure: vs `simple_backoff_stop`, 20/0 discordant pairs on fast (p = 1.9e-6), 8/0 on hires (p = 0.0078) and 28/0 pooled (p = 7.5e-9). This restricted test is not Holm-adjusted.

### Force estimation and tissue loading

Means across episodes. The adaptive RMSE is the active estimator, including the simulated wrist force/torque oracle for `dv5_wrist_ft_cbf`.

| Mesh | Method | Adaptive RMSE (N) | Nominal RMSE (N) | Peak traction (N) | FTP (N·s) |
|---|---|---:|---:|---:|---:|
| fast | `unconstrained_bc` | 0.309 | 0.582 | 2.705 | 4.550 |
| fast | `raw_bc_cbf` | 0.282 | 0.566 | 2.310 | 3.859 |
| fast | `bc_cbf_recovery` | 0.269 | 0.563 | 1.237 | 2.113 |
| fast | `qp_supervisor_direct` | 0.260 | 0.553 | 1.240 | 2.022 |
| fast | `reactive_admittance` | 0.256 | 0.558 | 1.267 | 2.269 |
| fast | `simple_backoff_stop` | 0.248 | 0.546 | 1.267 | 2.108 |
| fast | `cbf_no_recovery` | 0.272 | 0.559 | 1.998 | 3.198 |
| fast | **`sensorless_cbf_recovery`** | 0.269 | 0.564 | 1.240 | 2.129 |
| fast | `dv5_wrist_ft_cbf` | 0.010 | 0.929* | 1.240 | 2.164 |
| hires | `unconstrained_bc` | 0.282 | 0.560 | 2.633 | 4.512 |
| hires | `raw_bc_cbf` | 0.273 | 0.553 | 2.241 | 3.813 |
| hires | `bc_cbf_recovery` | 0.263 | 0.553 | 1.184 | 2.065 |
| hires | `qp_supervisor_direct` | 0.254 | 0.545 | 1.188 | 2.003 |
| hires | `reactive_admittance` | 0.243 | 0.549 | 1.214 | 2.257 |
| hires | `simple_backoff_stop` | 0.237 | 0.540 | 1.214 | 2.105 |
| hires | `cbf_no_recovery` | 0.259 | 0.549 | 1.897 | 3.114 |
| hires | **`sensorless_cbf_recovery`** | 0.264 | 0.553 | 1.188 | 2.076 |
| hires | `dv5_wrist_ft_cbf` | 0.010 | 0.897* | 1.190 | 2.104 |

\* The oracle bypasses the motor observer, so its nominal field is the error of a constant zero prediction.

On the paired perception subset, RGB only had lower force RMSE than sensorless fusion (0.04 N vs 0.28 N fast, n=16; 0.02 N vs 0.23 N hires, n=8), but completed only 4/16 fast and 0/8 hires trials, against 10/16 and 5/8 for fusion. Motor only completed 8/16 and 4/8.

RGB only skips the RLS stiffness updates and multiplies the visible stretch by the fixed 155 N/m prior, which matches the nominal flap. That is why its force RMSE is lower (0.04 N fast, 0.02 N hires) while it is not a better controller: it completed 4/16 fast and 0/8 hires trials, and on hires its peak traction was 0.080 N. On vision dropout, RGB only reports 0 N.

![Overall completion with Wilson intervals, tissue loads, Tier-2 stop rates and force errors on the v4 held-out test split](demo/benchmark_summary.png)

## What breaks / Limitations

- **The neural network adds nothing measurable.** `bc_cbf_recovery` swaps the scripted reference for the BC policy under the same supervisor and ties `sensorless_cbf_recovery` on slip recovery (30/30 wet slips each) and on completion (153/240 vs 154/240 pooled, p = 1.0). The gains come from the deterministic supervisor and recovery, not from learned actions.
- **The wrist force/torque oracle is not beaten.** `dv5_wrist_ft_cbf` completed 155/240 pooled trials vs 154/240 (p = 1.0) with the same slip recovery.
- **Vessel registration fails outside the margin.** With vessel shifts beyond the fixed margin, `sensorless_cbf_recovery` entered the no-go zone in 17/20 fast and 8/10 hires trials (25/30 pooled).
- **Catastrophic slips are never recovered.** All methods recovered 0/30. The sensorless controller's contribution there is the protective stop (30/30).
- **Blackout handling is not better than a simple timer.** `simple_backoff_stop` matched the sensorless controller in every blackout bin.
- **One nominal failure.** On fast seed 3112, `sensorless_cbf_recovery` and four other methods ended without a terminal hold and without a yield, no-go or stop.
- **Force estimation remains imperfect.** Sensorless fusion RMSE was 0.269 N fast and 0.264 N hires, against 0.010 N for the oracle.
- **The slip comparison is not matched on the regrasp.** `qp_supervisor_direct` and `simple_backoff_stop` used the old direct regrasp, while `sensorless_cbf_recovery` used the staged recoil-clearance regrasp. The wet-slip gap (30/30 vs 2/30) is a comparison of those two regrasps under μ ∈ [0.090, 0.105].
- **The nominal friction model is shared.** The observer in `perception/observer.py` uses the same nominal seal-drag curve template as the plant in `sim/disturbance.py`. The plant randomizes the scale of that curve, but the functional form is shared. This is not an independent friction model.
- **There is no v4 video.** The only clip is an [archived v3 demonstration](#archived-v3-demonstration-clip).
- **The study is simulation only.** There is no hardware validation or JHU endorsement, and no clinical or regulatory claim is made.

## v4.0 Stage 1 · development only

The [dev results](results/benchmark_results_dev.json) cover 80 fast seeds (1000–1079) and 24 hires seeds (5000–5023). Calibration used these same seeds, so the dev comparisons are exploratory.
The dev report records commit `b061ef3` with a dirty tree, so it is not a frozen result.

## Archived v3.0 results

The v3.0 held-out report is no longer at `results/benchmark_results_test.json`, which now holds the v4 run.
It remains in git history: `git show b7ad8ed:results/benchmark_results_test.json`.
The v3 protocol used seven methods, fast seeds 2000–2159 and hires seeds 6000–6079, from tag `v3.0-frozen`.

## Controller

1. The [task reference](src/dvrk_tissue_recovery/bench/harness.py) commands a pinch and requests a pull once contact is detected.
2. The [estimator](src/dvrk_tissue_recovery/perception/estimator.py) combines motor effort and visible flap motion. Only the oracle receives a simulated force sensor signal.
3. The [shield](src/dvrk_tissue_recovery/control/strip.py) adjusts the pull and applies a control barrier function quadratic program (CBF-QP) to limit force, strain and motion toward the vessel.
4. The [supervisor](src/dvrk_tissue_recovery/control/safety_fsm.py) can unload or regrip locally. A Tier-2 stop locks out automatic restart.

The [evaluator](src/dvrk_tissue_recovery/sim/evaluator.py) checks contact and tissue state at 2,000 Hz.
Completion requires a stable grasp for the final 250 ms with at least 5.00 mm extension, traction at or below 3.50 N and an unobstructed view.
A slip requires a fresh hold. A yield violation, vessel intrusion or protective stop disqualifies the episode.

## Archived v3 demonstration clip

**This clip is not evidence for v4 or v5.** It was recorded with the v3 controller, on illustrative trials outside every test split. The slip was set to μ = 0.14, outside the v4 range. The on-screen label "RASE" is an old name for the two safety tiers.

[![Archived v3 clip: two sensorless trials with camera views and traction traces](demo/demo_preview.png)](demo/dvrk_tissue_recovery_demo.mp4)

[Watch the archived v3 MP4](demo/dvrk_tissue_recovery_demo.mp4)

## Run locally

Use Python 3.12 with FFmpeg, ffprobe and a headless OpenGL backend. On Ubuntu, install `ffmpeg libegl1 libgl1-mesa-dri libosmesa6 fonts-dejavu-core`.
Use `MUJOCO_GL=osmesa` if EGL is unavailable.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' 'mujoco==4.2.0' 'numpy==2.5.5' 'scipy==1.18.1'
export MUJOCO_GL=egl
pytest
dvrk-demo --output .work/demo.mp4
python -m dvrk_tissue_recovery.bench.figures --input results/benchmark_results_test.json --output demo/benchmark_summary.png
```

### Reproduce the held-out test

```bash
git worktree add --detach .work/frozen-v4 v4.0-frozen
PYTHONPATH="$PWD/.work/frozen-v4/src" python -m dvrk_tissue_recovery.bench.sweep --split test --workers 8 --checkpoint .work/v4_test.ckpt --output .work/repro_test_v4.json
```

A reproduction is a separate run. Keep it out of `results/` so the single-shot report stays unchanged.

[MIT license](LICENSE) · [Third-party notices](NOTICE) · [Mesh provenance](src/dvrk_tissue_recovery/assets/meshes.json)
