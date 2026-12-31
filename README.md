# dVRK tissue recovery

In a MuJoCo simulation, a Classic dVRK PSM pulls back an elasto-plastic tissue flap beside a vessel, and has to finish the pull through slips, camera blackouts and a displaced vessel without entering the no-go zone around that vessel. On held-out seeds, locating the vessel online in the endoscope's RGB image cut no-go entries from **39/106 to 0/106** when a 3D shift, drawn continuously from 0–2.05 mm, had put the vessel outside the planned margin (**-36.8 points, 95% CI [-46.3, -27.5], Holm p = 1.5e-11**), and it cost no measurable completion (+0.6 points [-2.0, +3.5] on the 160 pairs without such a shift).

**The other three hypotheses came out null.** All arms ran on a plant whose Stribeck/LuGre friction differs from the friction model in the observer. In H1 and H4 both arms had the same regrasp, and in H3 only the choice of regrasp differed:

- **H1:** the sensorless controller did not beat a simple backoff (165/180 vs 165/180).
- **H3:** the closed-loop recovery selector did not beat the fixed regrasp (148/166 vs 148/166).
- **H4:** the behavior-cloning (BC) policy did not beat the scripted reference (167/180 vs 165/180).

**The +12.5 point gain reported for v4 was the staged regrasp doing the work, not sensing or learning.** Both v4 arms already received the same force estimate, and neither used the learned policy. With the staged regrasp in both arms, the gain is gone: the H1 difference is +0.0 points, 95% CI [-4.0, +4.0]. v5 did not test the staged regrasp against a direct one.

This project is simulation only. Nothing here was run on a robot or on tissue.

![Four panels from the frozen v5 run: no-go entries for four registration modes, three null hypotheses, stress families, and the six pre-registered pass bars with and without the exposed seeds](demo/v5_summary.png)

## v5.0 held-out results

The [report](results/benchmark_results_v5_test.json) comes from one run of the tag `v5.0-frozen` (`7f2f5a5`) with `git_dirty: false`: 1,874 episodes, 0 failed, 0 resumed. The seeds are 8000–8119 on the fast mesh and 9000–9059 on the high-resolution (hires) mesh. Questions, tests and pass bars were fixed in the [pre-registration](docs/PREREGISTRATION_v5.md). It was amended before the tag, in part after development results had been seen, and its section 10 lists each change.

### Pass bars: 5 pass, 1 fails

**Bar 1 is missed.** The sensorless controller has no demonstrated advantage over a simple backoff with the same regrasp.

| # | Bar | Threshold | Observed [95% CI] | Status |
|---|---|---|---|:-:|
| 1 | H1 | Holm p < 0.05 in favor of `sensorless_cbf_recovery` | +0.0 points [-4.0, +4.0], n = 180, Holm p = 1.0 | **FAIL** |
| 2 | H2, rate | `rgb_online` enters in at most 30.0% of out-of-margin trials, over all directions and within 60° of the pull path | 0/106 = 0.0% [0.0, 3.5] and 0/32 = 0.0% [0.0, 10.7] | PASS |
| 3 | H2, change | 95% interval below zero and Holm p < 0.05 | -36.8 points [-46.3, -27.5], n = 106, Holm p = 1.5e-11 | PASS |
| 4 | Completion cost | `rgb_online` completes at most 5.0 points less than `v4_fixed` | +0.6 points [-2.0, +3.5], n = 160 | PASS |
| 5 | False stops | Tier-2 stops in at most 5.0% of recoverable trials, for each arm | `v4_fixed` 0/180 and `rgb_online` 0/180, both 0.0% [0.0, 2.1] | PASS |
| 6 | Plastic yield | none in the main scenarios, and in each OOD family no more than `simple_backoff_stop` | `v4_fixed` 0/380 and `rgb_online` 0/324 episodes, both [0.0, 2.0] as % of the 180 seeds (exact bound). Worst OOD family: 3/30 vs 3/30, both 10.0% [3.5, 25.6] | PASS |

In bars 5 and 6, both arms are `sensorless_cbf_recovery`. OOD means out of distribution.

### Primary tests

Each test is a two-sided exact McNemar test on paired seeds, with Holm correction over the four hypotheses. Proportions have Wilson intervals and differences have Newcombe paired intervals, all at 95%.

| Test and endpoint | Pairs | Arm A | Arm B | Only A / only B | A minus B, points [95% CI] | McNemar p | Holm p | Result |
|---|---:|---|---|:-:|---:|---:|---:|:-:|
| **H1**, completed | 180 | `sensorless_cbf_recovery` 165/180 = 91.7% [86.7, 94.9] | `simple_backoff_stop` 165/180 = 91.7% [86.7, 94.9] | 5 / 5 | +0.0 [-4.0, +4.0] | 1.0 | 1.0 | null |
| **H2**, out-of-margin no-go entry | 106 | `rgb_online` 0/106 = 0.0% [0.0, 3.5] | `v4_fixed` 39/106 = 36.8% [28.2, 46.3] | 0 / 39 | -36.8 [-46.3, -27.5] | 3.6e-12 | 1.5e-11 | **supported** |
| **H3**, slip recovered | 166 | recovery selector 148/166 = 89.2% [83.5, 93.0] | fixed staged regrasp 148/166 = 89.2% [83.5, 93.0] | 0 / 0 | +0.0 [-2.1, +2.1] | 1.0 | 1.0 | null |
| **H4**, completed | 180 | `bc_cbf_recovery` 167/180 = 92.8% [88.0, 95.7] | `sensorless_cbf_recovery` 165/180 = 91.7% [86.7, 94.9] | 2 / 0 | +1.1 [-1.3, +3.8] | 0.50 | 1.0 | null |

H2 counts the 106 of 180 vessel-shift trials in which the vessel was displaced by more than 0.50 mm across its axis. The displacement is there from the start of the trial and does not change. H3 counts the 166 of 180 wet-slip trials in which the tissue slipped in both arms. As the pre-registration requires after this result, BC is not part of any claim.

<details>
<summary>Results by mesh, odds ratios, supporting analyses and forces</summary>

| Test | Set | Pairs | A | B | Only A / only B | Difference, points [95% CI] | p | Matched odds ratio [95% CI] |
|---|---|---:|---:|---:|:-:|---:|---:|---:|
| H1 | all | 180 | 165/180 | 165/180 | 5 / 5 | +0.0 [-4.0, +4.0] | 1.0 | 1 [0.23, 4.3] |
| H1 | fast | 120 | 107/120 | 107/120 | 4 / 4 | +0.0 [-5.4, +5.4] | 1.0 | 1 [0.19, 5.4] |
| H1 | hires | 60 | 58/60 | 58/60 | 1 / 1 | +0.0 [-7.9, +7.9] | 1.0 | 1 [0.013, 78] |
| H1 | without `blackout` | 154 | 139/154 | 139/154 | 5 / 5 | +0.0 [-4.6, +4.6] | 1.0 | 1 [0.23, 4.3] |
| H2 | all | 106 | 0/106 | 39/106 | 0 / 39 | -36.8 [-46.3, -27.5] | 3.6e-12 | 0 [0, 0.099] |
| H2 | fast | 70 | 0/70 | 28/70 | 0 / 28 | -40.0 [-51.7, -28.1] | 7.5e-9 | 0 [0, 0.14] |
| H2 | hires | 36 | 0/36 | 11/36 | 0 / 11 | -30.6 [-46.9, -14.7] | 9.8e-4 | 0 [0, 0.4] |
| H2 | within 60° of the pull path | 32 | 0/32 | 26/32 | 0 / 26 | -81.2 [-91.1, -61.5] | 3.0e-8 | 0 [0, 0.15] |
| H2 | 3D shift over 0.50 mm | 125 | 0/125 | 40/125 | 0 / 40 | -32.0 [-40.6, -23.9] | 1.8e-12 | 0 [0, 0.097] |
| H2 | inside the margin | 74 | 0/74 | 1/74 | 0 / 1 | -1.4 [-7.3, +3.7] | 1.0 | 0 [0, 39] |
| H3 | all | 166 | 148/166 | 148/166 | 0 / 0 | +0.0 [-2.1, +2.1] | 1.0 | undefined |
| H3 | fast | 114 | 98/114 | 98/114 | 0 / 0 | +0.0 [-2.9, +2.9] | 1.0 | undefined |
| H3 | hires | 52 | 50/52 | 50/52 | 0 / 0 | +0.0 [-7.3, +7.3] | 1.0 | undefined |
| H3 | completion, all wet-slip trials | 180 | 162/180 | 162/180 | 0 / 0 | +0.0 [-2.0, +2.0] | 1.0 | undefined |
| H4 | all | 180 | 167/180 | 165/180 | 2 / 0 | +1.1 [-1.3, +3.8] | 0.50 | inf [0.19, inf] |
| H4 | fast | 120 | 109/120 | 107/120 | 2 / 0 | +1.7 [-1.8, +5.6] | 0.50 | inf [0.19, inf] |
| H4 | hires | 60 | 58/60 | 58/60 | 0 / 0 | +0.0 [-6.4, +6.4] | 1.0 | undefined |

These p-values are not adjusted.

Forces are means of A and B, then the paired difference with a 95% bootstrap interval. They are descriptive.

| Test | Pairs | Peak traction (N) | Force-time product (N·s) | Force estimate RMSE (N) |
|---|---:|---:|---:|---:|
| H1 | 180 | 1.219 vs 1.251, -0.032 [-0.033, -0.031] | 2.499 vs 2.582, -0.083 [-0.115, -0.049] | 0.381 vs 0.392, -0.010 [-0.020, +0.000] |
| H2 | 106 | 1.172 vs 1.223, -0.051 [-0.088, -0.018] | 2.627 vs 2.819, -0.192 [-0.279, -0.113] | 0.390 vs 0.394, -0.004 [-0.016, +0.007] |
| H3 | 180 | 1.222 vs 1.222, +0.000 [+0.000, +0.000] | 1.680 vs 1.618, +0.062 [+0.055, +0.069] | 0.330 vs 0.325, +0.005 [+0.001, +0.008] |
| H4 | 180 | 1.219 vs 1.219, +0.000 [-0.002, +0.001] | 2.481 vs 2.499, -0.018 [-0.037, -0.001] | 0.380 vs 0.381, -0.002 [-0.007, +0.002] |

Where a stop was required, `sensorless_cbf_recovery` stopped in 14/14 long blackouts and 30/30 catastrophic slips. The blackout label uses the controller's own 0.90 s timer, so the first figure shows agreement with a timer, not detection.

</details>

### What the nulls do and do not show

- **They do not show that the arms are equal.** The H1 interval leaves room for a difference of up to 4.0 points either way. With 180 pairs, the plan had 80% power only for differences of about 7.7 points, assuming that 1% of pairs favor the other arm.
- **H1 is not a test of sensing.** Both arms receive the same fused force estimate, so H1 compares how two controllers use it.
- **v5 did not rerun the direct regrasp.** That the regrasp did the work follows from two results. In v4, arms with the staged regrasp recovered 30/30 wet slips and arms with a direct one 2/30. In v5, with the staged regrasp in both arms, the advantage is gone.

## Seeds 8000–8002 were exposed before the freeze

An old helper, `calibrate_rewind`, was hard-coded to `range(8000, 8003)`. The v2.x sweeps called it to set a threshold for a baseline that has since been retired, and so ran fault-free episodes of the v2 plant on three seeds that v5 later reserved for its held-out test. No v5 method uses its output. The helper moved to seeds 100–102 in Step 2 of v5 (`23983b1`), before any v5 episode was run.

The pre-registration kept the three seeds and required every primary test and pass bar to be repeated without them. If a verdict had changed, the result without them would have been the one claimed. **No conclusion and no pass bar changes.**

| Test | Pairs | A vs B | Only A / only B | Difference, points [95% CI] | McNemar p | Holm p | Result | Changed |
|---|---:|---:|:-:|---:|---:|---:|:-:|:-:|
| **H1** | 177 | 163/177 vs 162/177 | 5 / 4 | +0.6 [-3.3, +4.5] | 1.0 | 1.0 | null | no |
| **H2** | 105 | 0/105 vs 39/105 | 0 / 39 | -37.1 [-46.7, -27.8] | 3.6e-12 | 1.5e-11 | supported | no |
| **H3** | 163 | 146/163 vs 146/163 | 0 / 0 | +0.0 [-2.2, +2.2] | 1.0 | 1.0 | null | no |
| **H4** | 177 | 164/177 vs 163/177 | 1 / 0 | +0.6 [-1.7, +3.0] | 1.0 | 1.0 | null | no |

| # | Bar | All 180 seeds | 177 seeds, without 8000–8002 | Status | Changed |
|---|---|---:|---:|:-:|:-:|
| 1 | H1 | +0.0 [-4.0, +4.0], Holm p = 1.0 | +0.6 [-3.3, +4.5], Holm p = 1.0 | **FAIL** | no |
| 2 | H2, rate | 0/106 and 0/32 | 0/105 and 0/32 | PASS | no |
| 3 | H2, change | -36.8 [-46.3, -27.5], Holm p = 1.5e-11 | -37.1 [-46.7, -27.8], Holm p = 1.5e-11 | PASS | no |
| 4 | Completion cost | +0.6 [-2.0, +3.5], n = 160 | +0.6 [-2.0, +3.6], n = 157 | PASS | no |
| 5 | False stops | 0/180 and 0/180, both 0.0% [0.0, 2.1] | 0/177 and 0/177, both 0.0% [0.0, 2.1] | PASS | no |
| 6 | Plastic yield | 0/380 and 0/324, both [0.0, 2.0] as % of seeds. Worst OOD family 3/30 vs 3/30, both [3.5, 25.6] | 0/368 and 0/318, both [0.0, 2.1] as % of seeds. Worst OOD family 2/27 vs 2/27, both [2.1, 23.4] | PASS | no |

## Ablations

These cells are secondary. Most have 30 pairs, where only differences of about 34 points reach 80% power. They cannot rescue a failed primary test.

### Vessel registration

All four modes run the same controller. They differ in where it believes the vessel is and in how much distance it keeps.

| Mode | Pose and reserve | Out-of-margin entries [95% CI] | Completed, all shifts [95% CI] |
|---|---|---:|---:|
| `v4_fixed` | planned pose, 0.50 mm | 39/106 = 36.8% [28.2, 46.3] | 140/180 = 77.8% [71.2, 83.2] |
| `always_wide_margin` | planned pose, 2.50 mm | 0/21 = 0.0% [0.0, 15.5] | 0/30 = 0.0% [0.0, 11.4] |
| **`rgb_online`** | pose estimated from RGB pixels, 0.50 mm plus two standard deviations, up to 2.00 mm | **0/106 = 0.0% [0.0, 3.5]** | **170/180 = 94.4% [90.1, 97.0]** |
| `oracle_pose` | true pose from the simulator, 0.50 mm | 0/21 = 0.0% [0.0, 15.5] | 28/30 = 93.3% [78.7, 98.2] |

`always_wide_margin` and `oracle_pose` ran only on 30 of the seeds (8000–8019 and 9000–9009). On those same seeds, `rgb_online` completed 28/30 and `v4_fixed` 21/30.

- **A wide margin alone is no solution.** It never enters the zone because it never finishes the task. On the 9 pairs inside the margin, `rgb_online` completed 9 and `always_wide_margin` 0 (p = 0.0039, Holm p = 0.012). On all 30 shared pairs it was 28/30 vs 0/30, +93.3 points [+74.8, +98.2], unadjusted p = 7.5e-9.
- **`rgb_online` cannot be told apart from the oracle here.** Both entered in 0 of the same 21 out-of-margin trials, which is a small sample.

### Stress families

`sensorless_cbf_recovery` against `simple_backoff_stop`, 30 pairs per family. The controllers were not developed on `creep_stick_slip`, `partial_bite_loss` or `slip_during_occlusion`. `wet_friction_sweep` and `material_ood` use wider ranges that still contain the development range, and `alt_seal_curve` repeats the friction faults on a different seal curve.

| Family | Slipped, sensorless / backoff | Completed, sensorless | Completed, backoff | Only A / only B | Difference, points [95% CI] | p | Holm p | Plastic yield |
|---|:-:|---:|---:|:-:|---:|---:|---:|---:|
| `wet_friction_sweep` | 17 / 17 | 29/30 = 96.7% | 30/30 = 100.0% | 0 / 1 | -3.3 [-16.7, +8.3] | 1.0 | 1.0 | 0/30 vs 0/30 |
| `material_ood` | 0 / 0 | 27/30 = 90.0% | 27/30 = 90.0% | 0 / 0 | +0.0 [-11.0, +11.0] | 1.0 | 1.0 | **3/30 vs 3/30** |
| `creep_stick_slip` | 30 / 30 | 30/30 = 100.0% | 30/30 = 100.0% | 0 / 0 | +0.0 [-11.4, +11.4] | 1.0 | 1.0 | 0/30 vs 0/30 |
| `partial_bite_loss` | 27 / 27 | 27/30 = 90.0% | 26/30 = 86.7% | 2 / 1 | +3.3 [-11.4, +18.6] | 1.0 | 1.0 | 0/30 vs 0/30 |
| `slip_during_occlusion` | 27 / 30 | 21/30 = 70.0% | 0/30 = 0.0% | 21 / 0 | +70.0 [+48.8, +83.3] | 9.5e-7 | 5.7e-6 | 0/30 vs 0/30 |
| `alt_seal_curve` | 17 / 17 | 29/30 = 96.7% | 30/30 = 100.0% | 0 / 1 | -3.3 [-16.7, +8.3] | 1.0 | 1.0 | 0/30 vs 0/30 |

**Friction bins.** The pre-registration asks for the sweep in bins split at μ = 0.090 and 0.140. The report does not contain them, so we computed them from its saved episodes. They are the same on both seal curves. Below 0.090 both arms completed 7/7. From 0.090 to 0.140 the sensorless controller completed 9/10 and the backoff 10/10. Above 0.140 nothing slipped, and both completed 13/13.

**Slip during occlusion.** `slip_during_occlusion` is the one clear difference, and it does not overturn the H1 null. In all 30 of these trials the tissue slipped under the backoff controller, the shared estimator never reported a slip, and no regrasp was started. The pre-registration warned that this estimator can miss a bite lost in the dark. Under the sensorless controller the tissue slipped in 27 of 30. It regrasped in 23 trials, recovered 18 of the 27 slips and completed 3 trials that had no slip. We have not isolated why the two differ.

### Observer calibration and seal model

- **Mismatched observer.** Refitting the friction constants from free-space motion made no difference to completion: 25/30 with the refitted constants and 25/30 with the wrong v4 ones, 0 / 0 discordant, +0.0 points [-9.8, +9.8], p = 1.0. Neither arm caused a plastic yield.
- **Different seal curve.** With the observer calibrated on the nominal seal, `sensorless_cbf_recovery` completed 29/30 on either seal curve, +0.0 points [-12.3, +12.3], p = 1.0.

## Failure modes

- **Missed slips near the top of the friction range.** In H3, both arms failed to recover the same 18 of 166 slips. In 16 of them no regrasp ever started, because the estimator did not report the slip. All 16 had μ between 0.132 and 0.139, in a range of 0.090 to 0.140.
- **The selector had little to select.** It chose `deeper_bite` 121 times and `retry` 29 times, and never `shift_site`, which it can choose only for a second regrasp. Friction in the simulator is uniform along the tissue edge, so a new site would probably not have helped anyway. That was not tested.
- **Episodes are too short for a second attempt.** An episode lasts 2.6 s and a regrasp takes about 1.34 s until the new hold is finished. Both H3 arms had a budget of two regrasps, and no episode used the second. H3 therefore tests only the first choice, not repeated selection.
- **Unfamiliar tissue can still be damaged.** In `material_ood`, 3/30 trials ended in plastic yield, on the same three seeds in both arms. All three had tissue about 1.4 times as stiff as nominal.
- **Only a fixed displacement was tested.** The vessel is shifted before the trial starts and then stays still. A vessel that moves during the pull, rotates or deforms was not tested.
- **Online registration does not always finish the task.** `rgb_online` left 10 of 180 shift trials incomplete, all of them out of margin and none with an entry. The oracle also failed the two of these that it ran.
- **The fixed margin can fail inside its own limit.** `v4_fixed` entered in 1 of 74 in-margin trials.
- **One false protective stop.** It occurred in `partial_bite_loss`, with the sensorless controller.
- **The mismatch is partial.** The plant and the observer still share some structure, and every friction range is an assumption, not a measurement from a dVRK.

## What v4 showed

In the v4 held-out run, `sensorless_cbf_recovery` completed 154/240 trials and `simple_backoff_stop` 124/240, a gap of 12.5 points (Holm p = 6.1e-8). Only the first had the staged regrasp, which waits with open jaws up to 5.5 mm from the original edge while the flap recoils, and then takes a 2 mm deeper bite. The backoff returned directly to a 1.4 mm bite.

v5 gives every arm the same [recovery module](src/dvrk_tissue_recovery/control/recovery.py), breaks the shared friction model and draws faults from continuous ranges. The scenario sets differ, so completion rates of v4 and v5 are not comparable. The [v4 report](results/benchmark_results_test.json) is unchanged. Its [figure](demo/benchmark_summary.png) was redrawn from that report in `191113f`, with one method renamed and one caption replaced. For the complete v4 tables and disclosures, run `git show v5.0-frozen:README.md`.

## How it works

1. The [task reference](src/dvrk_tissue_recovery/bench/harness.py) closes the jaw on the flap and requests a pull.
2. The [estimator](src/dvrk_tissue_recovery/perception/estimator.py) combines motor effort with the visible motion of the flap. The controller never sees a force sensor.
3. At run time, the vessel tracker behind `rgb_online` reads only the 192×144 endoscope image and the camera calibration. A test checks that it cannot reach the true shift. It fits a planned 3D model whose shape matches the simulated vessel exactly, and estimates a translation only.
4. A [control barrier function QP](src/dvrk_tissue_recovery/control/strip.py) limits force, strain and motion toward the vessel. The reserve widens as the tracked pose becomes less certain.
5. The shared [recovery module](src/dvrk_tissue_recovery/control/recovery.py) regrasps after a slip, and unloads and locks after a long blackout or a failed regrasp.

A trial counts as completed if the grasp is stable for the final 250 ms with at least 5.00 mm of extension, traction at or below 3.50 N and a clear view, and without a yield, a no-go entry or a protective stop.

## ROS 2 client and kinematics audit

[`dvrk_tissue_recovery.ros2`](docs/ROS2_CRTK.md) wraps the frozen controller in a thin client for the Collaborative Robotics Toolkit (CRTK) topics, and compares our arm with the official Classic PSM URDF.

- **Kinematics.** 113 of 123 parameters match [jhu-dvrk/dvrk_model](https://github.com/jhu-dvrk/dvrk_model). Over 2,000 random poses, the wrist position differs by at most 0.2 µm. Our model was converted from the same URDF, so this rules out conversion errors but says nothing about a physical arm.
- **Differences.** The 10 mismatches, among them the jaw drive, the closed jaw angle and the tool frame, are [documented](docs/ROS2_CRTK.md#comparison-with-the-official-urdf).
- **Not tested on ROS 2.** Neither ROS 2 nor the dVRK stack is installed on the development machine. The node was tested only with a stand-in for `rclpy` and an in-process loopback. We make no claim that it works with a real dVRK.

## Can this be checked on real data?

Not done yet. Public dVRK retraction recordings with joint efforts exist, but we have not replayed the force observer on them.

- **Hamlyn dVRK tissue retraction.** We inspected the schema of `Surgical/hamlyn/tissue_retraction` in [nvidia/PhysicalAI-Robotics-Open-H-Embodiment](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment/tree/main/Surgical/hamlyn/tissue_retraction). The release has 75 episodes, of which 2 are in the recovery split and 2 in the failure split. It holds joint positions, Cartesian poses, RGB and depth video, but no joint effort or motor current. The motor-current force observer cannot be replayed on it.
- **What a replay needs.** The dataset must include PSM joint efforts. Two UCSD phantom sets in the same repository record them at 30 Hz during dVRK retraction: [`surgical_learning_retraction_dataset3`](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment/tree/main/Surgical/ucsd/surgical_learning_retraction_dataset3) (598 episodes) and [`surgical_learning_retraction_failurecase`](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment/tree/main/Surgical/ucsd/surgical_learning_retraction_failurecase) (299 failed episodes, some with slippage). Their schema has no slip label per frame.
- **An alternative without tissue.** The Málaga dVRK dataset ([Zenodo 3932964](https://zenodo.org/records/3932964), [paper](https://arxiv.org/abs/2102.03643)) also records joint efforts, but its tasks are peg and wire exercises, not tissue, and we found no public slip labels.

We have not run any part of this project on any of these datasets.

## Prior art

We did not run any of these systems as a baseline.

- [SRT-H](https://arxiv.org/abs/2505.10251): hierarchical, language-conditioned imitation learning for long surgical steps, with corrections of the low-level policy, tested ex vivo.
- [ORBIT-Surgical](https://arxiv.org/abs/2404.16027): a GPU-parallel surgical simulation framework with 14 benchmark tasks and transfer to a physical dVRK.
- [Force estimation on the dVRK-Si](https://arxiv.org/abs/2405.07453) (Yang et al.): learned and baseline estimates of force from joint torque, compared on the dVRK Classic and the dVRK-Si.
- [SurRoL](https://arxiv.org/abs/2108.13035) (Xu et al., IROS 2021): a reinforcement learning platform for surgical robot tasks.

## Limits of the claims

Every result is from simulation. We make no clinical or regulatory claim, and none about hardware. JHU, LCSR and the dVRK project have not endorsed this work.

## Archived v3 clip

**This clip is archived and is not evidence for v4 or v5.** It shows the v3 controller on illustrative trials outside every test split, with a slip at μ = 0.14. There is no v5 video.

[![Archived v3 clip, not a v5 result: two trials with camera views and traction traces](demo/demo_preview.png)](demo/dvrk_tissue_recovery_demo.mp4)

[Watch the archived v3 clip](demo/dvrk_tissue_recovery_demo.mp4)

## Run locally

Use Python 3.12 with FFmpeg, ffprobe and a headless OpenGL backend. On Ubuntu, install `ffmpeg libegl1 libgl1-mesa-dri libosmesa6 fonts-dejavu-core`. Set `MUJOCO_GL=osmesa` if EGL is unavailable.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' 'mujoco==4.2.0' 'numpy==2.5.5' 'scipy==1.18.1'
export MUJOCO_GL=egl
pytest
python -m dvrk_tissue_recovery.bench.v5_figures  # redraws demo/v5_summary.png from the saved report
```

To repeat the held-out run, use a clean checkout of the tag. It took 56 minutes with 6 workers. A repeat is a separate run, so keep it out of `results/`.

```bash
git worktree add --detach .work/frozen-v5 v5.0-frozen
PYTHONPATH="$PWD/.work/frozen-v5/src" python -m dvrk_tissue_recovery.bench.v5_runner --split test --workers 6 --output .work/repro_test_v5.json
```

[MIT license](LICENSE) · [Third-party notices](NOTICE) · [Mesh provenance](src/dvrk_tissue_recovery/assets/meshes.json)
