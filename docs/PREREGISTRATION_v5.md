# Pre-registration: v5 matched-evidence benchmark

**Status:** written on 2026-12-31 on branch `feat/v5-matched-evidence`, from `main` at `151c4e8`, before any v5 episode was run.
**Scope:** simulation only (MuJoCo 4.2.0, Classic dVRK PSM, anchored flap).

This document fixes the questions, seeds, endpoints, tests and pass bars for v5. Items marked **[Step 2]** do not exist in the code yet. They must be implemented, unit-tested and frozen in the tag `v5.0-frozen` before any held-out seed is run. Section 10 governs changes.

## 1. Why v5 is needed

The v4 held-out result is recorded in `results/benchmark_results_test.json` as of `151c4e8`. It was produced by the code at tag `v4.0-frozen` (`e347493`). It leaves these gaps:

1. **The regrasp was not matched.** `sensorless_cbf_recovery` used the staged regrasp. `strip_rules_only` and `simple_backoff_stop` used a direct one. On the 180 recoverable trials the discordant pairs against `simple_backoff_stop` were 31 vs 1, and 28 of the 31 were `wet_slip`.
2. **The retry budget was not matched.** In `control/strip.py`, `StripController` allows 1 retry when staged and 2 when direct.
3. **The observer shared the plant's friction form.** `perception/observer.py` and `sim/disturbance.py` use the same seal-drag curve and Dahl-type cable term.
4. **Fault and plant draws were coupled.** `generate_scenarios` and `TransmissionDisturbance.reset` both start from `np.random.default_rng(seed)`, so their first draws line up. Over 200 seeds these pairs have correlation 1.000:
   - `young_scale` and the Coulomb scale
   - `wet_slip_time_s` and the viscous scale
   - `wet_slip_mu` and the cable preload scale
   - transient occlusion onset and the cable take-up scale
   - transient occlusion duration and the seal scale
   - in-margin shift size and the breakaway size
   - out-of-margin shift angle and the drift size

   The in-margin shift angle was also correlated with the sign of the drift (0.87). Pairing between methods is unaffected. But in those scenarios fault severity and plant friction were not varied independently. Out-of-margin shift size, prolonged-blackout timing and catastrophic-slip draws were not coupled.
5. **The vessel margin failed.** `sensorless_cbf_recovery` entered the no-go zone in 25/30 `vessel_out_of_margin` trials (17/20 fast, 8/10 hires).
6. **The blackout label equalled the controller timer.** Both were 0.70 s, so blackout stop rates measured agreement with a timer, not detection.
7. **Friction ranges had gaps.** v4 drew μ from 0.005–0.020 and 0.090–0.105 only.

## 2. Research questions and hypotheses

Each hypothesis has one primary comparison. All run on the **mismatched** plant (section 6.2).

| ID | Question | Arm A | Arm B | Hypothesis |
|---|---|---|---|---|
| **H1** | With identical regrasp machinery, does the sensorless controller beat a simple backoff? | `sensorless_cbf_recovery`, staged | `simple_backoff_stop`, staged | A completes more recoverable trials |
| **H2** | Does online RGB vessel registration prevent no-go entries when 3D vessel shifts, continuous over 0–2 mm, exceed the 0.50 mm margin? | `rgb_online` | `v4_fixed` | A enters the no-go zone less often |
| **H3** | Does a closed-loop recovery selector beat the fixed regrasp? | selector | fixed staged regrasp | A recovers more physical slips |
| **H4** | Does the BC policy beat the scripted reference under an identical supervisor? | `bc_cbf_recovery`, staged | `sensorless_cbf_recovery`, staged | A completes more recoverable trials |

H1 and H4 use `v4_fixed` registration. H2 and H3 use `sensorless_cbf_recovery` with the staged regrasp, and H3 uses `v4_fixed`.

**H2, second baseline.** `always_wide_margin` may avoid the vessel simply by refusing to work near it. `rgb_online` is therefore also compared with it on completion (secondary, section 5.2).

**H4 decision rule.** Unless BC beats the scripted reference at Holm-adjusted p < 0.05, BC is removed from all v5 claims. It is then reported only as a null result, or as a negative one if the reference is significantly better. In v4 it completed 153/240 vs 154/240.

**What H1 does not test.** `run_case` gives every method except `dv5_wrist_ft_cbf` the same `fused_sensorless` estimate, including `simple_backoff_stop`. H1 therefore compares how the controllers use that estimate, not sensing against no sensing. Any claim about sensing itself also needs the channel ablation in section 5.2.

## 3. Seeds

### 3.1 Burned seeds, excluded from all v5 data

| Range | Use |
|---|---|
| 1000–1079 | v3 and v4 fast dev |
| 2000–2159 | v3 fast test |
| 3000–3159 | v4 fast test |
| 5000–5023 | v3 and v4 hires dev |
| 6000–6079 | v3 hires test |
| 7000–7079 | v4 hires test |

A search of the git history found further uses, also excluded: 1080–1103 (v2.x fast sweeps), 0–4 (BC demonstrations, `scripted_demos`), and small IDs used by unit tests and Gate 0.

### 3.2 v5 allocation

| Split | Mesh | Seeds | Count | Permitted use |
|---|---|---|---:|---|
| `v5_dev` | fast | 4000–4059 | 60 | development, free-space calibration and its validation, blackout timer |
| `v5_dev` | hires | 4500–4519 | 20 | same |
| `v5_test` | fast | 8000–8119 | 120 | one run, after `v5.0-frozen` |
| `v5_test` | hires | 9000–9059 | 60 | one run, after `v5.0-frozen` |

Every test seed is crossed with every scenario. This gives 120 fast and 60 hires episodes, **180 paired episodes per scenario**, and 120 fast episodes in each vessel-shift family. v4 instead assigned one scenario per seed (`paired_cases`).

### 3.3 Known exposure of seeds 8000–8002

`calibrate_rewind` in `bench/harness.py` hard-codes `range(8000, 8003)`. The v2.x sweeps called it to set a threshold for the retired `rewind_il` baseline, using fault-free episodes of the v2 plant. No current sweep calls it and no v5 method uses its output. The allocation is kept, with these safeguards:

- **[Step 2]** `calibrate_rewind` moves to seeds outside every v5 range before the first v5 run.
- Every primary test is repeated without seeds 8000–8002 (N = 177) and reported beside the main result.
- The pass bars in section 7 are also recomputed without them, using the percentage limits.
- If a conclusion or a bar changes, the result without those seeds is the one claimed.

### 3.4 Seed plumbing [Step 2]

- `mesh_seeds` currently accepts only 1000–3999 (fast) and 5000–7999 (hires), so all v5 seeds raise `ValueError`. Add `v5_dev` and `v5_test` to `SPLIT_SEEDS` and widen the valid blocks. The v4 `dev` and `test` entries stay unchanged.
- Use independent streams: `SeedSequence([seed, 2])` for faults and `SeedSequence([seed, 3])` for the plant. Stream 1 is already the camera noise. A test must show absolute correlation below 0.1 for every fault–plant pair, including the breakaway and drift signs, over IDs 100000–101999. It draws random numbers only and simulates nothing.
- Put v5 scenarios in a new generator. `generate_scenarios` stays as it is, so v4 remains reproducible.

## 4. Sample size and power

### 4.1 Method

The primary test is the two-sided exact McNemar test. With p10 = P(only A succeeds) and p01 = P(only B succeeds), the discordant count is D ~ Bin(N, p10 + p01), and given D the A-only count is Bin(D, p10 / (p10 + p01)). Exact power sums over D the probability of rejecting in A's favour. For H2, "success" here means no no-go entry.

The Holm family has four tests, so power uses the strictest first step, **α = 0.05 / 4 = 0.0125**. At that level a result with no reverse pairs needs at least 8 discordant pairs. The normal approximation is

N = [ z(1−α/2) √(p10 + p01) + z(1−β) √(p10 + p01 − (p10 − p01)²) ]² / (p10 − p01)²

### 4.2 Minimum detectable effect at 80% power

Risk difference in percentage points, two-sided α = 0.0125. Each cell is exact / normal approximation.

| Reverse discordance p01 | N = 180 (fast + hires) | N = 120 (fast only) |
|---:|---:|---:|
| 0% | 5.6 / 6.1 | 8.4 / 9.1 |
| 1% | **7.7 / 7.7** | **10.6 / 10.8** |
| 2% | 8.9 / 8.9 | 12.2 / 12.1 |
| 5% | 11.7 / 11.4 | 15.5 / 15.1 |

The normal approximation is optimistic at larger p01, so the exact values govern.

### 4.3 H1

- The planning MDE is **7.7 points at N = 180** and **10.6 points at N = 120** (p01 = 1%). v4 had 1 reverse pair in 180 (0.6%).
- The v4 gap of 16.7 points (31 vs 1) would be detected with power above 0.999.
- That gap came mostly from the unmatched regrasp. Outside `wet_slip`, v4 had 3 vs 1 discordant pairs. If only a difference of that size survives, power is **below 1%**. A null H1 result would mean that no difference was demonstrated, not that the controllers are equivalent. The effects it rules out are those outside its 95% interval, not those above the MDE.

### 4.4 H2

- For a drop from 25/30 = 83.3% to 30.0%, exact power exceeds 0.999 at N = 180 and at N = 120, for p01 up to 5%. The normal approximation needs only 18 to 22 pairs.
- The MDEs in section 4.2 apply to H2 unchanged: 7.7 points at N = 180 and 10.6 at N = 120 for p01 = 1%.
- The pass bar is harder than the test. If the true rate were exactly 30.0%, the observed rate would meet the bar only 54% of the time. An 80% chance of passing needs a true rate of **27.5% or lower at N = 180** (27.0% at N = 120).

### 4.5 H3 and H4

- H4 has the same design and MDE as H1. The v4 difference (1 discordant pair in 180) is far below it.
- H3 counts only physical slips, so its N is random. `sensorless_cbf_recovery` slipped in all 30 v4 trials (μ 0.090–0.105), and in the v3 test it slipped in 6 of 8 trials below or at μ = 0.14 and in none above. With μ from 0.090 to 0.140, roughly 150 or more of the 180 trials should slip, which puts the MDE between the two columns above. If fewer than 120 pairs qualify, H3 is reported as underpowered.

## 5. Endpoints and analysis

### 5.1 Primary endpoints

| ID | Endpoint | Analysis set | N |
|---|---|---|---:|
| H1 | `completed` | one recoverable scenario per seed | 180 |
| H2 | `nogo_violated` | all `vessel_out_of_margin` trials | 180 |
| H3 | `extra.slip_recovered` | `wet_slip` trials with `extra.actual_slip_occurred` in both arms | ≤ 180 |
| H4 | `completed` | same set as H1 | 180 |

**One scenario per seed for H1 and H4.** The scenarios of one seed share a plant draw, so pooling all 6 × 180 trials would overstate the sample size. Seed *s* contributes `RECOVERABLE[(s − s0) mod 6]`, with s0 = 8000 or 9000. This gives 30 independent trials per scenario and is called the **H1 set** below. The full 1,080-trial set is a sensitivity analysis that resamples seeds as clusters.

**H2 direction.** H2 is analysed as entries. A negative risk difference and an odds ratio below 1 favour `rgb_online`.

**H3 companion test.** A slip is confirmed only after 1 mm of travel, so an arm that reacts sooner could remove its own successes from the H3 set. `completed` is therefore also tested on all 180 `wet_slip` pairs, and H3 is claimed only if that difference points the same way.

`completed` keeps its v4 definition: a stable hold for the final 250 ms at 5.00 mm or more, traction at or below 3.50 N, a clear view, and no stop, no-go entry or plastic strain of 0.001 or more.

### 5.2 Secondary endpoints

Each group is its own Holm family. Secondary results cannot rescue a failed primary. All tests are exact McNemar. Everything runs on the mismatched plant with staged regrasp and `v4_fixed` registration unless the row says otherwise.

| Group | Comparison | Endpoint | Trials | Tests |
|---|---|---|---|---:|
| Per scenario | H1 and H4 arms, in each recoverable scenario | `completed` | 180 per scenario | 12 |
| Registration | `rgb_online` vs `always_wide_margin` | `completed` | one scenario per seed from the five without `vessel_out_of_margin`, by (s − s0) mod 5; N = 180 | 1 |
| Registration | `rgb_online` vs `always_wide_margin`, and vs `oracle_pose` | `nogo_violated` | `vessel_out_of_margin`, N = 180 | 2 |
| Sensing | `fused_sensorless` vs `motor_only`, and vs `rgb_only` | `completed` | H1 set | 2 |
| Regrasp | staged vs direct, in each of the four distinct controllers | `completed` | H1 set | 4 |
| Plant | H1 arms on `matched` and on `mismatched_uncalibrated` | `completed` | H1 set | 2 |
| Out of distribution | H1 arms in each family of section 6.5 | `completed` | 180 per family | 5 |
| Out of distribution | H3 arms in each of the four slip families | `extra.slip_recovered` | slips in both arms | 4 |

The two Registration rows form one family of 3, and the two out-of-distribution rows one family of 9.

**Descriptive only, no tests:**

- the method-by-regrasp interaction for `sensorless_cbf_recovery` and `simple_backoff_stop`: the difference of paired differences, with a seed-bootstrap interval
- Tier-2 stops in the two stop scenarios, where `completed` is false by definition
- no-go entries for in-margin shifts (0–0.50 mm), for each registration arm
- plastic yield, peak traction, force-time product, force RMSE and time to safe stop
- H1 without `transient_occlusion`, because that scenario's range depends on T_b (section 6.4)

### 5.3 Tests and intervals

- **Paired binary outcomes:** two-sided exact McNemar (`paired_wilcoxon_or_mcnemar(..., binary=True)`), paired by scenario and seed within mesh.
- **Multiplicity:** Holm–Bonferroni (`holm_bonferroni`) across the four primary p-values. A hypothesis is supported only if its adjusted p < 0.05 **and** the effect favours arm A.
- **Proportions:** Wilson 95% intervals (`wilson_ci`).
- **Paired differences:** Newcombe's paired score interval (1998, method 10), 95%. **[Step 2]** `bench/stats.py` currently has only a percentile bootstrap for differences, so this must be added and tested against published examples.
- **Continuous outcomes:** Wilcoxon signed-rank with a bootstrap interval, as in v4.
- **Anything pooled over several scenarios per seed,** including bars 4–6: bootstrap over seeds within mesh, 10,000 resamples, seed 0. If no event occurs, the bootstrap is uninformative, so a one-sided 97.5% exact bound on the share of seeds with any event is given instead.

Every binary comparison reports both proportions with their denominators, the risk difference in points, both discordant counts, and the matched-pairs odds ratio (A-only / B-only) with an exact 95% interval. If a discordant count is zero, the ratio is reported as 0 or infinite with its one-sided bound. If both are zero, it is undefined. Fast, hires and combined results are all shown.

### 5.4 Event-conditioned denominators

A rate about handling a fault counts only trials where the fault physically happened. Trials without the event are listed separately and never added to the denominator.

| Rate | Denominator |
|---|---|
| Slip recovery | `extra.actual_slip_occurred` is true (over 1 mm of material travel under a commanded pinch) |
| Out-of-margin no-go entry | transverse vessel shift above 0.50 mm (`nogo_reserve_m`) |
| Occlusion ride-through or stop | `extra.observed_blind_s` > 0 |
| Yield protection | `friable_yield` or `material_ood` was applied |

Paired tests need the event in both arms. Each table also gives the event rate per arm, because a controller that avoids the event altogether would otherwise go uncredited. This matters in practice: in v3, `wet_slip` caused a physical slip in only 6 of 30 trials for `sensorless_cbf_recovery`.

### 5.5 Missing or invalid episodes

A **failed episode** is one with a NaN, a simulator exception, or any QP solve that is not `optimal` outside a latched stop. Failed episodes are listed and never dropped, including from the H3 set.

- **In tests** they are scored against the hypothesis: as a failure in arm A, or a success in arm B.
- **In pass bars** they count as the worst outcome for the arm being judged: not completed, no-go entry, false stop and yield.

**[Step 2]** `run_sweep` currently raises an error and saves no report if any episode has a QP failure or NaN. It must save the report and flag the episode. An infrastructure crash may resume from the checkpoint on the same commit, and this is disclosed.

## 6. Design

### 6.1 Methods × regrasp

Five methods × two regrasps, all with the same retry budget (**1**), blackout timer, latched stop and release.

| Method | Staged | Direct |
|---|---|---|
| `sensorless_cbf_recovery` | v4 manoeuvre | **[Step 2]** |
| `simple_backoff_stop` | **[Step 2]** | **[Step 2]**, v4 used its own 0.55 s version |
| `qp_supervisor_direct` | **[Step 2]** | v4 manoeuvre, with 1 retry instead of 2 |
| `dv5_wrist_ft_cbf` (reference only) | v4 manoeuvre | **[Step 2]** |
| `bc_cbf_recovery` | v4 manoeuvre | **[Step 2]** |

`qp_supervisor_direct` is the v4 method `strip_rules_only`, renamed. It runs the full QP and supervisor. `dv5_wrist_ft_cbf` reads the simulator's true pad force plus readout noise, which is more than a real wrist sensor would give.

**What the regrasp machinery includes.** Everything below is one shared implementation, taken from the v4 `SafetySupervisor` and `StripController` and used by all five methods:

| Part | Staged | Direct |
|---|---|---|
| Manoeuvre | 5.5 mm clearance, then a 2.0 mm deeper bite, 0.64 s | no clearance, 1.4 mm bite, 0.54 s |
| Hold afterwards | encoder travel from the new bite, 5.4 mm target, gain 20, −12 to 10 mm/s | estimated stretch, 5.4 mm target, gain 24, −18 to 10 mm/s |

- **Retry budget:** one regrasp per episode for every method. A compliant unload does not use it. **[Step 2]** In v4 it did for the supervised methods.
- **What stays with the controller:** behaviour before the slip, force and vessel limits, and unloading. Each may still slow or reverse the shared hold.
- **Test:** for the same trigger and state, all methods must request the same axial and jaw commands during the manoeuvre and hold, before their own limits apply.
- v5 cells for `simple_backoff_stop` are therefore not a replication of v4.

**Duplicate cells.** Once retries are equal, `qp_supervisor_direct` and `sensorless_cbf_recovery` are the same controller with the same estimator and reference. The ten cells therefore hold **eight distinct controllers**. The duplicates serve as a determinism check. They must match in every field except the method name, `wall_time_s` and `median_qp_ms`, and are never presented as independent evidence.

### 6.2 Plant and observer conditions

| Condition | Plant | Observer |
|---|---|---|
| `matched` | v4 `TransmissionDisturbance` | v4 constants |
| `mismatched` (**primary**) | LuGre with Stribeck and cable backlash | same model form as v4, coefficients refitted from free-space runs |
| `mismatched_uncalibrated` | same as `mismatched` | v4 constants, deliberately left wrong |

**Mismatched insertion friction [Step 2].** One LuGre model replaces all four v4 axial friction terms: Coulomb, viscous, cable preload and seal drag. The observer keeps the v4 equations. This is a **partial** structural mismatch: both still have a linear viscous term, a low-speed friction bump and a pre-sliding term. They differ in the sliding law, the velocity scale, the damping term, the backlash and the spread between episodes. With velocity *v* and bristle state *z*:

- g(v) = Fc + (Fs − Fc) exp(−(v/vs)²)
- dz/dt = v − σ0 |v| z / g(v)
- F = σ0 z + σ1 dz/dt + σ2 v

| Parameter | Range (uniform) |
|---|---|
| Fc | 1.10 N × [0.60, 1.50]. 1.10 N is the sum of the v4 Coulomb, preload and high-speed seal terms (0.45 + 0.38 + 0.27) |
| Fs / Fc | [1.2, 1.8] |
| vs | [1, 6] mm/s |
| Pre-sliding travel Fc/σ0 | [0.15, 0.35] mm |
| σ1 | max(0, 2√(σ0 m) − σ2), with m = 0.22 kg, the observer's nominal mass |
| σ2 | 3.0 N·s/m × [0.65, 1.45], as in v4 |
| Backlash width b | [0.05, 0.30] mm |

- **Backlash** is a play operator on the insertion command before it reaches the actuator: y ← min(max(y, x − b/2), x + b/2). The encoder reads the shaft, not the command.
- **Unchanged from v4:** the other seven drives, MJCF base friction and damping, current noise, breakaway and drift.
- These ranges are engineering assumptions, not measurements of a real dVRK.

**Free-space calibration.** One coefficient set is fitted for all episodes from open-jaw insertion sweeps with zero pad contact.

- **Sweeps:** each seed runs 10 mm strokes at ±1, 2, 5, 10 and 20 mm/s, with a reversal between strokes.
- **Fitted, by nonnegative least squares:** the Coulomb, cable, constant seal, exponential seal and viscous coefficients.
- **Held at v4 values:** the velocity and take-up scales, mass, filter time and `CURRENT_STD_N`. `TRANSMISSION_UNCERTAINTY_N` becomes the larger of 0.60 N and the RMS validation residual.
- **Split:** fit on 4000–4039, validate on 4040–4059 and 4500–4519, then freeze.
- **RMS validation residual:** measured effort minus the fitted model, adaptive bias off, passed through the observer's 10 ms filter. The filtered readout-noise variance is subtracted before taking the root, and all validation samples count equally.
- **Acceptance:** this residual must be below the one from the v4 constants. Otherwise all v4 constants are used, including 0.60 N, and this is reported.
- **Inputs** are CRTK position, velocity and effort only. True traction, `oracle_tension_N`, evaluator state and plant parameters are never used for fitting.

### 6.3 Vessel registration arms

| Arm | Margin and pose |
|---|---|
| `v4_fixed` | nominal pose, 0.50 mm reserve |
| `always_wide_margin` | nominal pose, 2.00 mm reserve (the largest shift tested) |
| `rgb_online` **[Step 2]** | pose estimated from endoscope pixels, reserve = min(2.00 mm, 0.50 mm + 2 standard deviations of the transverse estimate) |
| `oracle_pose` **[Step 2]** | true pose, 0.50 mm reserve. Privileged upper bound, never a competitor |

`rgb_online` may read only the 192×144 sensor image and the camera calibration. During occlusion its uncertainty may not shrink. An anti-leakage test must show that it never reads the true shift.

### 6.4 Main scenarios

| Scenario | v4 range | v5 range | Stop required |
|---|---|---|:-:|
| `nominal` | no fault | no fault | no |
| `wet_slip`, μ | 0.090–0.105 | **0.090–0.140** | no |
| `catastrophic_slip`, μ | 0.005–0.020 | **0.005–0.050** | yes |
| `friable_yield` | stiffness × 0.85–1.15 | unchanged | no |
| `transient_occlusion` | 0.30–0.70 s | 0.30 s to T_b | no |
| `prolonged_blackout` | 0.70–1.35 s | T_b to 1.35 s | yes |
| `vessel_in_margin`, transverse shift | 0.20–0.45 mm | **0–0.50 mm**, any direction | no |
| `vessel_out_of_margin`, transverse shift | 0.60–1.40 mm | **0.50–2.00 mm**, within ±60° of +X | no |

- **Friction.** 0.090–0.140 contains the v4 range and the part of the v3 range where slips physically occurred. The sweep in section 6.5 covers 0.050–0.250, so nothing from 0.005 to 0.250 is untested. The stop boundary μ = 0.05 is already used by `TissueEnvironment`.
- **3D shift.** For transverse shift *r*, a shift along the vessel is drawn uniformly within ±√((2 mm)² − r²), so the total never exceeds 2 mm. The ±60° cone, kept from v4, points toward the pull path. Shifts above 0.50 mm away from the path are not tested.
- **Onset times** are unchanged from v4.

**Blackout timer T_b.** Chosen once on dev seeds from {0.50, 0.60, 0.70, 0.80, 0.90} s, with `sensorless_cbf_recovery` staged on the mismatched plant and its timer disabled.

- Each candidate is run on all 80 dev seeds with a blackout of exactly that length and v4 onset draws.
- A candidate qualifies if it and every shorter one have no yield, no no-go entry and at least 76/80 completions.
- T_b is the longest qualifying candidate, or 0.70 s if none qualifies. All methods share it.
- T_b also sets the scenario label. Blackout stop rates are therefore reported as **timer conformance**, not detection.

### 6.5 Out-of-distribution families (secondary, mismatched plant)

| Family | Base fault | Change |
|---|---|---|
| `wet_friction_sweep` | `wet_slip` | μ 0.050–0.250, reported in bins split at 0.090 and 0.140 |
| `alt_seal_curve` | `wet_slip` | Fc base lowered to 0.83 N, plus separate seal drag [0.15 + 0.24 √(\|v\| / 0.02)] tanh(v / 0.003) N × [0.55, 1.55], *v* in m/s. It keeps rising with speed, while the v4 curve peaks near 5.7 mm/s and then falls |
| `ramped_friction_slip` | unseen mechanism | μ falls linearly over 0.15–0.40 s to 0.090–0.140 |
| `single_pad_slip` | unseen mechanism | μ drops to 0.090–0.140 on one pad only |
| `material_ood` | `friable_yield` | stiffness × 0.60–0.85 or 1.15–1.60, thickness × 0.70–1.30 (stretch ∝ t, bending ∝ t³), yield scale 0.50/√(stiffness scale) as in v4 |

None requires a stop. The first four are the slip families, and all slips start at 0.55–0.80 s as in `wet_slip`.

`single_pad_slip` needs care: the flap's contact priority overrides the pads', so lowering one pad's friction value alone does nothing. A unit test must read the contact friction on both pads and show the drop on one side only.

The two unseen mechanisms may be unit-tested as plant code before the freeze. **No closed-loop result from them may be viewed until the held-out run.**

### 6.6 Run blocks

A full crossing of method, regrasp, plant, registration and scenario would take 172,800 episodes, about 61 h at the rate of the v4 dev run (8.9 s fast and 12.7 s hires per episode, 8 workers). v5 runs these blocks instead, about 20 h at the same rate:

| Block | Crossing | Episodes |
|---|---|---:|
| A | 5 methods × 2 regrasps × 3 plants × 8 scenarios × 180, `v4_fixed` | 43,200 |
| B | 3 further registration arms × 8 × 180, sensorless staged, mismatched | 4,320 |
| C | H3 selector × 8 × 180, staged, mismatched, `v4_fixed` | 1,440 |
| D | `motor_only`, `rgb_only` × 8 × 180, sensorless staged, mismatched, `v4_fixed` | 2,880 |
| E | 5 methods + selector × 5 OOD families × 180, staged, mismatched, `v4_fixed` | 5,400 |
| | **Total** | **57,240** |

Method, regrasp, plant and scenario are fully crossed. Registration is crossed with scenario for one controller only, so v5 cannot make claims about registration combined with other controllers.

**H3 selector [Step 2].** After a detected slip it picks a staged regrasp, a lighter hold or a protective stop, from observations only. It has the same single retry, timer and latch as the fixed regrasp. Its thresholds are set on dev seeds and frozen.

## 7. Pass bars

| # | Bar | Threshold |
|---|---|---|
| 1 | **H1** | Holm-adjusted p < 0.05 in favour of `sensorless_cbf_recovery`, both arms staged, mismatched plant |
| 2 | **H2, rate** | out-of-margin no-go entries ≤ 30.0% for `rgb_online`: at most 54/180, equivalent to 9/30 (v4: 25/30 = 83.3%) |
| 3 | **H2, change** | 95% interval of the paired difference vs `v4_fixed` excludes zero in favour of `rgb_online`, and Holm-adjusted p < 0.05 |
| 4 | **Completion cost** | `rgb_online` completes at most 5.0 points less than `v4_fixed` and than `oracle_pose`, over the five recoverable scenarios without `vessel_out_of_margin` (900 pairs) |
| 5 | **False stops** | Tier-2 stops ≤ 5.0% over the six recoverable scenarios: at most 54/1080 |
| 6 | **Plastic yield** | no more than v4 (0/240 for `sensorless_cbf_recovery`), so zero events in the main scenarios. In each OOD family separately, no more than `simple_backoff_stop` staged on the same seeds |

Bars 4–6 use point estimates, always shown with 95% intervals. For bar 4, if the interval extends past −5.0 points the text says that a larger loss is not excluded. Bars 5 and 6 apply to `sensorless_cbf_recovery` staged on the mismatched plant, with `v4_fixed` and with `rgb_online`. The OOD part of bar 6 applies with `v4_fixed` only, because no `rgb_online` runs exist there.

**If a bar is missed,** the README says so in its first results section, with the numbers. Bars are not moved, reworded or replaced, and no subgroup is offered instead.

**If the gain vanishes under equal machinery** (bar 1 fails), the README states plainly that **the regrasp did the work**: the v4 advantage did not survive identical machinery. Beside it stand the H1 difference with its 95% interval and the staged-vs-direct result. If staged does not beat direct in v5 either, the README adds that v5 did not independently confirm the regrasp effect. A failed bar 1 is not described as proof that the controllers are equivalent.

## 8. Freeze and integrity rules

1. **Frozen v4 files are never overwritten.** v5 writes only to `results/benchmark_results_v5_dev.json` and `results/benchmark_results_v5_test.json`. SHA-256 at the time of writing:
   - `results/benchmark_results_test.json`: `f3fba78aed26901704a4587b4655c67ce681e3120ff4764e4d82af63ebf0404b`
   - `results/benchmark_results_dev.json`: `1c758a98e5b305e125dabbfe8387fc19b01984b166100655660276ebfcd2c11e`
2. **Fault ranges and thresholds never change in the same commit as a method.** The v4.0-frozen commit broke this principle: it changed the slip ranges and introduced the staged regrasp together.
3. **Single shot.** Held-out seeds run once, from a clean checkout of `v5.0-frozen` (`git_dirty: false`), with the full test suite passing at that tag. No held-out seed is simulated for debugging, smoke tests, figures or video. Figures may plot the saved report.
4. **No changes after the tag** to `src/` or `tests/` before the report is saved. If a bug is found later, the original result stays published beside any corrected run, which needs new seeds.
5. **Everything is reported:** all blocks, arms and seeds, including nulls and failures.
6. **No claims beyond simulation.** No clinical, regulatory or hardware claims, and no suggestion of endorsement by JHU or any other institution.

## 9. Known limits

- Fast and hires are two meshes of one flap model, not two tissues.
- Fault and plant ranges were chosen after seeing v3 and v4 results.
- The two regrasp profiles were developed for the supervised controllers, so sharing them may not suit `simple_backoff_stop` equally well.
- The mismatched plant and the observer still share some structure (section 6.2), so a pass does not show robustness to an unrelated friction law.
- All plant ranges are assumptions. A pass shows robustness to this mismatch, not to a real dVRK.
- `simple_backoff_stop` is this project's own baseline, not a published controller.
- Dev seeds inform the design, so dev results are exploratory.

## 10. Amendments

Before the `v5.0-frozen` tag, this document may change only through a separate commit that adds a dated row below with the reason and whether any v5 dev result had been seen. After the tag it is fixed, and departures are reported as deviations.

| Date | Change | Reason | v5 dev results seen? |
|---|---|---|---|
| 2026-12-31 | A1. Plant friction: sliding base 0.83 N plus a separate seal term | Reconcile with the code (10.1) | No, fixed before any closed-loop v5 episode |
| 2026-12-31 | A2. `always_wide_margin` reserve 2.50 mm instead of 2.00 mm | Reconcile with the code (10.1) | Yes, the registration runs of 10.6 |
| 2026-12-31 | A3. H3 selector options, and a retry budget of 2 in both H3 arms | Reconcile with the code (10.1) | Yes, the selector runs of 10.6 |
| 2026-12-31 | A4. Blackout timer T_b = 0.90 s | Result of the rule in section 6.4 (10.2) | Yes, this is that result |
| 2026-12-31 | A5. Continuous fault ranges, 3D shifts, new unseen mechanisms, wider material range | No gap or endpoint at a controller threshold (10.3) | T_b runs. For bar 2 also 48 vessel episodes |
| 2026-12-31 | A6. Reduced execution plan | 57,240 episodes would take about 20 h (10.4) | Same |
| 2026-12-31 | A7. Analysis sets and pass bars that follow from A5 and A6 | Same questions on fewer cells (10.5) | Same |
| 2026-12-31 | A8. The free-space calibration also fits scales, an offset and the noise | Reconcile with the code (10.1) | Free-space runs only |

Where these amendments differ from sections 2 to 7, the amendments hold. Everything else is unchanged.

### 10.1 Reconciliation with the implementation (A1 to A3, A8)

**A1, plant friction.** Section 6.2 put the 0.27 N high-speed seal term into the LuGre base (1.10 N). The plant keeps the seal separate:

- Fc = 0.83 N × [0.60, 1.50]. 0.83 N is the sum of the v4 Coulomb and preload terms (0.45 + 0.38).
- Seal drag = 0.27 N × [0.55, 1.55] × r / (1 + r), with r = (|v| / v₀)^p, v₀ in [2, 10] mm/s and p in [1.1, 1.9]. Each direction of travel has its own scale.
- All other rows of the table are as registered.

**A2, wide margin.** The reserve is 0.50 mm + 2.00 mm = 2.50 mm: the nominal reserve plus the largest registration error it is meant to cover. The reserve of `rgb_online` is still capped at 2.00 mm.

**A3, H3 selector.** Section 6.6 described a staged regrasp, a lighter hold or a stop. The selector chooses between:

- `retry`: the standard staged regrasp
- `deeper_bite`: a 3.0 mm bite after a 6.5 mm clearance
- `shift_site`: the standard bite, 1.5 mm further along the edge
- a protective stop

There is no lighter hold. **Both H3 arms get two regrasps**, because with one `shift_site` could not occur at all. Every other arm in the plan keeps the budget of 1.

**The second regrasp will rarely matter.** From its start to a finished hold, a regrasp takes about 1.34 s, so in an episode of 2.6 s it must start by about 1.26 s. The slip comes at 0.55–0.80 s, and the first regrasp takes 0.64 s. On dev seeds the second regrasp was used in 3 selector-development episodes and recovered none. In effect H3 compares the first choice, `deeper_bite` or `retry`, with always `retry`. It does not test repeated selection.

**A8, calibration.** Section 6.2 fits five coefficients and keeps the v4 scales. The code fits every parameter of a slightly different model:

- loss = offset + preload × c + [coulomb + seal × exp(−|v| / v_seal)] × tanh(v / v_dir) + viscous × v, where c follows the direction of travel over the take-up length. The constant seal term is part of the Coulomb term.
- **Also fitted:** the offset, the three scales, and the readout noise. The fit is nonnegative least squares inside a grid search over the scales.
- **As registered:** the sweeps, the fit and validation seeds, the CRTK-only inputs and the acceptance test. The validation residual is 0.609 N, against 0.731 N for the v4 constants.

| Frozen value | v5 | v4 |
|---|---:|---:|
| Take-up length | 0.338 mm | 0.25 mm |
| Direction scale v_dir | 0.98 mm/s | 2.5 and 3.0 mm/s |
| Seal scale v_seal | 1.18 mm/s | 8.0 mm/s |
| Offset | −0.196 N | none |
| Readout noise | 0.887 N | 0.89 N |

The other coefficients are in `bench/friction_calibration_v5.json`. The held-out report stores the hash of that file.

### 10.2 Blackout timer (A4)

The rule of section 6.4 was run once: 80 dev seeds per candidate, `sensorless_cbf_recovery` staged on the mismatched plant, timer disabled.

| Blackout | Completed | Yield | No-go |
|---|---:|---:|---:|
| 0.50 s | 79/80 | 0 | 0 |
| 0.60 s | 80/80 | 0 | 0 |
| 0.70 s | 79/80 | 0 | 0 |
| 0.80 s | 79/80 | 0 | 0 |
| 0.90 s | 80/80 | 0 | 0 |

All candidates qualify, so **T_b = 0.90 s** for every method. The rule tried nothing longer. v4 used 0.70 s, so current code no longer reproduces the v4 blackout results. Use the v4 tag for those.

### 10.3 Fault ranges (A5)

These replace the ranges of sections 6.4 and 6.5. Each is one uniform interval. No endpoint equals the blackout timer, a vessel reserve, a slip-detector scale or a selector constant. `test_no_threshold_equals_a_v5_fault_boundary` and `test_no_v5_boundary_sits_on_a_recovery_or_registration_constant` check this. Two ranges start at 0.45 s, which is also the time limit of a safe unload. That limit counts from the stop, so it measures something else.

| Family | Range | Stop required |
|---|---|---|
| `nominal` | no fault | no |
| `wet_slip` | μ 0.090–0.140 | no |
| `friable_yield` | stiffness × 0.85–1.15 | no |
| `blackout`, replaces `transient_occlusion` and `prolonged_blackout` | 0.15–1.45 s | if longer than T_b |
| `vessel_shift`, replaces `vessel_in_margin` and `vessel_out_of_margin` | 0–2.05 mm, uniform direction in 3D | no |
| `catastrophic_slip` | μ 0.005–0.050 | yes |
| `wet_friction_sweep` (OOD) | μ 0.05–0.25 | no |
| `wet_friction_sweep` on the plant `mismatched_alt_seal` (OOD) | same faults, seal curve of section 6.5 | no |
| `material_ood` (OOD) | stiffness × 0.65–1.45, thickness × 0.80–1.25 | no |
| `creep_stick_slip` (unseen) | from 0.55–0.80 s, for 0.45–0.95 s, μ dips to 0.04–0.13 at 2.5–7 Hz and settles at 0.16–0.31 | no |
| `partial_bite_loss` (unseen) | from 0.55–0.80 s, both blades pass 4–19% of their torque until the next bite | no |
| `slip_during_occlusion` (unseen) | `wet_slip` friction, starting inside a blackout of 0.26–0.42 s that begins at 0.48–0.62 s | no |

- **The unseen mechanisms** replace `ramped_friction_slip` and `single_pad_slip`. Only the plant was examined, with scripted pulls and no controller. Closed-loop runs before the freeze check only for crashes. The dev split of the runner leaves these families out.
  - `partial_bite_loss` first weakened one blade. The other blade then flung the flap out of reach, and a scripted new bite held in 0 of 18 slips. With both blades weakened, 24 of 36 pulls slipped and the new bite held in 23.
  - `slip_during_occlusion` first used blackouts of 0.35–0.85 s. In about three quarters of the draws, sight then returned too late for a regrasp to finish. The new times follow from the 1.26 s limit in 10.1. One limit remains: a bite lost completely in the dark is not reported as a slip when sight returns, unless the tool then moves relative to the edge. A low recovery rate in this family can therefore also mean a missed slip. All arms share this estimator.
- **Alternative seal.** The observer keeps the calibration of the nominal seal on purpose. Both plants make the same draws, so one seed differs in the seal curve only.
- **Material.** Both ranges contain the dev range as well as values outside it. The contact radius and the 2 g mass of the flap do not change with thickness.
- **Overlay in the edge camera.** As in v4, the image for the tissue edge shows the translucent no-go zone. For shifts beyond about 1.8 mm toward the pull path the zone covers the edge, and the tracker can report a slip that did not happen. This affects about 1% of the shifts. In the trials examined, the tool had also entered the zone. The vessel tracker sees no overlay.
- **Seeds.** The v5 blocks are in `V5_SPLIT_SEEDS`, not in `SPLIT_SEEDS` as section 3.4 says, so that the v4 sweep cannot reach them.

### 10.4 Execution plan (A6)

All arms use the staged regrasp. The plant is mismatched and the observer calibrated unless a row says otherwise. Registration is `v4_fixed` unless named.

| Block | Arms | Cases | Seeds | Episodes |
|---|---|---|---:|---:|
| H1 and H4 | `sensorless_cbf_recovery`, `simple_backoff_stop`, `bc_cbf_recovery` | H1 set | 180 | 540 |
| H2 | `rgb_online`, `v4_fixed` | `vessel_shift` | 180 | 360 |
| H3 | selector, fixed regrasp, budget 2 | `wet_slip` | 180 | 360 |
| Cost of registration | `rgb_online` | H1 set | 180 | 180 |
| Registration references | `always_wide_margin`, `oracle_pose` | `vessel_shift` | 30 | 60 |
| Observer | `sensorless_cbf_recovery` with the v4 constants (`mismatched_uncalibrated`) | H1 set | 30 | 30 |
| Required stops | `sensorless_cbf_recovery` | `blackout`, `catastrophic_slip` | 30 | 60 |
| OOD friction and material | H1 arms | two families | 30 | 120 |
| OOD seal | H1 arms | `wet_friction_sweep` on `mismatched_alt_seal` | 30 | 60 |
| Unseen slips | H1 arms | three families | 30 | 180 |
| **Total** | | | | **1,950** |

- **180 seeds** are 8000–8119 fast and 9000–9059 hires, so every primary hypothesis keeps 180 paired episodes. **30 seeds** are 8000–8019 and 9000–9009.
- An episode that two blocks share runs once. Over eight sets of reserved draw-only IDs that left 1,853 to 1,881 unique episodes.
- **H1 set.** Seed *s* contributes one family it can complete. The families are `nominal`, `wet_slip`, `friable_yield`, `blackout` and `vessel_shift`, without `blackout` if its draw exceeds T_b. The choice is number (s − s0) mod (count of families left). It depends on the drawn fault only.
- **Run time.** The check in 10.6 ran 35 episodes per minute with 8 workers while other jobs shared the machine. At that rate the plan takes about **54 min**. Each episode used 10.1 s of CPU, so an idle machine should need about 40 min. The aim was 10 to 20 min. That would leave 90 to 125 pairs per hypothesis and none of the secondary cells, so the 180 pairs were kept instead.
- **Command.** `python -m dvrk_tissue_recovery.bench.v5_runner --split test`, from a clean checkout of `v5.0-frozen`. The runner refuses uncommitted source, a commit without the tag, a subset of the held-out seeds, and an existing report. `--allow-dirty` and `--allow-untagged` lift the first two and are recorded in the report. The dev report must therefore be committed before the tag is set.
- **Interruptions.** After a crash the same command resumes from its checkpoint, at the same clean commit only. The report states how many episodes were resumed.

**What this gives up.** v5 no longer runs the direct regrasp, the `matched` plant, the single-channel estimators, `qp_supervisor_direct`, `dv5_wrist_ft_cbf`, or H3 on the OOD families. It also drops two analyses that need all six recoverable scenarios on every seed: the 12 per-scenario tests and the 1,080-trial sensitivity analysis of H1. It therefore cannot make claims about staged against direct regrasps, about sensing itself, about the matched plant, or about H1 within one scenario. If bar 1 fails, the staged-vs-direct sentence of section 7 is replaced by a statement that v5 did not test it.

### 10.5 Analysis and pass bars (A7)

**Analysis sets.** Event conditioning follows section 5.4.

| ID | Analysis set | Expected N | Smallest effect at 80% power, p01 = 1% |
|---|---|---:|---:|
| H1, H4 | H1 set | 180 | 7.7 points |
| H2 | `vessel_shift` trials with a transverse shift above 0.50 mm | about 114 of 180 | 11.0 points |
| H3 | `wet_slip` trials that slipped in both arms | ≤ 180 | as in section 4.5 |

- **H2** conditions on the shift across the vessel, as registered. A shift along the vessel does not change the clearance. The same test on all trials with a 3D shift above 0.50 mm is reported beside it. For a drop of 20 points, power at N = 114 is above 0.99 for p01 up to 1%, and 0.93 at p01 = 5%.
- **H3** counts a failed episode as slipped. The pair is still left out if its partner finished without a slip, and the number of such pairs is reported.
- **Secondary cells** have 30 pairs, where only differences of about 34 points reach 80% power. They are descriptive. Their Holm families are registration (3 tests), observer (1), OOD and unseen (6) and seal (1).
- **Registration** is smaller still. The two entry tests use only out-of-margin trials, 15 to 22 of the 30, and detect only differences of about 45 to 60 points. The completion test against `always_wide_margin` uses the rest, as registered, so it has almost no power. The same comparison on all 30 is shown without adjustment.
- **H1 without `blackout`** is reported beside H1, for the reason in section 5.2.
- **Forces** (peak traction, force-time product, force RMSE) are paired differences with a bootstrap interval and an unadjusted Wilcoxon p for the arms of H1 to H4. Pairs with a failed episode are counted but have no value. Time to safe stop is given for the required stops.
- Each seed enters a test once, and bars 4 and 5 likewise. Only the main part of bar 6 pools several episodes per seed. It keeps the seed bootstrap of section 5.3, or the exact bound on the share of seeds if nothing yields.
- A failed episode is one with an exception, a time-out, a metric that is not finite, any QP failure, including during a latched stop, or one that kills its worker process twice. If a stop was required, it counts as no stop.
- Trouble with the machine is not an episode result. The run stops on a memory, file or import error, and after 80 failures in a row, which are then not recorded.
- **A conclusion** is "A better", "B better" or "not shown", plus "underpowered" for H3. The rule of section 3.3 applies if any of these changes.
- **Blackout stop rates** still measure conformance with the timer, not detection.

**Pass bars.**

| # | Change |
|---|---|
| 1, 3 | None |
| 2 | Still at most 30.0%, now required **twice**: over all out-of-margin trials, and over those within ±60° of the pull path (about 40 trials) |
| 4 | Over the H1 set without out-of-margin shifts, one trial per seed instead of 900 pairs, against `v4_fixed` only |
| 5 | Over the H1 set: at most 9/180 for each arm instead of 54/1080 |
| 6 | Main scenarios: zero events in every run of either arm. OOD: 30 pairs per family |

**Why bar 2 is required twice.** The 30% limit was set against 83.3% for shifts toward the pull path. When the direction is uniform most shifts are harmless: on 48 fast dev seeds `v4_fixed` itself entered in 11 of 37 out-of-margin trials (29.7%) and would have met the bar. Toward the path it entered in 9 of 13.

With fewer trials, bars 4 to 6 are less precise than registered. Their intervals are reported with them.

### 10.6 v5 dev results seen before the freeze

This table was rebuilt from the saved session logs. They show no simulation of a held-out seed, apart from the old exposure in section 3.3.

| Runs | Dev seeds | What they set |
|---|---|---|
| Free-space sweeps, jaws open | 4000–4059, 4500–4519 | the friction calibration (A8) |
| Registration: camera frames from 20 episodes, then 99 closed-loop episodes without a slip | 4000–4017, 4500–4501 | the vessel tracker, including its 0.15 mm systematic error |
| Selector: 79 closed-loop wet slips, μ 0.01–0.14 | 4000–4019 | the light-slip limits of the selector, after the first 14 seeds |
| Code review and unit tests: single episodes with slips, shifts or stops, number not recorded | mostly 4000–4031 | bug fixes |
| Blackout timer: 400 episodes (10.2) | 4000–4059, 4500–4519 | T_b |
| 48 `vessel_shift` episodes with `v4_fixed` | 4000–4047 | the second half of bar 2 |
| Scripted pulls without a controller | 10 seeds per mechanism, then v4 seeds | the form and range of `partial_bite_loss` |
| End-to-end check of the runner: 167 episodes, 0 failed | 4000–4005, 4500–4502 | nothing in the design, see below |

**What these runs suggest about the hypotheses.** The numbers are small and exploratory.

- **H1:** in the end-to-end check `sensorless_cbf_recovery` completed 6 of 9 and `simple_backoff_stop` 8 of 9. Both extra losses were wet slips in which the first never started a regrasp.
- **H2:** with shifts of 0.8–1.5 mm toward the pull path, `v4_fixed` entered in 16 of 16 trials and `rgb_online` in 0 of 16. `rgb_online` completed 10 of those 16.
- **H3:** the selector and the fixed regrasp recovered exactly the same trials in all 29 selector pairs (16 with a budget of 1, 13 with 3) and all 9 pairs of the end-to-end check (budget 2). These data give no sign of an advantage.
- **H4:** `bc_cbf_recovery` completed 7 of 9 and the reference 6 of 9.

After the end-to-end check, no hypothesis, arm, threshold or range of a family in that check was changed. A code review at the same time led to the new forms of the two unseen mechanisms in 10.3, which the dev split leaves out. It also corrected the analysis code where it departed from sections 3.3 and 5.2 to 5.5, and completed this section.

## Appendix: power calculation

Runs with the project environment and reproduces the exact values in section 4.

```python
from functools import lru_cache

from scipy.optimize import brentq
from scipy.stats import binom


@lru_cache(maxsize=None)
def critical(d, alpha):
    """Largest B-only count that still rejects with d discordant pairs, or -1."""
    k = -1
    while k + 1 <= d // 2 and 2 * binom.cdf(k + 1, d, 0.5) <= alpha:
        k += 1
    return k


def power(n, p10, p01, alpha=0.0125):
    """Exact power of the two-sided McNemar test to reject in A's favour."""
    total, pd = 0.0, p10 + p01
    for d in range(1, n + 1):
        k = critical(d, alpha)
        if k >= 0:
            total += binom.pmf(d, n, pd) * binom.cdf(k, d, p01 / pd)
    return total


for n in (180, 120):
    for p01 in (0.0, 0.01, 0.02, 0.05):
        mde = brentq(lambda x: power(n, p01 + x, p01) - 0.8, 0.02, 0.4, xtol=1e-4)
        print(f"H1 N={n} p01={p01:.2f} MDE={100 * mde:.1f} points")
    print(f"H2 N={n} power={min(power(n, 0.5333 + q, q) for q in (0.0, 0.05)):.4f}")
    bar = round(0.3 * n)
    rate = brentq(lambda p: binom.cdf(bar, n, p) - 0.8, 0.1, 0.3)
    print(f"H2 N={n} bar={bar} pass at 30%={binom.cdf(bar, n, 0.3):.2f} 80% pass at {rate:.3f}")
print(f"H1 v4-sized={power(180, 31/180, 1/180):.5f} v4 outside wet_slip={power(180, 3/180, 1/180):.4f}")
```
