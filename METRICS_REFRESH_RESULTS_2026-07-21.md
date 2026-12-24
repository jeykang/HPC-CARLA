# Metrics refresh — results from the finished full sweep

*Answers the METRICS_REFRESH_REQUEST against the completed 2,835-job stratified sweep
(job 167271, pod09+pod17, 2026-07-16→07-21). Harvest snapshot: **2026-07-21**. The
data-built numbers here **supersede** `PAPER_OFFLINE_ANALYSIS_2026-07-15.md` (1,648/86%).
All physical-ceiling checks pass (see §E).*

**The bundle (§A)** is `paper_figures_data_260721/` — same file names/schema as the 07-15
bundle **plus the new `seed` column** on `per_route_results.csv`. Regenerate with
`tools/harvest_results.py` → `tools/figure_data_export.py`.

---

## ⚑ Claims that CHANGE with the balanced 13k data (prose gating)

1. **Scalar difficulty is now *backwards*, not just washed out.** Pooled per-route Spearman
   vs `score_composed` went **0.04 (n=1648) → +0.443 (n=13059)** — positive/wrong-signed,
   driven by the scenario term (+0.488). All 5 agents positive. TCP's positive sign persists
   *and is no longer special*. Stronger anti-evidence for the scalar than before.
   **Corrected on 2026-12-24:** the positive sign can be chance (p = 0.13); see the correction under B1.
2. **The per-agent λ table can finally enter §6.3 (EDITS #7).** `illum_dark` is now
   **identified AND significant for all 5 agents** (was 0/35 significant at n=1648).
   **Withdrawn on 2026-12-23:** the fit had no constant term; see the correction under B2.
3. **"InterFuser has zero infractions" is no longer true.** On the balanced set InterFuser
   shows 3.3 red-light / 5.5 layout-collision / 11.4 vehicle-collision / 18.8 off-road per 100
   evals. Drop the zero-infraction claim (it was an easy-condition artifact).
4. **Per-agent ranking reshuffled** (see §C) — TCP top, InterFuser mid; the old
   InterFuser-top/all-clustered-86-89 was coverage-collapsed.
   **Corrected on 2026-12-24:** each agent drove other conditions. On the same ones InterFuser is not shown
   to be behind Roach or TCP; see §C.
5. **Persistence savings must be scoped.** 24 boots/83% was the *original low-crash window*;
   the full 4.5-day run had **2,363 boots** (segfault-driven) → only **16.6% of per-job boots
   eliminated, 1.20 jobs/boot** (§C). Report per-run, labelled.
6. **§4.3 "sharded writer not yet validated" UPGRADES; EDITS #24 closes** — it ran clean
   under 4.5 days of sustained load (§D).
7. **`n_distinct_junctions` holds** as the per-route axis: −0.254 (was −0.295).

---

## Bundle-file corrections (Fig 7 un-scoping — verify items #26)

Two bundle files were re-exported after the first pass; **both are corrected in the shipped
bundle and in `tools/figure_data_export.py`:**

- **`figL4_server_boots_current.csv`** — was NOT stale, but its schema invited a misread: the boot
  count lives in the (former) `healthy`/`launch_attempts` columns (Σ=**2,363**), while
  `relaunch_triggers` (Σ=52) is only the no-listener sub-path. **Fixed schema:** primary column
  renamed **`server_boots`** (= 2,363; P4-clean 2,322), with `relaunch_triggers_nolistener` kept
  clearly secondary. Fig 7b plots `server_boots`. → **unscoped to the full sweep.**
- **`figL5_exceptions_from_logs.csv`** — the worker logs **accumulate across runs** (no per-line
  timestamps), so the raw tally mixed the original campaign (AgentError 100 / ValueError 50 /
  Timeout 5 are pre-P4 residue) with P4 (only RuntimeError grew, 37→565). **Fixed:** the exporter
  now subtracts a prior-run baseline (`EXC_BASELINE` env). Full-sweep-attributable exceptions:
  **RuntimeError 528, AttributeError 1, all others 0** — i.e. the sweep's failures are
  CARLA/infra (timeouts, GL), **not agent-code** (0 new AgentErrors over 13k evals — a clean Fig 7a
  story). The CSV now carries `count_full_sweep`, `count_cumulative`, and a `note`. → **unscoped.**

*(The cleaner Fig 7a source remains the outcome taxonomy `figL5_outcome_taxonomy.csv`, which is
built from the 13k harvest and was full-sweep all along.)*

---

## §C — Campaign-level counts (stated explicitly)

- **Total valid route-evals n = 13,059** (was 1,648). **94.3% recovered from queue-`failed`
  jobs** (12,316 of 13,059; only 743 from cleanly-`completed` jobs).
- **Jobs executed = 2,835** (ALL terminal: 511 completed + 2,324 failed; 0 pending/never-ran —
  the sweep fully drained). **Route-evals per job ≈ 4.6.**
- **GPU-hours (both, labelled):**
  - **Compute ≈ 1,485 GPU-h** = Σ per-job walltime capped at the 1 h `JOB_TIMEOUT` (mean
    0.52 h/job; ceiling 2,835 h — passes).
  - **Occupancy ≈ 1,716 GPU-h** = Σ terminal-job (start→end) spans (mean 0.61 h, median 0.52 h
    — spans ≈ compute this run because there were **no outages**, unlike the original where
    spans were idle-contaminated). ≈ 16 GPUs × 108.6 h wall-clock (1,738) → ~85% duty cycle.
- **Server boots = 2,363** (worker-log, per node/gpu, 133–168/GPU) — **2,322 P4-clean** from the
  job-scoped SLURM `.out` (the ~41 difference is pre-P4 residue in the accumulated worker logs).
  Dominated by GL-segfault recoveries. 1.20 jobs/boot; 16.6% of per-job boots eliminated vs
  restart-per-job. **In `figL4_server_boots_current.csv` this is the `server_boots` column — NOT
  `relaunch_triggers_nolistener` (Σ=52), which is only the no-listener sub-path and undercounts ~45×
  (most boots follow a segfault). See "Bundle-file corrections" below.**
- **Coverage: 168 distinct town×weather cells (8 towns × 21 weathers), FULLY covered by every
  one of the 5 agents** (was 37 cells). Full factorial.

**Per-agent table (Table 3) — n=13,059:**

| agent | n | mean driving score | mean route-completion (distance) | Completed-status share | timeout share |
|---|---:|---:|---:|---:|---:|
| TCP | 2,515 | 66.8 | 80.8 | 53.4% | 38.0% |
| Roach | 3,304 | 61.8 | 87.5 | 76.5% | 10.6% |
| InterFuser | 1,238 | 56.6 | 71.8 | 50.2% | 40.6% |
| NEAT | 1,860 | 55.1 | 79.4 | 66.1% | 24.0% |
| CILRS | 4,142 | 24.6 | 54.1 | 21.0% | 29.9% |

> **Note (2026-12-23).** The control of TCP and CILRS differed from the original agents' in this sweep;
> what that did to their scores has not been measured. See *Changes to how the agents drive* in
> [`README.md`](README.md#changes-since-the-paper).

*(The two completion metrics are deliberately distinct and DIVERGE — e.g. TCP drives 80.8% of
the distance but only 53.4% of routes reach `Completed` status because it times out 38% of the
time.)*

**Infractions per 100 route-evals (feeds §7.2 signatures):**

| agent | red-light | layout-collision | off-road | vehicle-collision |
|---|---:|---:|---:|---:|
| Roach | **24.9** | 6.0 | 25.0 | 24.4 |
| CILRS | 16.4 | **44.4** | **54.8** | 17.9 |
| NEAT | 13.0 | 13.7 | 23.9 | 22.0 |
| InterFuser | 3.3 | 5.5 | 18.8 | 11.4 |
| TCP | 3.0 | 7.1 | 18.0 | 6.2 |

Signature reads: **Roach runs red lights** (24.9/100, up from 17.8); **CILRS layout-collision +
off-road heavy** (44.4 / 54.8) with only 21% Completed; **TCP times out** (38% share, lowest
infractions); **InterFuser is NOT infraction-free** anymore.

> **⚠ Comparability caveat for Table 3:** per-agent n differs up to 3× (CILRS 4,142 vs
> InterFuser 1,238) because faster agents finish more routes per timeout-capped job, so the
> *conditions actually scored* aren't identically distributed. Coverage is 168/168 cells for
> all agents, but eval density per cell varies. Means + the CILRS-vs-rest gap are solid; a
> load-bearing ranking should be condition-matched (per cell).

> **Repeated routes (2026-12-24).** The 27 route files hold 2,352 routes, but only 690 different ones,
> counted within each file, and a job drives the repeats too. The 13,059 evaluations are therefore 8,195
> different combinations of agent, file, weather and route. In 78 to 85% of the repeated combinations,
> depending on the agent, every repeat has the same score. With each combination counted once:
>
> | agent | combinations | mean driving score | mean route completion |
> |---|---:|---:|---:|
> | TCP | 1,575 | 64.2 | 78.2 |
> | Roach | 2,013 | 59.4 | 85.0 |
> | InterFuser | 978 | 53.3 | 71.9 |
> | NEAT | 1,199 | 49.1 | 75.0 |
> | CILRS | 2,430 | 25.1 | 44.9 |

> **Agents compared under the same conditions (2026-12-24).** Differences in driving score on the
> combinations of file, weather and route that both agents of a pair drove (repeats averaged, simulator
> crashes left out, 95% intervals from a bootstrap over routes):
>
> | | Roach | InterFuser | NEAT | CILRS |
> |---|---:|---:|---:|---:|
> | **TCP −** | +7.3 [+2.4, +12.5] | +2.9 [−2.3, +8.3] | +9.3 [+3.5, +15.7] | +36.8 [+30.0, +43.8] |
> | **InterFuser −** | +4.4 [−4.0, +12.6] | | +7.7 [−0.4, +16.0] | +32.1 [+21.8, +42.1] |
> | **Roach −** | | | +3.4 [−2.3, +9.5] | +30.2 [+24.3, +36.1] |
> | **NEAT −** | | | | +23.6 [+15.4, +32.2] |
>
> So CILRS is last, and TCP scores above Roach and NEAT. The other differences can be chance, and
> InterFuser is not shown to be behind Roach, as Table 3 suggests: on the 857 combinations that all five
> agents drove, the means are TCP 62.3, InterFuser 59.6, Roach 55.1, NEAT 51.9 and CILRS 27.5. By completed
> routes the order is another one: there Roach finishes 74%, NEAT 63%, InterFuser 53%, TCP 50% and CILRS 16%.

---

## §B — Analysis outputs (on the refreshed harvest)

**B1 · difficulty_validation --per-route** (Table 2 / §6.2): scalar difficulty vs `score_composed`,
per-route, n=13,059.

| population | n | Spearman ρ | p |
|---|---:|---:|---:|
| pooled | 13,059 | **+0.443** | <1e-4 |
| cilrs | 4,142 | +0.531 | <1e-4 |
| neat | 1,860 | +0.447 | <1e-4 |
| roach | 3,304 | +0.396 | <1e-4 |
| interfuser | 1,238 | +0.356 | <1e-4 |
| tcp | 2,515 | +0.294 | <1e-4 |

Component (pooled): route +0.353, **scenario +0.488**, weather −0.075. → the scalar's
positive sign is the degenerate geometry/scenario terms; only weather has the (weakly) correct
sign. **Does not support the prune assumption.**

> **Correction (2026-12-24): the p-values above are far too small.** They count every route as
> independent. All routes of a file share one difficulty value, though, and files also differ in how
> well they go for other reasons, such as the town. In simulated campaigns of this size in which
> difficulty had no effect, 40 to 80% of such p-values were below 0.05. `tools/difficulty_validation.py`
> now shuffles the difficulties among route files and weathers and counts how often chance gives as
> strong a correlation (999 deals). In simulations without an effect 0 to 10% of these p-values are below
> 0.05, and failure rates that rise clearly with difficulty were found in 90 to 98%. The weather part is
> compared within each agent and route, because the sweep did not drive the same routes in every weather.
> For this sweep, with 27 route files (22 without the crashes, which are all of the drives in Town06 and
> Town10HD):
>
> | population | ρ as above, p | ρ (p) with today's scenario files, crashes left out |
> |---|---:|---:|
> | pooled | +0.443, p = 0.13 | +0.225 (0.50) |
> | cilrs | +0.531, p = 0.14 | +0.247 (0.53) |
> | neat | +0.447, p = 0.14 | +0.255 (0.47) |
> | roach | +0.396, p = 0.17 | +0.196 (0.55) |
> | interfuser | +0.356, p = 0.17 | +0.176 (0.60) |
> | tcp | +0.295, p = 0.25 | +0.101 (0.70) |
> | route part, pooled | +0.345, p = 0.34 | +0.345 (0.37) |
> | scenario part, pooled | +0.489, p = 0.10 | +0.394 (0.31) |
> | weather part on the same routes, pooled | −0.104, **p = 0.002** | −0.106 (**0.002**) |
> | … cilrs | −0.203, **p = 0.001** | −0.206 (**0.001**) |
> | … roach | −0.145, **p = 0.001** | −0.147 (**0.001**) |
> | … tcp | −0.038, p = 0.23 | −0.039 (0.23) |
> | … neat | −0.034, p = 0.43 | −0.035 (0.42) |
> | … interfuser | −0.029, p = 0.48 | −0.031 (0.48) |
>
> The route part was +0.353 above because files of the same difficulty were given different ranks.
> The last column is what the tool gives now (n = 12,534): the scenario files of Town07 and Town10HD held
> triggers of Town02 during the sweep and have been replaced since, and simulator crashes say nothing about
> an agent's driving. **Only the small weather effect, with worse scores in harder weather, can be told
> from chance, and only for CILRS and Roach.** Neither the positive sign for all agents nor one for a single
> agent is established. The conclusion stays: this score gives no reason to leave out conditions.

**B2 · sensitivity_matrix** (§6.4 + the §6.3 λ table, EDITS #7): per-agent noisy-OR λ, 95% CIs.
`illum_dark` **identified + significant for all 5 agents**; `road_water`, `cloud` also
significant; `geom`/`scen` confounded (r≈0.96), `precip`/`fog` n.s.

| agent | λ(illum_dark) [95% CI] | λ(road_water) | λ(cloud) |
|---|---|---|---|
| CILRS | **1.07 [0.81, 1.33]** | 0.85 | 1.05 |
| InterFuser | **0.61 [0.35, 0.88]** | 0.39 | 0.48 |
| NEAT | **0.58 [0.38, 0.79]** | 0.15 | 0.24 |
| TCP | **0.47 [0.30, 0.63]** | 0.33 | 0.39 |
| Roach | **0.46 [0.29, 0.63]** | 0.19 | 0.22 |

Illumination sensitivity is ordered weak-baseline-first: CILRS ≫ InterFuser ≈ NEAT > TCP ≈
Roach. Full table written to `paper_artifacts/sensitivity_matrix.md`.

> **Correction (2026-12-23): the table above does not show an effect of darkness.** The fitted model
> had no constant term. In clear daylight, where every weather axis is close to 0, it left hardly any
> room for failures, and so it spread each agent's general failure rate over the axes. For simulated
> campaigns with the sample sizes and failure rates of the five agents, and the same failure rate in
> every weather, it called `illum_dark` significant in 200 of 200 agent fits. With a constant, it did
> so in 0 of 1,000. The significance and the order of the agents are therefore withdrawn.
>
> The July version of the tool, run on the harvest again, reproduces the table exactly. With a
> constant λ₀ in the model, the same harvest gives (`python3 tools/sensitivity_matrix.py --csv <harvest>`;
> weather axes only; simulator crashes left out):
>
> | agent | n | λ₀ | λ(illum_dark) [95% CI] | λ(fog) [95% CI] |
> |---|---:|---:|---|---|
> | CILRS | 4,037 | 1.40 | 0.00 [−0.89, 0.89] | 0.00 [−1.00, 1.00] |
> | InterFuser | 1,133 | 0.60 | 0.00 [−0.34, 0.34] | 0.02 [−0.42, 0.46] |
> | NEAT | 1,755 | 0.32 | 0.05 [−0.15, 0.25] | 0.00 [−0.26, 0.26] |
> | TCP | 2,410 | 0.57 | 0.01 [−0.46, 0.48] | 0.06 [−0.44, 0.55] |
> | Roach | 3,199 | 0.14 | 0.09 [−0.11, 0.30] | 0.16 [−0.12, 0.44] |
>
> No weight is significant for any agent, `precip`, `road_water` and `cloud` included. The intervals allow
> for routes and weathers that are hard for other reasons than these axes (since 2026-12-24). Before, every
> drive counted as independent, and Roach's `fog` came out as significant ([0.02, 0.30]). It is above 0 only
> in the night presets, so this sample cannot tell fog from darkness anyway. Counting simulator crashes as
> failures and adding July's geometry and scenario axes, as in the table above, gives the same picture.
> The cloudiness of three sunset weathers was wrong in `tools/weather_axes.py` until 2026-12-24. The table
> here has the right one, which moved no number by more than 0.05; the July table above has the wrong one.
>
> *NEAT on L40S (added 2026-12-24).* The harvest of its August campaign (3,027 evaluations, 2,880 of them
> driving outcomes) gives λ₀ = 0.31 [0.15, 0.47] and `illum_dark` 0.00 [−0.15, 0.15]; `precip` is 0.11
> [−0.05, 0.26], and `road_water`, `cloud` and `fog` are 0.00 with intervals of up to ±0.19. The 0.50
> [0.35, 0.66] quoted in [`README.md`](README.md#l40s-cross-hardware-run) came from the July model, which had
> no constant, counted simulator crashes as failures and had axes for the routes as well. Leaving out only
> the constant gives 0.23 [−0.12, 0.57].
>
> The failure shares show the same without a model (driving outcomes of the same harvest; intervals
> from a bootstrap over routes):
>
> | agent | noon | sunset | night | night − noon on the same routes [95% CI] | first route of each file: noon → night |
> |---|---:|---:|---:|---:|---:|
> | CILRS | 84.5% | 78.7% | 73.2% | −6.4 points [−11.2, −1.9] | 90.9% → 95.5% |
> | InterFuser | 45.0% | 45.2% | 45.1% | +1.8 [−9.1, +12.6] | 50.6% → 43.1% |
> | NEAT | 26.8% | 32.6% | 30.8% | +4.6 [+0.5, +8.9] | 34.4% → 33.8% |
> | TCP | 44.2% | 42.2% | 46.4% | +7.6 [+1.6, +13.5] | 53.9% → 57.8% |
> | Roach | 15.0% | 18.1% | 30.3% | +13.1 [+7.5, +18.9] | 14.9% → 35.1% |
>
> Only Roach clearly fails more often at night. NEAT and TCP show small differences on the same
> routes. On the first route of each file NEAT's is gone (−0.6 points [−6.5, +5.2]), while for TCP
> these routes are too few to tell (+3.9 [−8.4, +15.6]; n = 153–154 per cell). That column matters
> because many July jobs were ended before their file was finished ([`README.md`](README.md), *Changes
> since the paper*), which can make the later routes on record a selection; a first route cannot be
> lost that way.
>
> The driving score does fall at night on the same routes, by a few points: Roach −7.9
> [−10.7, −5.2], CILRS −5.0 [−7.1, −2.9], TCP −3.1 [−5.5, −1.0]; for InterFuser (−4.6
> [−10.2, +0.6]) and NEAT (−1.6 [−5.2, +1.9]) the sample does not settle it. On first routes alone,
> the drop holds for Roach (−8.2 [−18.4, −0.7]) and CILRS (−6.5 [−14.2, −1.5]).
>
> NEAT's L40S campaign, evaluated in the same way, shows no more failures at night: 26.2% at noon, 30.7%
> at sunset, 27.3% at night, and −0.1 points [−3.6, +3.6] from noon to night on the same 145 routes. The
> driving score is the same, too (+0.6 [−2.6, +4.0]). On the first route of each file (19 routes) it is
> lower at night (−6.0 [−11.0, −1.1]), without more failures (−1.0 [−5.3, +3.0]).
>
> *Each route counted once (added 2026-12-24).* The intervals above treat the repeats of a route (§C) as
> routes of their own. With the repeats averaged, night − noon on the same routes is:
>
> | agent | routes | failures, points | driving score |
> |---|---:|---:|---:|
> | CILRS | 116 | −2.2 [−7.4, +2.9] | −5.7 [−8.5, −3.2] |
> | InterFuser | 42 | −4.6 [−17.4, +7.8] | −3.8 [−9.4, +1.6] |
> | NEAT | 55 | +4.1 [−1.5, +10.5] | −0.1 [−4.6, +4.6] |
> | TCP | 75 | +4.3 [−2.9, +11.5] | −2.7 [−5.9, +0.0] |
> | Roach | 103 | +14.4 [+8.2, +21.0] | −9.1 [−12.9, −5.7] |
> | NEAT on L40S | 88 | −0.7 [−5.8, +4.1] | +1.4 [−2.8, +5.8] |
>
> Roach's extra failures at night stand, and so do the lower scores of Roach and CILRS. They are not due to
> single weathers either: of all 3,432 ways to divide the 14 weathers of noon and night into two halves, none
> gives a larger difference. Whether the failures of NEAT, TCP and CILRS change at night is open.
>
> **All night runs of this sweep were driven with the headlights off.** The evaluator looked for the
> sun in the route file, which names no weather, and so always assumed day (*Headlights* in
> [`README.md`](README.md#changes-since-the-paper)). Every comparison of noon and night here is one
> with driving in the dark without lights.

**B3 · difficulty_model_comparison (AUC)** (§6.3 / abstract): **run at FULL n = 13,059** (the tool was
vectorized — route-difficulty parse memoized by route file; now 4m56s vs previously non-terminating,
verify #27). 5-fold CV, predicting failure:

| model | AUC @ full 13,059 | (3.3k subsample) | AUC @ old 1.6k |
|---|---:|---:|---:|
| scalar difficulty | **0.456** | 0.464 | 0.53 |
| illumination + geometry (multi-axis) | **0.523** | 0.527 | 0.62 |

Multi-axis beats scalar on held-out **log-loss 6/6 agents**, AUC 5/6. Two readings: (a) the scalar
AUC is **below 0.5** — confirming B1's "backwards" (its correlation is positive); (b) the multi-axis
AUC also dropped (0.62→0.52) because the balanced set is harder and, per P2, a real slice of outcomes
are seed-noise — so **the ceiling holds and the achievable AUC is lower on the full-difficulty set**,
strengthening the irreducible-stochasticity reading. The full-n numbers confirm the subsample (Δ ≤
0.01), so **the §6.3 subsample caveat can be dropped**.

> **Correction (2026-12-23).** Both models were fitted without a constant term (see B2), and both
> predicted held-out failures worse than the plain mean failure rate, in all six groups (all agents,
> log-loss: mean rate 0.693, scalar 0.859, multi-axis 0.734; lower is better). "Beats scalar on
> log-loss 6/6" therefore compares two models that fit badly. With a constant, on the same folds and
> inputs, the three are nearly equal (0.693, 0.691, 0.689), and the AUC hardly changes (scalar 0.457,
> multi-axis 0.516). **Neither model predicts failures noticeably better than the mean rate.** The
> multi-axis model gains most for CILRS (log-loss 0.514 → 0.495, AUC 0.61) and Roach (0.545 → 0.532,
> AUC 0.59).
>
> These folds split the runs of one route between training and test data. Since 2026-11-30 the tool
> holds out whole routes. Run that way, with a constant and the weather axes only, it finds no gain
> over the mean rate for all agents together (0.697 against 0.696), and a small one for Roach (0.515
> against 0.521).

**B4 · per-route density vs score** (Spearman, n=12,343 matched):

| feature | ρ (13k) | ρ (1.6k) |
|---|---:|---:|
| `n_distinct_junctions` | **−0.254** | −0.295 |
| `junctions_per_km` | −0.117 | +0.02 |
| `heading_deg_per_km` | −0.016 | −0.186 |
| `path_len_m` | +0.038 | −0.02 |

`n_distinct_junctions` remains the real per-route difficulty axis; curvature collapsed to ~0 on
the balanced set.

> **Note (2026-12-24).** These correlations also count repeated routes several times (§C), and no p-values
> were computed for them. Whether −0.254 can be told from the differences among the eight towns is
> therefore not known. The reconstructed routes it needs (`route_map_density.csv`) are not in the repository.

**B5 · P1b triad**: not re-grown as a dedicated experiment (the sweep re-ran the `_illum` routes
at all 21 weathers/seed 2000; the weather-0/1/14 subset could be recomputed but the dedicated
n=4/cell triad result stands — the Table 4 small-n caveat does **not** lift yet).

**B6 · P2 repeats**: not grown — P2's 12-seed study is a separate dataset (seeds 3001–3012, in
`_rep*` dirs); the sweep added no new seeds. §6.3 seed paragraph stays (12 seeds; 22/24; s.d. 33).

---

## §D — Run-conditions facts (one line each)

- **Nodes:** original **pod09 + pod17** (post-admin-reboot), 16 A100. No replacements/mix.
- **Sharded sensor writer under sustained load: YES — ran clean for the full 4.5 days.** Every
  route dir carries `shard_manifest.json` + `shards/`. **WekaFS fence / drain / D-state events:
  ZERO** on pod09/17 for the whole run; **0 GPUs parked**; SLURM job reached a clean `COMPLETED`
  (not `NODE_FAIL`). Run duration **108.6 h (4d 12h 37m)**. → **§4.3 upgrades from "not yet
  validated"; EDITS #24 closes.**
- **GL segfaults:** ~1,300–1,900 `Signal 11` events absorbed over the run (~130–165/GPU, ≈ the
  2,363 boots) — the host GL instability persists but is fully recovered; consistent with §4.3/§8.

---

## §E — Provenance

- **Seed split: all 13,059 evals are `RUN_SEED=2000`** (uniform — the sweep used the fixed
  campaign seed). The P2 seed-varied study (12 seeds 3001–3012) is a **separate** dataset in the
  `_rep*` dirs, not in this harvest. → §8's per-seed caveat **simplifies**: the main dataset is
  homogeneous; no pre/post-P2 mixing (EDITS #19 — reword to "the campaign is single-seed; a
  dedicated 12-seed study (§6.3) probes seed variance separately").
- **Units labelled:** "jobs" = executed (2,835, all terminal). "GPU-hours" split into **compute
  (1,485)** vs **occupancy (1,716)**, both stated.
- **Physical-ceiling checks:** 2,835 jobs × 1 h cap = 2,835 GPU-h ceiling; compute 1,485 < ceiling
  ✓. n=13,059 over 2,835 jobs = 4.6 evals/job (plausible) ✓.
- **Supersession:** these numbers supersede `PAPER_OFFLINE_ANALYSIS_2026-07-15.md` (log in
  EDITS.md). Where the 07-15 doc disagrees, the data-built export here wins.
