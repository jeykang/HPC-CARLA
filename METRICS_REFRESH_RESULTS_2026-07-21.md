# Metrics refresh — results from the finished full sweep

*Answers the METRICS_REFRESH_REQUEST against the completed 2,835-job stratified sweep
(job 167271, pod09+pod17, 2026-07-16→07-21). Harvest snapshot: **2026-07-21**. The
data-built numbers here **supersede** `PAPER_OFFLINE_ANALYSIS_2026-07-15.md` (1,648/86%).
All physical-ceiling checks pass (see §E).*

**The bundle (§A)** is `paper_figures_data_260721/` — same file names/schema as the 07-15
bundle **plus the new `seed` column** on `per_route_results.csv`. Regenerate with
`tools/harvest_results.py` → `tools/figure_data_export.py`.

> **Town06, Town07 and Town10HD say nothing about the agents (2026-12-24, with new evidence of 2026-12-26).**
> The pipeline added only their `Maps` files to the simulator: it laid the folder `carla_maps/` over the `Maps` of
> the official image, which lacks the meshes of their roads. On the L40S cluster, in the same episodes, TCP scored
> about 81 points more in the three towns, but no more in Towns 01 to 05
> ([`README.md`](README.md#l40s-cross-hardware-run)).
>
> **Town07 had no roads.** All its 2,865 route evaluations, 22% of the sweep, score about 0 (mean 0.1), for
> every agent, although 1,115 of them are marked `Completed`. In 2,831 of them the car counts as driven outside
> the lanes of its route, nearly always all the way: that rule measures the distance to the nearest lane in three
> dimensions, so a car metres below the road is always outside. A saved result file (TCP,
> `routes_town07_tiny.xml`, weather 9) shows where the cars were:
>
> - On routes 5 and 10 the car stood in the middle of its lane, where the road lies at z = 0.00 m according to
>   CARLA's own map file. Within a second it hit bare ground at z = −2.90 m, without having moved sideways.
> - On route 0, after 57 m, the car was at z = −3.97 m, below a road at z = 0.00 m.
> - From the start point of routes 5 and 10 the sweep has 229 drives, by all five agents and in all 21 weathers.
>   Each has exactly one collision with the layout, and they score 0.0 on average.
>
> **In Town06 and Town10HD the simulator very probably crashed while it loaded the town.** All 525 jobs there have
> one record, `Simulation crashed` on the first route of the file, before any driving. Afterwards the simulator was
> gone, as two numbers of the sweep show. It started 2,322 servers for 2,324 failed jobs, so nearly every failed job
> cost a server, these 525 included. And after 526 of the failed jobs the next one started after about 40 s, after
> the others after 18 s: July's scheduler waited 20 s longer when it found the port of the server closed. A
> simulator that does not have a map says so at once and lives on. July's scheduler then starts the next job within
> a second, on the same server. *(Until 2026-12-26 this note took the records for missing maps, `map not found`.)*
>
> One incomplete installation can do both. With the real CARLA 0.9.10.1, without graphics, each of the towns 01 to
> 05 was loaded with its `Maps` files but without the other files that only this town uses. Town01, 02, 04 and 05
> loaded without a message. Town03 crashed the simulator, for lack of a single mesh, that of a traffic light. With
> this Town03, July's own code wrote the same record as in Town06 and waited the same 20 s before the next job.
>
> The worker logs of the sweep would confirm it for Town06 and Town10HD. This counts the errors by route file, and
> only reads. (In July's logs the lines with a job's route can stand after its error, so it goes job by job.)
>
> ```bash
> awk '/^Route: /{r=$2} /^RuntimeError/{e=substr($0,1,60)} /^\[worker\] job/{if(e && r~/town(06|07|10)/) n[r"  "e]++; r=e=""} END{for(k in n) print n[k], k}' logs/worker_*.log
> ```
>
> `failed to connect to newly created map` or `time-out of …` means that the simulator crashed while it loaded the
> town, `map not found` that it did not have the town.
>
> July's tables below include Town07. **The dated notes use Towns 01 to 05 only:** 9,669 evaluations, since
> Town06 and Town10HD have nothing but simulator crashes. This leaves Town07 out of a harvest:
>
> ```bash
> awk -F, 'NR == 1 || $3 != "07"' per_route_results.csv > per_route_results_no07.csv
> ```

---

## ⚑ Claims that CHANGE with the balanced 13k data (prose gating)

1. **Scalar difficulty is now *backwards*, not just washed out.** Pooled per-route Spearman
   vs `score_composed` went **0.04 (n=1648) → +0.443 (n=13059)** — positive/wrong-signed,
   driven by the scenario term (+0.488). All 5 agents positive. TCP's positive sign persists
   *and is no longer special*. Stronger anti-evidence for the scalar than before.
   **Withdrawn on 2026-12-24:** the positive sign came from Town07's zeros. On Towns 01 to 05 the score has the
   expected sign (ρ = −0.13, p = 0.29); see the correction under B1.
2. **The per-agent λ table can finally enter §6.3 (EDITS #7).** `illum_dark` is now
   **identified AND significant for all 5 agents** (was 0/35 significant at n=1648).
   **Withdrawn on 2026-12-23:** the fit had no constant term; see the correction under B2.
3. **"InterFuser has zero infractions" is no longer true.** On the balanced set InterFuser
   shows 3.3 red-light / 5.5 layout-collision / 11.4 vehicle-collision / 18.8 off-road per 100
   evals. Drop the zero-infraction claim (it was an easy-condition artifact).
   **Corrected on 2026-12-24:** nearly all of the red lights and most of the off-road cases are from Town07. On
   Towns 01 to 05 it is 0.2 / 5.2 / 11.7 / 5.7.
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
   **Confirmed on 2026-12-24:** −0.47 among the routes of the same town (p = 0.001), and for every agent; see B4.

---

## Bundle-file corrections (Fig 7 un-scoping — verify items #26)

Two bundle files were re-exported after the first pass; **both are corrected in the shipped
bundle and in `tools/figure_data_export.py`:**

- **`figL4_server_boots_current.csv`** — was NOT stale, but its schema invited a misread: the boot
  count lives in the (former) `healthy`/`launch_attempts` columns (Σ=**2,363**), while
  `relaunch_triggers` (Σ=52) is only the no-listener sub-path *(2026-12-26: left over from earlier runs; the
  message it counts, `no listener`, was removed from the code on 2026-07-07)*. **Fixed schema:** primary column
  renamed **`server_boots`** (= 2,363; P4-clean 2,322), with `relaunch_triggers_nolistener` kept
  clearly secondary. Fig 7b plots `server_boots`. → **unscoped to the full sweep.**
- **`figL5_exceptions_from_logs.csv`** — the worker logs **accumulate across runs** (no per-line
  timestamps), so the raw tally mixed the original campaign (AgentError 100 / ValueError 50 /
  Timeout 5 are pre-P4 residue) with P4 (only RuntimeError grew, 37→565). **Fixed:** the exporter
  now subtracts a prior-run baseline (`EXC_BASELINE` env). Full-sweep-attributable exceptions:
  **RuntimeError 528, AttributeError 1, all others 0** — i.e. the sweep's failures are
  CARLA/infra (timeouts, GL), **not agent-code** (0 new AgentErrors over 13k evals — a clean Fig 7a
  story). The CSV now carries `count_full_sweep`, `count_cumulative`, and a `note`. → **unscoped.**
  *(2026-12-26: "timeouts, GL" was a guess. The harvest has 525 simulator crashes, all of them in Town06 and
  Town10HD, so most of the 528 very probably say `failed to connect to newly created map`: see the note at the
  top, which also has a command to look it up.)*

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

> **Without Town07 (2026-12-24).** The same table on Towns 01 to 05:
>
> | agent | n | mean driving score | mean route completion | Completed | timeout |
> |---|---:|---:|---:|---:|---:|
> | TCP | 2,021 | 83.2 | 86.9 | 62.9% | 33.4% |
> | Roach | 2,600 | 78.6 | 93.7 | 84.7% | 9.6% |
> | InterFuser | 954 | 73.4 | 78.7 | 60.4% | 38.8% |
> | NEAT | 1,402 | 73.2 | 82.9 | 69.0% | 25.7% |
> | CILRS | 2,692 | 37.8 | 49.2 | 17.1% | 35.5% |
>
> Most time-outs belong to routes with a traffic light. In the `_tiny` files, TCP ran out of time in 7% of the
> evaluations without a light on the route and in 40% of those with one (InterFuser 18% and 39%, NEAT 0% and
> 33%, Roach 0% and 11%, CILRS 13% and 43%). The Leaderboard allows 5 s and 0.8 s for every metre of the route,
> which is 33 s for 35 m.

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

> **Without Town07 (2026-12-24).** The infractions per 100 evaluations on Towns 01 to 05:
>
> | agent | red-light | layout-collision | off-road | vehicle-collision |
> |---|---:|---:|---:|---:|
> | Roach | 27.6 | 5.1 | 8.7 | 18.3 |
> | CILRS | 21.1 | 57.8 | 35.1 | 7.8 |
> | NEAT | 12.9 | 15.1 | 6.6 | 19.8 |
> | InterFuser | 0.2 | 5.2 | 5.7 | 11.7 |
> | TCP | 1.2 | 6.6 | 3.7 | 6.7 |

> **⚠ Comparability caveat for Table 3:** per-agent n differs up to 3× (CILRS 4,142 vs
> InterFuser 1,238) because faster agents finish more routes per timeout-capped job, so the
> *conditions actually scored* aren't identically distributed. Coverage is 168/168 cells for
> all agents, but eval density per cell varies. Means + the CILRS-vs-rest gap are solid; a
> load-bearing ranking should be condition-matched (per cell).

> **Repeated routes (2026-12-24).** The 27 route files hold 2,352 routes, but only 690 different ones,
> counted within each file, and a job drives the repeats too. The 13,059 evaluations are therefore 8,195
> different combinations of agent, file, weather and route, and the 9,669 of Towns 01 to 05 are 6,247. In 66 to
> 85% of the repeated combinations there, depending on the agent, every repeat has the same score. With each
> combination counted once, on Towns 01 to 05:
>
> | agent | combinations | mean driving score | mean route completion |
> |---|---:|---:|---:|
> | TCP | 1,242 | 81.4 | 86.6 |
> | InterFuser | 701 | 74.4 | 81.4 |
> | Roach | 1,622 | 73.8 | 93.0 |
> | NEAT | 879 | 67.0 | 80.8 |
> | CILRS | 1,803 | 33.7 | 44.0 |

> **Agents compared under the same conditions (2026-12-24).** Differences in driving score on the
> combinations of file, weather and route that both agents of a pair drove (Towns 01 to 05, repeats averaged,
> 95% intervals from a bootstrap over routes):
>
> | | Roach | InterFuser | NEAT | CILRS |
> |---|---:|---:|---:|---:|
> | **TCP −** | +8.8 [+2.8, +14.7] | +3.6 [−2.9, +10.5] | +11.7 [+4.5, +19.5] | +43.8 [+36.9, +50.7] |
> | **InterFuser −** | +5.4 [−5.2, +15.5] | | +9.6 [−0.5, +19.9] | +40.0 [+28.3, +51.2] |
> | **Roach −** | | | +4.3 [−3.0, +12.0] | +36.5 [+30.4, +42.6] |
> | **NEAT −** | | | | +29.5 [+19.4, +39.6] |
>
> So CILRS is last, and TCP scores above Roach and NEAT. The other differences can be chance, and
> InterFuser is not shown to be behind Roach, as Table 3 suggests: on the 685 combinations that all five
> agents drove, the means are TCP 77.9, InterFuser 74.6, Roach 69.0, NEAT 65.0 and CILRS 34.4. By completed
> routes the order is another one: there Roach finishes 80%, NEAT 62%, InterFuser 60%, TCP 58% and CILRS 15%.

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

> **Correction (2026-12-24): the positive sign came from Town07, and the p-values above are far too small.**
> The model rates Town07's route files as easy, and they all score 0 (see the top of this document). That alone
> turned the sign around.
>
> The p-values count every route as independent. All routes of a file share one difficulty value, though, and
> files also differ in how well they go for other reasons, such as the town. In simulated campaigns of this size
> in which difficulty had no effect, 40 to 80% of such p-values were below 0.05. `tools/difficulty_validation.py`
> now shuffles the difficulties among route files and weathers and counts how often chance gives as
> strong a correlation (999 deals). In simulations without an effect 0 to 10% of these p-values are below
> 0.05, and failure rates that rise clearly with difficulty were found in 90 to 98%. The weather part is
> compared within each agent and route, because the sweep did not drive the same routes in every weather.
> For Towns 01 to 05 the tool gives (n = 9,669, 20 route files):
>
> | population | Spearman ρ | p | Pearson r | p |
> |---|---:|---:|---:|---:|
> | pooled | −0.126 | 0.29 | −0.290 | **0.008** |
> | cilrs | −0.208 | 0.21 | −0.286 | 0.07 |
> | neat | −0.060 | 0.76 | −0.252 | 0.23 |
> | roach | −0.124 | 0.36 | −0.416 | **0.003** |
> | interfuser | −0.144 | 0.55 | −0.282 | 0.20 |
> | tcp | −0.227 | **0.04** | −0.297 | **0.01** |
> | route part, pooled | −0.038 | 0.79 | −0.275 | **0.02** |
> | scenario part, pooled | −0.144 | 0.26 | −0.291 | **0.01** |
> | weather part on the same routes, pooled | −0.116 | **0.002** | −0.129 | **0.001** |
> | … cilrs | −0.260 | **0.001** | −0.226 | **0.001** |
> | … roach | −0.159 | **0.001** | −0.201 | **0.001** |
> | … tcp | −0.042 | 0.23 | −0.055 | 0.10 |
> | … neat | −0.041 | 0.40 | −0.017 | 0.70 |
> | … interfuser | −0.031 | 0.51 | −0.037 | 0.44 |
>
> **The score is not backwards.** It tells the five `_long` files (difficulty 38 to 73, mean scores 19 to 49)
> from all others (2 to 8, mean scores 16 to 100). Among those others it says nothing, so the ranks show little.
> Harder weather goes with lower scores, which is shown for CILRS and Roach. With Town07 in the data, the pooled
> +0.443 has p = 0.13, not < 1e-4. The conclusion stays: this score gives no reason to leave out conditions.
> The number of junctions on a route says much more (B4).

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
> constant λ₀ in the model, Towns 01 to 05 give (`python3 tools/sensitivity_matrix.py --csv <harvest>`;
> weather axes only; simulator crashes left out):
>
> | agent | n | λ₀ | λ(illum_dark) [95% CI] | λ(fog) [95% CI] |
> |---|---:|---:|---|---|
> | CILRS | 2,692 | 1.66 | 0.00 [−0.55, 0.55] | 0.33 [−0.50, 1.17] |
> | InterFuser | 954 | 0.49 | 0.00 [−0.33, 0.33] | 0.10 [−0.32, 0.52] |
> | NEAT | 1,402 | 0.33 | 0.04 [−0.18, 0.27] | 0.00 [−0.31, 0.31] |
> | TCP | 2,021 | 0.46 | 0.00 [−0.45, 0.45] | 0.00 [−0.45, 0.45] |
> | Roach | 2,600 | 0.09 | 0.11 [−0.09, 0.30] | 0.03 [−0.23, 0.29] |
>
> No weather axis is significant for any agent, `precip`, `road_water` and `cloud` included, and none is with
> Town07 either. The intervals allow for routes and weathers that are hard for other reasons than these axes.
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
> The failure shares show the same without a model (Towns 01 to 05; intervals from a bootstrap over routes):
>
> | agent | noon | sunset | night | night − noon on the same routes [95% CI] | first route of each file: noon → night |
> |---|---:|---:|---:|---:|---:|
> | CILRS | 83.0% | 80.3% | 85.6% | +1.2 points [−2.1, +4.6] | 90.0% → 95.0% |
> | InterFuser | 37.7% | 39.7% | 41.7% | +6.0 [−5.3, +17.1] | 46.4% → 37.9% |
> | NEAT | 27.6% | 34.5% | 31.4% | +3.9 [−0.6, +8.9] | 32.1% → 30.0% |
> | TCP | 37.8% | 37.3% | 36.2% | +3.4 [−2.2, +9.0] | 50.0% → 53.6% |
> | Roach | 10.2% | 14.8% | 21.7% | +12.5 [+7.3, +18.2] | 7.1% → 28.6% |
>
> Only Roach is shown to fail more often at night, also on the first route of each file (+21.4 points
> [+9.3, +35.7]; 20 routes, n = 139–140 per cell). That column matters because many July jobs were ended before
> their file was finished ([`README.md`](README.md), *Changes since the paper*), which can make the later routes
> on record a selection; a first route cannot be lost that way.
>
> The driving score does fall at night on the same routes, by a few points: Roach −9.8
> [−13.1, −6.8], CILRS −7.1 [−10.0, −4.2], TCP −4.0 [−6.9, −1.3]; for InterFuser (−5.4
> [−11.9, +0.7]) and NEAT (−2.0 [−6.6, +2.6]) the sample does not settle it. On first routes alone,
> the drop holds for Roach (−9.0 [−20.1, −0.8]) and CILRS (−7.2 [−15.9, −1.8]).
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
> | CILRS | 93 | +1.8 [−2.4, +6.1] | −7.0 [−10.3, −3.8] |
> | InterFuser | 34 | −0.2 [−13.4, +13.1] | −4.5 [−11.5, +2.3] |
> | NEAT | 44 | +2.1 [−4.1, +8.3] | −0.1 [−5.9, +6.2] |
> | TCP | 61 | +1.0 [−6.4, +8.2] | −3.4 [−7.3, −0.1] |
> | Roach | 88 | +13.9 [+7.5, +20.6] | −10.6 [−14.9, −6.6] |
> | NEAT on L40S | 88 | −0.7 [−5.8, +4.1] | +1.4 [−2.8, +5.8] |
>
> Roach's extra failures at night stand, and so do the lower scores of Roach and CILRS. They are not due to
> single weathers either: of all 3,432 ways to divide the 14 weathers of noon and night into two halves, none
> gives a larger difference. Whether the failures of the other four change at night is open.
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

> **Correction (2026-12-24).** Both models were fitted without a constant term (see B2), and both
> predicted held-out failures worse than the plain mean failure rate, in all six groups (all agents,
> log-loss: mean rate 0.693, scalar 0.859, multi-axis 0.734; lower is better). "Beats scalar on
> log-loss 6/6" therefore compares two models that fit badly. The folds also split the runs of one route
> between training and test data, and the geometry axis was one value for a whole route file.
>
> Today the tool fits a constant and holds out whole routes. Given the table of
> `tools/route_map_density.py` (`--route-features`), it uses the junctions and scenario sites of each route
> as it is driven. On Towns 01 to 05 this gives, as log-loss and, in brackets, AUC:
>
> | | mean rate | scalar | weather only | weather, junctions and scenario sites |
> |---|---:|---:|---:|---:|
> | all agents | 0.690 | 0.686 (0.54) | 0.690 (0.53) | **0.675** (0.61) |
> | CILRS | 0.474 | 0.463 (0.55) | 0.473 (0.54) | **0.407** (0.73) |
> | Roach | 0.434 | 0.431 (0.55) | 0.434 (0.60) | **0.421** (0.65) |
> | NEAT | 0.658 | 0.657 (0.59) | 0.660 (0.50) | **0.625** (0.55) |
> | InterFuser | 0.700 | 0.714 (0.59) | 0.705 (0.49) | 0.687 (0.64) |
> | TCP | 0.682 | 0.696 (0.58) | 0.682 (0.47) | 0.716 (0.46) |
>
> **The weather alone predicts failures no better than the mean rate. What lies on the route does, for CILRS,
> Roach and NEAT.** With nine other divisions of the routes into folds, the last column was again better than the
> mean rate every time for all agents together, Roach and NEAT, and eight times for CILRS. For InterFuser it was
> once, for TCP never. The gain is moderate, and the AUC of all agents stayed between 0.59 and 0.62.
>
> So reading (b) falls. July's AUC of 0.52 came from the geometry axis: with one value for a whole route file it is
> 0.53 on Towns 01 to 05 as well, and with the junctions of each route it is 0.61 even with Town07.

**B4 · per-route density vs score** (Spearman, n=12,343 matched):

| feature | ρ (13k) | ρ (1.6k) |
|---|---:|---:|
| `n_distinct_junctions` | **−0.254** | −0.295 |
| `junctions_per_km` | −0.117 | +0.02 |
| `heading_deg_per_km` | −0.016 | −0.186 |
| `path_len_m` | +0.038 | −0.02 |

`n_distinct_junctions` remains the real per-route difficulty axis; curvature collapsed to ~0 on
the balanced set.

> **Confirmed on 2026-12-24, more clearly than above.** The routes were reconstructed again with the road networks
> in CARLA's official image. On Towns 01 to 05, each different route now counts once per agent and weather (5,781
> combinations of 140 routes), and the p-values come from dealing out the feature anew among the routes of
> the same town (999 times, so the smallest possible is 0.001). They cannot be due to differences among the towns:
>
> | agent | ρ of the junctions with the score | p | ρ beyond the length of the route | p |
> |---|---:|---:|---:|---:|
> | all agents | −0.47 | **0.001** | −0.24 | **0.001** |
> | CILRS | −0.75 | **0.001** | −0.41 | **0.001** |
> | Roach | −0.61 | **0.001** | −0.41 | **0.001** |
> | InterFuser | −0.41 | **0.008** | −0.17 | 0.22 |
> | NEAT | −0.34 | **0.014** | −0.14 | 0.35 |
> | TCP | −0.33 | **0.001** | −0.28 | **0.011** |
> | NEAT on L40S | −0.24 | **0.014** | −0.08 | 0.43 |
>
> **So the number of junctions on a route is a difficulty axis for every agent.** Longer routes pass more
> junctions (ρ = 0.86), but once the junctions are known, the length adds nothing (+0.01, p = 0.86). The number of
> scenario sites on the route does as well as the junctions (−0.45, p = 0.001). `junctions_per_km` now has the
> opposite sign (+0.35, p = 0.001), because the shortest routes have the highest rate. Curvature shows no effect
> (p = 0.57). In the failure model (B2), junctions and scenario sites go together so closely that their weights
> cannot be told apart, and only CILRS's weight of the junctions is significant (29.7 [0.6, 58.7]).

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
