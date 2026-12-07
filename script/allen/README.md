# Allen method

Implements Allen RJ, Rieger TR, Musante CJ (2016), *Efficient Generation and Selection of
Virtual Populations in Quantitative Systems Pharmacology Models*, CPT:PSP 5:140–146. The paper
PDF, the supplement, and the authors' reference MATLAB code are in `paper/`.

Last updated: 2026-09-15. The committed results (`results/`, `6667a55`) are a full
20k-restart run on Metworx with 16 threads, done 2026-09-15. It reproduced the 2026-09-14
laptop run bit-for-bit (same seed; `n_selected`, `beta`, `ks`, and every W1 column agree to
~1e-9), so the only column that changed is `core_minutes`. The figures are from the laptop
run and are therefore the same figures. `compare-methods.R` was rerun against it (`b93ee93`),
so `comp-table.tex` now shows Allen at 462 / 515 core-min (dense / sparse).

Headline numbers from that run:

| Scenario | `core_minutes` | `n_selected` | `ks` | `frac_saturated` | day-28 err | day-56 err |
|---|---|---|---|---|---|---|
| dense | 461.6 (16 thr, ~29 min wall) | 5074 | 0.462 | 0.61 | 3.7% | 4.8% |
| sparse | 514.8 (16 thr, ~32 min wall) | 5426 | 1.035 | 0.69 | 3.8% | 7.7% |

Sparse Allen is now the most accurate sparse method in `comp-table.tex` at day 28 (3.82% vs
SMC-ABC 4.33%, MAP 10.8%, GAN 18.2%) and second at day 56 (7.71% vs SMC-ABC 8.30%).

The run includes these changes (all made 2026-09-14, after review against the paper and
MATLAB):

* The box `L` is mean ± 3 sd instead of sample min/max (see "Deliberate deviations"). This is
  what moved the sparse results: day-56 error 10.7% → 7.7%, KS 1.32 → 1.04, and half the
  annealing cost per restart. Dense barely changed, as expected at 1000/arm.
* `select_vpop`'s beta search range is anchored on `maxsf = 1/max(P)` at both ends. The old
  range silently fell back to `[1, 10]` when MATLAB's formula came out inverted. See "Open
  items" for what the fit shows. `frac_saturated` is a new summary CSV column.
* The eval draws 1000 parameter sets once and uses the same 1000 in every arm.
* `truth` for the recovery figure is `params-test.rds`, matching `compare-methods.R`.
* `get_w1` errors on unequal sample sizes instead of silently truncating.
* `core_minutes` covers pool annealing *and* selection. It is machine-dependent: the same 20k
  job is 462 / 515 core-min on Metworx (16 threads) but 215 / 240 on a laptop (8 threads),
  with everything else identical. The other methods' timings in `comp-table.tex` were
  measured on Metworx, so only the Metworx numbers belong in the table. If you rerun on a
  laptop to iterate, do not commit its `allen-eval-summary.csv`.
* The 15 "example simulation" thetas are 15 different draws. A re-seeding bug made them one
  theta plotted 15 times.

This file covers
only Allen-specific content. The old cross-method RUV table and "MAP and SMC-ABC still evaluate
in-sample" section were removed after both were fixed on 2026-09-04
(`31b2365`/`b9f297e`/`9a732ff`).

## Files

| File | State |
|---|---|
| `allen_vpop_method.jl` | The algorithm: fit the box and target from data, anneal the plausible population, select the Vpop. Generic: it knows nothing about ODEs, dosing, or trial arms. It needs only a `simulate(theta) -> output vector` function and observed data as per-group matrices (see `box_and_target`). |
| `run_allen.jl` | Applies the method to the MAPK tumor model and this trial's data. Loops over both scenarios (dense/sparse) and saves everything. |
| `results/allen-eval-{samples,summary}.csv` | One row set per scenario, 2 total. `compare-methods.R` reads them. It globs on "summary"/"samples" in the filename, not exact names, but it requires specific columns. See "CSV schema" below. |
| `figures/1-initial-simulations-{dense,sparse}.png` | Pre-calibration sanity check: random thetas simulated as trajectories, overlaid on the observed data. One per scenario. Does not depend on RUV. |
| `figures/2-vpop-trajectories-{dense,sparse}-Allen.png` | Post-calibration: observed data, a sample of the plausible pool, and the selected Vpop, as tumor-size-over-time curves per arm. |
| `figures/3-parameter-recovery-{dense,sparse}-Allen.png` | Recovered `dmax`/`wOR` from the selected Vpop vs. the truth that generated the data. |
| `results/allen_fit.jld2` | Cache of the plausible pool and selection, keyed by scenario. Tracked in git like `results/allen-eval-*.csv`. Commit it after a real run so the expensive annealing result is backed up and shared across machines. See "Caching" below. |

## Running it

```bash
julia --project=. --threads=auto script/allen/run_allen.jl
```

or `include(...)` from a Julia REPL. The script runs both scenarios and writes everything. No
manual switching is required. Options are in the **Setup** cell:

* `SCENARIOS` — the (name, train file, param file) triples to loop over. Both dense and sparse
  run every time.
* `N_RESTART`, `K_NN`, `SEED` — annealing restart count, k for the kNN density estimate, RNG seed.
  See "Plausible pool size and selection size" below for how these interact.
* `SIGMA_RUV` — the RUV noise level added to the pool before selection. Set to `sqrt(0.01)`,
  the trial's actual generative sigma. See "Where noise enters" below.
* `RERUN` — `false` (default): load each scenario's most recent run from `results/allen_fit.jld2`
  if present, instead of recomputing. `true`: always recompute. There is no automatic staleness
  check. See "Caching" below.

### Caching

The two annealing stages (plausible pool and selection) are cached per scenario in
`results/allen_fit.jld2`. Annealing is the expensive part. Everything after it (the two
`savefig` plots, the CSV rows) reads only `pp_theta`/`pp_M`/`sel`/etc., so the output is
identical whether those came from a fresh run or the cache.

With `RERUN = false` (default), the script loads a scenario already in the cache as-is, no
matter what changed upstream. There is no check against `N_RESTART`, `SEED`, the data, or
anything else. Set `RERUN = true` by hand when you want a real recompute (new settings, edited
`allen_vpop_method.jl`, ...). Then set it back to `false` to iterate on plots against that run
without repeating the ODE-heavy annealing.

The cache is keyed only by scenario name (`"dense"`/`"sparse"`). Each recompute overwrites the
scenario's entry, so the file holds only the most recent run, never a history, and stays a
bounded size no matter how many times the script runs.

The file is tracked in git, not gitignored, so a real run's expensive result is backed up and
available on other machines via `git pull`. This is the same reasoning as for
`results/allen-eval-*.csv`. Every commit of it after a changed run is a multi-MB binary diff.
Commit it deliberately after a run worth keeping (as `78b32e8`/`fb11fec`/`6667a55` do), not after every
local experiment, or history grows for no reason. An earlier version of this section gitignored
the file to avoid that growth. That was reverted after `git pull` deleted a real run's cached
result on another machine: a second clone cannot tell untracking from deleting. See
`git log -- script/allen/results/allen_fit.jld2` for the history.

### CSV schema

`compare-methods.R` selects specific columns from these CSVs. If you remove one, the
cross-method table breaks even though the file itself loads fine.

* `allen-eval-summary.csv` needs: `method, scenario, core_minutes, w1_raw_Y28, w1_raw_Y56, w1_log_Y28, w1_log_Y56, fold_Y28, fold_Y56, pct_err_Y28, pct_err_Y56`.
* `allen-eval-samples.csv` needs: `method, scenario, arm, dmax, wOR, Y28, Y56`.

Both files carry a few extra diagnostic columns (`ruv_sigma`, `n_selected`, `beta`, `ks`) that
`compare-methods.R` does not read. This is harmless: it selects a named subset rather than
requiring an exact match.

## What the implementation does

1. **Load data.** `load_scenario` builds one observation matrix per arm (subjects x
   `[log Y28, log Y56]`). `box_and_target` (in `allen_vpop_method.jl`, generic data statistics)
   turns that into the plausible box `L` (mean ± 3 sd per column) and the target `f_D`. It
   stacks the 4 arms' `(mu, Sigma)` block-diagonally into one 8-D target, because selection
   makes one keep/drop decision per parameter set across all 4 arms at once: a plausible
   patient is one virtual patient dosed 4 ways, not 4 unrelated patients. The off-diagonal
   blocks are 0. The trial is parallel-group, so no subject's outcome is observed in more than
   one arm, and there is no data to estimate cross-arm correlation from.
2. **Build the simulator.** `make_calibration_simulator` wraps the ODE problem and dosing
   callbacks into `simulate(theta) -> M` (`simulate_calibration`), which is what
   `allen_vpop_method.jl` needs. A second function, `simulate_trajectory`, produces full
   time-course curves for plotting, not just the 2 calibration timepoints. Both share the
   `solve_arm` helper for the ODE solve.
3. **Sanity check.** Before fitting anything, simulate a handful of random parameter sets and
   plot them against the observed data (`1-initial-simulations-*.png`).
4. **Build the plausible population**, once per scenario, with bounded simulated annealing on
   Allen's box cost (`plausible_population`).
5. **Select a Vpop.** `inclusion_prob` + `select_vpop` choose a subset whose output distribution
   matches `f_D`. They tune a single global scale `beta` by annealing against a summed
   Kolmogorov-Smirnov statistic. The pool is first convolved with `SIGMA_RUV` noise, in a
   throwaway copy (the stored plausible pool stays noise-free), so the comparison to `f_D` is
   noisy-vs-noisy.
6. **Evaluate.** Draw 1000 parameter sets from the selected Vpop, with replacement. Take
   those same 1000 patients' noise-free outputs in each of the 4 arms. Compute W1
   (Wasserstein-1) against the held-out test set `sims-test.rds`, which is never used to fit
   `f_D` or the box `L`. W1 is pooled across arms, on equal-size samples (4000 vs 4000). This
   is the `w1_*_all` convention that `gan_eval.jl` computes and `compare-methods.R` reads.
   This step always reads the noise-free plausible pool. The paper's Vpops are never evaluated
   with added noise either. `core_minutes` is the wall-clock time of steps 4-5 together, times
   `Threads.nthreads()`. That is the same total-time-times-cores accounting that
   `02-methods-calibration.tex` states for the other methods. Selection is ~0.2% of it.

### Where noise enters (and where it doesn't)

RUV (the trial's measurement noise) touches only one of the four stages below. Everywhere
else, "noisy" or "noise-free" is fixed:

| Stage | What it uses | Noisy or noise-free? |
|---|---|---|
| 1. Fit target `f_D`/box `L` (`box_and_target`) | Trial `Y` (`load_scenario`'s `log Y28`/`Y56`) | **Noisy** |
| 2. Build plausible pool (`plausible_population`) | Simulator output `M` (`simulate_calibration`) | **Noise-free** |
| 3. Select Vpop (`inclusion_prob`/`select_vpop`) | A throwaway copy of `M`, convolved with `SIGMA_RUV`, vs. `f_D`/`L` from stages 1-2 | **Noisy vs. noisy** |
| 4. Evaluate (`W1` vs. held-out test set) | Noise-free `pp_M` vs. noise-free `sims-test.rds` `TUMOR` | **Noise-free** |

*Why out-of-sample, noise-free evaluation is the right design and not just a style choice:*
measurement noise is exogenous to whether a Vpop captures the true biology. Scoring against a
*noisy* test set would add variance from random noise draws on top of the quantity actually
measured: how well the method recovered the underlying generative distribution. The metric
would get noisier without getting more meaningful. This design only works because the data is
synthetic with a known ground truth (the same reason `SIGMA_RUV` itself is known, below). A
real trial would never have a noise-free comparator.

### Deliberate deviations from a literal port

* **Selection is joint across arms, not per-arm.** See "Load data" above.
* **RUV is simulated.** A literal reading of the paper would leave it out: the main text
  compares plausible-patient outputs directly to the empirical target with no
  measurement-noise step. Instead, selection convolves the plausible pool with
  `SIGMA_RUV = sqrt(0.01)`, the trial's actual known generative sigma (`map_train_dense.R:47`'s
  `sigma_var`), before comparing to `f_D`, so the comparison is noisy-vs-noisy. This is the
  more scientifically valid choice, even though it is not what the paper describes. The sigma
  is known here only because we generated this synthetic data ourselves. A real trial would
  need to estimate it separately (assay CV or a replicate-measurement study).
* **Box `L` is mean ± 3 sd of the observed `log Y`, per arm and timepoint.** The paper's
  bounds come from prior physiological knowledge (its Figure 1 green boxes). `Input_Ranges.m`'s
  comment says its output ranges were built as "mean +/- 3*sigma (from the experimental
  data)". This project has no external source for `L`, so it is fit from the calibration
  data. An earlier version used the sample min/max instead. That is fine at 1000 subjects/arm
  (min/max of 1000 normals is about ±3.2 sd anyway) but collapses at the sparse scenario's
  10/arm: that box covered only 34-75% of the true output range (median ~50%), and the
  plausible pool inherited the truncation (`log dmax` range 0.34 wide vs. 0.78 in the truth,
  while dense recovered the truth's range almost exactly). Mean ± 3 sd covers 71-165% (median
  ~95%) at n=10 and barely moves dense.
* **Resampling to exactly 1000 parameter sets.** Allen's native Vpop size is whatever `beta`
  yields. `02-methods-postproc.tex` fixes 1000 for all methods so they are comparable. The
  same 1000 are used in all 4 arms. See "Plausible pool size and selection size" below.
* **Plausible-population acceptance is a fixed compute budget with reported yield, not
  MATLAB's guaranteed pool size with unbounded retry.** `GenerateVPs.m`'s `while k<=NumVPs`
  loop draws fresh random restarts until it has collected exactly `NumVPs` accepted patients,
  with no upper bound on attempts. Its final acceptance bar is loose: `if score<2`
  (`GenerateVPs.m:159`), so a restart is kept even with a fair amount of box violation.
  `plausible_population` here instead spends a fixed budget of `n_restart` independent
  restarts, with no retry, and keeps only those that land on the plateau: `bc <= tol` with
  `tol = 1e-4`. That is over 4 orders of magnitude stricter than MATLAB's final `score<2`, and
  stricter than the *internal* early-stop of MATLAB's SA call (`ObjectiveLimit=0.005`). The
  fraction that converges is reported as `yield`, and the realized pool can be smaller than
  `n_restart` if yield is low. In the runs behind the current results, yield was 100% both
  times, so this did not matter in practice. The stricter bar is arguably the more defensible
  choice: "inside the box" means cost exactly 0, vs. MATLAB's somewhat arbitrary safety valve.
  But it is a real difference in semantics (fixed budget with yield vs. guaranteed count with
  retry). Know this before applying the method to a harder calibration problem where yield
  might not be 100%.

### Solver

`AutoTsit5(Rosenbrock23())`: non-stiff Tsit5 with an automatic switch to a stiff solver if one
is ever needed. Earlier benchmarking confirmed the model is non-stiff (Tsit5, Rodas5P, and FBDF
at `abstol=reltol=1e-8` all reproduce mrgsolve's LSODA to 6 decimals). The switch is a no-cost
safety net for future model changes, not a behavior change.

## Plausible pool size and selection size

Two sizes matter here, and they are not the same knob:

* **Pool size** = `N_RESTART` x yield. `N_RESTART` is a compute *budget* (independent restarts
  attempted), not a target count (see "Deliberate deviations" above). The realized pool is
  whatever fraction of that budget reaches the box.
* **Selection size** (`n_selected`, i.e. `count(sel)`) is not set directly. It is whatever
  falls out of the beta search once `select_vpop` tunes the global scale to best fit the
  summed-KS objective against `f_D`. A tighter target, more RUV noise, or a smaller or less
  representative pool can all push the fitted `beta` down and shrink `n_selected`.

Why the pool must be large: `inclusion_prob`'s kNN density estimate (`k_nn = 5`) runs over the
RUV-convolved output space, which is `NOUT = 8`-dimensional (4 arms x 2 timepoints). A k-NN
density estimate with a fixed small `k` gets noisier as dimension grows, because there is more
volume between neighbors for the same `k`. The pool must be large enough that, even in 8-D, the
5 nearest neighbors are still "local" rather than random draws from the whole pool. The
*noise-free* plausible pool itself has only 2 degrees of freedom, since `theta` is 2-D and `M`
is a deterministic function of it. But `inclusion_prob` runs on `M_sel`, the RUV-convolved
copy, which is genuinely full-rank 8-D because `SIGMA_RUV` adds independent noise per output.
That is why treating it as an 8-D density estimation problem (matching the paper's
`nsphereVolume` convention of using the ambient output dimension) is the right call and not an
oversight.

Why the selection must end up well above 1000: evaluation resamples the selected Vpop *with
replacement* to exactly 1000 parameter sets (`draw = rand(..., sel_idx, 1000)`), to match
`02-methods-postproc.tex`'s standardized post-processing. If `n_selected` were small relative
to 1000, that resample would repeat the same handful of patients many times, and the "1000
virtual patients" in the output CSVs would overstate how much real diversity backs them.

In the runs behind the current results (`N_RESTART = 20000`, 100% yield both times):

| Scenario | Pool size | `n_selected` | `n_selected` / 1000 |
|---|---|---|---|
| dense | 20000 | 5074 | 5.1x |
| sparse | 20000 | 5426 | 5.4x |

Both are well above the 1000 needed downstream (>3x), and both are far above `k_nn = 5`,
so no change is needed for these two scenarios as run.

For scale, the paper used ~300,000 plausible patients for a *3*-output problem and selected
~2% of them. Here it is 20,000 for an *8*-output problem, selecting ~24%. A quick sensitivity
check on the cached dense pool found that pool size makes essentially no difference from 2,500
to 20,000: KS ~0.48-0.55, selected fraction ~25%, and the saturated share of the Vpop ~60%
were all flat. (Random subsets are iid restarts, so a subset of size n is a valid pool of size
n. Selection was re-run on each with a wide beta grid.) Whatever limits the fit here, it is
not pool size in that range. See the beta-search open item below. The paper's own pool-size
check (its Supplementary Figure 2) reached the same "no further value" conclusion for its case.

This is not self-enforcing. Nothing checks `n_selected` against the 1000/arm the eval step
needs. Nothing checks the pool size
against the `k_nn`+dimension needs beyond the existing "pool size must exceed k_nn" guard in
`knn_density`, which only catches a much more extreme failure. A harder scenario (tighter
target, higher `SIGMA_RUV`, fewer arms/timepoints) could drive `n_selected` much lower without
tripping anything. If this method is applied somewhere the current margins might not hold, add
a runtime warning (e.g. if `count(sel) < 1000`) rather than relying on the printed summary line.

## Open items

**Most of the Vpop is kept with probability 1, not sampled proportionally.** The paper's
step 5 picks one scale factor `beta` (MATLAB `sf`) so that patient `i` is kept iff
`u_i < beta * P_i`, with `P_i = f_D(M_i) / rho_pl(M_i)` (step 4). `beta` is what turns the
density ratio into a probability. Its search is anchored on `maxsf = 1/max(P)`, the `beta` at
which the most-likely patient is kept with probability exactly 1 (`prevalence_select_func.m:96`).
The paper's Figure 4 shows their fits land there: inclusion probabilities top out at ~1, and
almost nothing is kept with certainty (~2% selected of 300,000).

Here the fitted `beta` lands 2-3 decades *above* that anchor in both scenarios, so
`beta * P >= 1` for thousands of pool points. They make up 61% (dense) and 69% (sparse) of the
Vpop (`frac_saturated` in the summary CSV). The KS objective genuinely prefers that. A grid
search confirms it, and pool size from 2,500 to 20,000 does not change it (see above).
Candidate explanations:

* The kNN density ratio is intrinsically poor on this pool in 8-D. The noise-free pool is a
  2-parameter sheet plus small RUV fuzz, not a cloud that "densely covers" the target as the
  paper requires.
* The block-diagonal `f_D` assumes cross-arm independence. A pool driven by the same 2
  parameters in every arm strongly violates that. The marginal KS objective cannot see it, but
  `P` can.

This is a property of applying the method to a 2-parameter/8-output problem, not a code
defect, and belongs in the manuscript.

*Fixed 2026-09-14:* the search range. MATLAB searches `sf` from a hardcoded 1 up to
`10 * maxsf`, which assumes `max(P) < 1`. Ours is ~60, because the ratio takes `f_D` on raw
`M` and `rho_pl` on standardized `Xstd`, which inflates `P` by `1/prod(sd)` (~50x in the
paper's 3-output case, ~20,000x over our 8). So that range is inverted, and an earlier version
of this port silently substituted `[1, 10]`. Both ends are now relative to `maxsf`
(`[maxsf/1e3, maxsf*1e4]`), which is valid at any scale of `P`, and `select_vpop` warns if the
fit lands within 0.25 decades of an edge. On the cached pools the new range finds the same
optimum as before (dense `log10 beta` 0.87 vs 0.95, KS 0.459 vs 0.465) with >1.3 decades of
margin each side. The old result was right by coincidence.

**`wOR` is weakly identified.** It enters only via `wOR·ERK + (1−wOR)·AKT` (`mapkQSP.cpp:155`),
and the truth piles up at 1. Uniform sampling on the full `logit wOR ∈ [-14, 14]` box puts most
draws in the saturated region, so the plausible cloud is bimodal at `wOR ≈ 0` and `wOR ≈ 1`.
The Vpop reproduces the spike at 1 but also grows a spurious one at 0. This is a real property
of matching *output* distributions, not a failure, but the manuscript needs a sentence on it so
it does not look like one. Narrowing `THETA_LO/HI[2]` would likely reduce the artifact.
Untested.

**Manuscript integration.** `compare-methods.R`'s method registry and `comp-table.tex`'s Allen
rows are in place (auto-generated) and reflect the 2026-09-15 Metworx run. `04-discussion.tex`
now has Allen recommendations (lines 78-80). Still open:
`\paragraph{Allen method} TBD` in `deliv/manuscript/sections/02-methods-calibration.tex:8-9`,
and no Allen paragraph yet in `02-methods-postproc.tex`. The `frac_saturated` and `wOR`
findings above have not been written up anywhere yet.

**No runtime guard on selection size.** See "Plausible pool size and selection size" above.
The margins are documented, not enforced.

## Noted during review (not changed)

Smaller correctness and clarity points raised while reviewing this code. None were changed.
They are judgment calls, or low-priority enough to flag rather than act on unilaterally.

* **`solve_arm`'s `catch` is unconditionally broad.** Any exception during `solve`, not just an
  integration failure, is treated as "solver failed." A real bug in `remake`/`build_cbs` would
  look identical to a normal box-cost rejection. Not tightened, since it has been running
  correctly. If this ever misbehaves mysteriously, narrow it to specific SciML failure modes.
* **`knn_density` is `O(n^2)`.** It computes full pairwise distances via a fresh `n x d`
  broadcast allocation per point. It is `Threads.@threads`'d but still quadratic. At large `n`
  (a full run) this is the likely dominant cost of the *selection* step (annealing dominates
  overall runtime regardless). A `KDTree` (NearestNeighbors.jl) would be `O(n log n)` if
  selection time ever becomes a bottleneck. Not needed at current scale.
* **`select_vpop`'s "best of 100 draws"** slightly overstates how good a *typical* draw is.
  Picking the lowest KS across 100 stochastic draws at fixed `beta` is a selection bias. This
  matches the paper's spirit (the final Vpop is one specific draw anyway), but the printed and
  reported KS is a best-case number, not a typical-case one. Measured: reported dense KS
  0.465 vs. ~0.483 for a typical draw at the same `beta`.
* **The paper's printed box cost has no normalization.** Its equation for `g(p)` (p. 142) is a
  plain sum of shifted squared errors, but `ScoreModelSS.m:19` divides each term by the box
  midpoint squared. `box_cost` here follows the code, not the printed equation, so the 8
  outputs are commensurate.

## Verified

* **Solver check vs mrgsolve.** Tsit5 @ 1e-8, Rodas5P @ 1e-8, FBDF @ 1e-8 all reproduce
  mrgsolve (LSODA @ 1e-8) to 6 decimals. The model is **not stiff**.
* Only `dmax` and `wOR` vary across subjects, so fixing the other 101 parameters at their
  medians is exact, not an approximation.
* `knn_density`'s `gamma(d/2+1)`-based volume term (a literal `nsphereVolume.m` port, valid for
  any `d`) is exact at `d=8`: `gamma(5) == 24.0 == 4!`, matching the factorial formula it
  replaced.
* `knn_density`'s ball radius matches `prevalence_select_func.m:60-67` exactly. For `k=Npts`
  neighbors queried against the pool itself, the query point is always its own nearest
  neighbor at distance 0. The radius used is therefore the `(k-1)`-th nearest *other* point,
  not the `k`-th, while the density numerator stays `k`. In other words, the ball contains `k`
  sample points counting the query point itself.
* `select_vpop`'s `runs=10`/`ntests=100`/`sa_iter=1000`/initial temperature `0.5` all match
  `prevalence_select_func.m`/`OptimizeVPgeneration.m` exactly. `anneal_restart`'s
  `max_iter=400`/initial temperature `0.5` match `GenerateVPs.m`'s SA options.
