# Allen virtual population, applied to the MAPK tumor model.
#
# allen_vpop_method.jl has everything generic: box_and_target (data -> box +
# target), plausible_population (anneal to build the pool), inclusion_prob +
# select_vpop (choose the Vpop). This script defines the MAPK-specific
# pieces once (how to load this trial's data, how to simulate the model),
# then loops over both scenarios (dense/sparse) and saves everything.
#
# Selection convolves the plausible pool with SIGMA_RUV noise before
# comparing to the target f_D, which is itself fit on noisy trial Y. So the
# comparison is noisy-vs-noisy, like MAP/SMC-ABC. See "Where noise enters"
# in README.md. Evaluation always uses the noise-free simulator output
# against the held-out test set. The paper's Vpops are never evaluated with
# added noise either.
#
# The plausible pool and selection are cached per scenario in
# results/allen_fit.jld2. With RERUN=false (default), a scenario already in
# the cache is loaded instead of recomputed, no matter what changed upstream
# (data, N_RESTART, ...). Set RERUN=true by hand to force a fresh run.
# Everything downstream (plotting, eval) reads only pp_theta/pp_M/sel/etc,
# so the output is identical either way. For example, changing C_SEL/C_POOL
# and rerunning with RERUN=false only redraws the figures from the last run.

## Setup
using ProjectRoot
using Pkg
Pkg.activate(@projectroot)
using DifferentialEquations,
    Random, Statistics, DataFrames, CSV, RData, UnPack, ComponentArrays, Tidier, Plots
import JLD2   # `import`, not `using` -- JLD2.load would clash with RData's `load`

include(@projectroot("script", "gan", "funcs.jl"))   # ev(), compute_mean_params()
include(@projectroot("model", "julia", "mapk.jl"))   # mapkQSP!, u0, p
include(@projectroot("script", "allen", "allen_vpop_method.jl"))   # box_and_target, plausible_population, inclusion_prob, select_vpop, ...

# Trial design: NPT timepoints measured in each arm. Only dmax and wOR vary
# between patients. The other 101 parameters are fixed at population
# medians, so the calibration search is 2-D.
const ARMS = ["pbo", "cobi", "cetu+erki", "cobi+erki"]
const TP = [28.0, 56.0]
const NPT = length(TP)              # outputs per arm
const NOUT = length(ARMS) * NPT     # total outputs, arm-major
arm_cols(ia) = (NPT*(ia-1)+1):(NPT*ia)   # which columns of an NOUT-vector belong to arm ia

const THETA_LO = [-6.0, -14.0]    # (log dmax, logit wOR)
const THETA_HI = [0.0, 14.0]

const SCENARIOS = [
    ("dense", "sims-train.rds", "params-train.rds"),
    ("sparse", "sims-qsp.rds", "params-qsp.rds"),
]

N_RESTART = 20000        # annealing restarts
K_NN = 5
SEED = 1111
# Hardcoded, not Threads.nthreads(): core_minutes must reflect the thread
# count calib_time was actually measured under. With RERUN=false, calib_time
# can be loaded from a cache produced on a different machine, so the live
# Threads.nthreads() here would silently be wrong. Update by hand to match
# whatever machine actually produced calib_time for the run being reported.
THREADS = 16

# RUV: Y = TUMOR*exp(eps), eps ~ N(0, 0.01). This is the same sigma that
# map_train_dense.R uses as sigma_var (see load_scenario below). f_D is fit
# on noisy Y. The simulator is noise-free. SIGMA_RUV convolves the plausible
# pool with this same known noise before selection, so the comparison is
# noisy-vs-noisy like MAP/SMC-ABC. It is known here only because this is
# synthetic data. A real trial would need to estimate it separately.
const SIGMA_RUV = sqrt(0.01)
const METHOD = "Allen"   # method tag written to the results CSVs

RERUN = false   # false: load each scenario's last run from results/allen_fit.jld2 if present. true: always recompute.

figdir = @projectroot("script", "allen", "figures")
resultsdir = @projectroot("script", "allen", "results")
mkpath(figdir)
mkpath(resultsdir)
const FITFILE = joinpath(resultsdir, "allen_fit.jld2")
const C_SEL = RGB(0.84, 0.37, 0.00)     # vermillion (Okabe-Ito) -- selected Vpop
const C_POOL = RGB(0.55, 0.55, 0.55)    # plausible pool
const DPI = 300
const MARGIN = 5*Plots.mm;   # extra room so axis labels/titles don't get clipped on save

## Load data and model
#
# The box and target are fit by box_and_target in allen_vpop_method.jl.
# They are only statistics of observed log(tumor size), so that math does
# not belong here. What is trial-specific, and has to live in this script,
# is getting from the raw long-format trial data to one observation matrix
# per arm (subjects x [log Y28, log Y56]). Each arm is one group: the trial
# is parallel-group, so a subject is only ever observed in one arm, and
# there is no data to estimate cross-arm correlation from. That is exactly
# the condition box_and_target needs to treat arms as independent groups.
# Calibrate against Y (the noisy trial measurement, matching
# train-smc-abc.R). Evaluate against noise-free TUMOR later.
function load_scenario(train_file, param_file)
    sims = load(@projectroot("data", "derived", train_file))
    params = load(@projectroot("data", "derived", param_file))   # true dmax/wOR/... ground truth, not seen by Allen

    obs = sims[in.(sims.arm, Ref(ARMS)) .& in.(sims.time, Ref(Tuple(TP))), :]

    # Pivot long (one row per subject per timepoint) to wide (one row per
    # subject), with one Y and one T column per timepoint. Then join Y and T
    # side by side.
    ycols = [Symbol("Y$(Int(t))") for t in TP]
    tcols = [Symbol("T$(Int(t))") for t in TP]
    rename_y = Dict(Symbol(string(t)) => ycols[i] for (i, t) in enumerate(TP))
    rename_t = Dict(Symbol(string(t)) => tcols[i] for (i, t) in enumerate(TP))
    wY = rename(unstack(obs, [:arm, :ID], :time, :Y), rename_y)
    wT = rename(unstack(obs, [:arm, :ID], :time, :TUMOR), rename_t)
    wide = innerjoin(wY, wT, on=[:arm, :ID])
    wide = wide[completecases(wide[:, vcat(ycols, tcols)]), :]   # drop subjects missing any timepoint

    # One log(Y) matrix per arm, arm-major. This matches
    # simulate_calibration's output order below.
    groups =
        [log.(hcat([Float64.(wide[wide.arm .== a, c]) for c in ycols]...)) for a in ARMS]
    lo, hi, target = box_and_target(groups)

    (
        lo=lo,
        hi=hi,
        target=target,
        wide=wide,
        params=params[in.(params.ID, Ref(unique(obs.ID))), :],
    )
end

# The calibration simulator maps theta to NOUT numbers: noise-free tumor
# size at each timepoint, in each arm, arm-major. This is the `simulate`
# function that allen_vpop_method.jl needs. A second, finer-grained
# simulator produces full trajectories for plotting.
const CMT = Dict(10 => :MEKi_gut, 7 => :RTK1i_blood, 12 => :ERKi_gut)
const ALG = AutoTsit5(Rosenbrock23())   # non-stiff solver, auto-switches to stiff if needed
const TOL = (abstol=1e-8, reltol=1e-8)   # matches mrgsolve's LSODA @ 1e-8

const EPS = 1e-6                  # squeezed logit, matches generate-vpop-parameters.R
inv_logit_sq(x) = clamp(((1 / (1 + exp(-x))) - EPS) / (1 - 2EPS), 0.0, 1.0)
theta_to_par(t) = (exp(t[1]), inv_logit_sq(t[2]))

function build_prob(params)
    prob = ODEProblem(mapkQSP!, u0, (0.0, 56.0), p)
    u0m, pm = compute_mean_params(params, prob)     # slow: call once per scenario
    remake(prob; u0=u0m, p=pm)
end

# Rebuilt per worker task: ev()'s PresetTimeCallbacks carry mutable closure
# state, so sharing one across concurrent solves corrupts the dosing.
function build_cbs(prob)
    d(amt, ii, addl, cmt) = ev(;
        odeprob=prob,
        time=0.0,
        amt=amt,
        ii=ii,
        addl=addl,
        cmt=cmt,
        cmt_map=CMT,
    )
    Dict{String,Any}(
        "pbo" => nothing,
        "cobi" => d(60.0, 1.0, 20, 10),
        "cetu+erki" => CallbackSet(d(450.0, 7.0, 7, 7), d(400.0, 1.0, 20, 12)),
        "cobi+erki" => CallbackSet(d(60.0, 1.0, 20, 10), d(400.0, 1.0, 20, 12)),
    )
end

function patient_params(prob, theta)
    dmax, wOR = theta_to_par(theta)
    pp = copy(prob.p)             # copy(), NOT ComponentArray(prob.p): that ALIASES
    pp[:dmax] = max(dmax, 1e-12)  # the underlying vector and races across tasks
    pp[:wOR] = clamp(wOR, 1e-6, 1 - 1e-6)   # guard against exactly 0/1, which break the model's rate terms
    pp
end

# Solve one arm for one patient. Returns nothing on solver failure or an
# unsuccessful retcode. saveat controls resolution: TP (2 exact points) for
# calibration, a fine grid for plotting.
function solve_arm(prob, cbs, pp, arm; saveat)
    sol = try
        solve(remake(prob; p=pp, callback=cbs[arm]), ALG; saveat=saveat, TOL...)
    catch
        return nothing
    end
    string(sol.retcode) == "Success" ? sol : nothing
end

# theta -> NOUT log-tumor-size numbers at the 2 calibration timepoints, in
# each arm. This is the `simulate` function allen_vpop_method.jl anneals
# against.
function simulate_calibration(prob, cbs, theta)
    pp = patient_params(prob, theta)
    M, k = Vector{Float64}(undef, NOUT), 0
    for a in ARMS
        sol = solve_arm(prob, cbs, pp, a; saveat=TP)
        sol === nothing && return fill(NaN, NOUT)   # solver failed -> not a plausible patient
        for t in TP
            k += 1
            # Dosing callbacks force extra saves at each dose time, so sol.t
            # is not just TP. Search by value, not position.
            i = findfirst(x -> isapprox(x, t; atol=1e-8), sol.t)
            i === nothing && return fill(NaN, NOUT)
            y = sol.u[i][:CELLS]   # = TUMOR, no RUV
            (isfinite(y) && y > 0) || return fill(NaN, NOUT)
            M[k] = log(y)   # log-tumor-size throughout (box L, f_D, etc. are all log-scale)
        end
    end
    M
end

function make_calibration_simulator(prob)
    cbs = build_cbs(prob)   # one fresh set of callbacks per call -- see build_cbs
    theta -> simulate_calibration(prob, cbs, theta)
end

# Full trajectories (not just the 2 calibration timepoints), for plotting.
# Returns nothing for an arm if the solver fails. That is expected for the
# "random theta" demo below, which is not restricted to plausible patients.
# sol.t is used as-is rather than saveat, since dosing callbacks force extra
# saves at dose times.
function simulate_trajectory(prob, cbs, theta; saveat=0:1:56)
    pp = patient_params(prob, theta)
    Dict(
        a => begin
            sol = solve_arm(prob, cbs, pp, a; saveat=saveat)
            sol === nothing ? nothing :
            (t=sol.t, logy=log.(max.([u[:CELLS] for u in sol.u], 1e-12)))
        end for a in ARMS
    )
end

# Empty 2x2 grid (one panel per arm) with the observed data plotted in each.
function data_plot(D)
    pl = plot(
        layout=(2, 2),
        size=(950, 850),
        legend=:topleft,
        legendfontsize=7,
        dpi=DPI,
        margin=MARGIN,
    )
    for (ia, a) in enumerate(ARMS)
        s = D.wide[D.wide.arm .== a, :]
        scatter!(
            pl[ia],
            fill(28.0, nrow(s)),
            log.(s.Y28);
            ms=2,
            msw=0,
            c=:grey50,
            alpha=0.35,
            label=ia == 1 ? "observed" : "",
        )
        scatter!(
            pl[ia],
            fill(56.0, nrow(s)),
            log.(s.Y56);
            ms=2,
            msw=0,
            c=:grey50,
            alpha=0.35,
            label="",
        )
        plot!(pl[ia], title=a, xlabel="time (days)", ylabel="log tumor size")
    end
    pl
end

# Adds one group of theta trajectories (one color/label) to each arm panel
# of an existing data_plot(). Call once per group to layer several onto one
# plot. Skips a patient's arm silently if the solver failed for it.
function add_trajectories!(pl, prob, cbs, thetas; color, label, lw=1, alpha=0.5)
    for (j, th) in enumerate(thetas)
        curves = simulate_trajectory(prob, cbs, th)
        for (ia, a) in enumerate(ARMS)
            curve = curves[a]
            curve === nothing && continue
            plot!(
                pl[ia],
                curve.t,
                curve.logy;
                lc=color,
                lw=lw,
                alpha=alpha,
                label=(ia == 1 && j == 1) ? label : "",
            )
        end
    end
end

# Sorted-difference W1 for two EQUAL-size samples (same definition as
# gan_eval.jl:153). Refuses unequal sizes rather than silently truncating.
# Comparing the lowest n of a longer sample to all of a shorter one gives a
# biased number, not a W1.
function get_w1(a, b)
    length(a) == length(b) ||
        error("get_w1: samples must be the same size, got $(length(a)) and $(length(b))")
    mean(abs.(sort(a) .- sort(b)))
end
safe_log(x) = log(max(x, eps(Float64)))

## Run everything
#
# For each scenario: load data, sanity-check the model against it, build the
# plausible population, select a Vpop, plot it, and evaluate it against the
# held-out test set. Selection compares against a throwaway RUV-convolved
# copy of the pool, never the stored one. Evaluation uses the noise-free
# pool.
#
# Held-out test set: obs_ref is what W1 is scored against. truth is the
# parameter distribution that generated it, overlaid in the recovery figure.
# This is the same "Truth" definition that compare-methods.R:70 and the
# manuscript's figure captions use. load_scenario filters both to this
# trial's 4 arms.
TEST = load_scenario("sims-test.rds", "params-test.rds")
obs_ref = TEST.wide
truth = TEST.params
samples, summary = DataFrame(), DataFrame()

fit = isfile(FITFILE) ? JLD2.load(FITFILE, "fit") : Dict{String,Any}()
save_fit() = JLD2.jldsave(FITFILE; fit)

for (scenario, train_file, param_file) in SCENARIOS
    D = load_scenario(train_file, param_file)
    prob = build_prob(D.params)
    cbs = build_cbs(prob)
    println("\n=== $scenario ($(nrow(D.wide)) subjects) ===")

    # Sanity check before fitting anything: at essentially random parameter
    # sets, does the model produce trajectories anywhere near the data?
    rng_demo = MersenneTwister(SEED)   # one RNG for all 15 draws. Rebuilding it per draw would repeat one theta 15 times
    demo_thetas = [THETA_LO .+ (THETA_HI .- THETA_LO) .* rand(rng_demo, 2) for _ = 1:15]
    p_init = data_plot(D)
    add_trajectories!(
        p_init,
        prob,
        cbs,
        demo_thetas;
        color=:steelblue,
        label="example simulations",
    )
    savefig(p_init, joinpath(figdir, "1-initial-simulations-$scenario.png"))

    if RERUN || !haskey(fit, scenario)
        make_simulate = () -> make_calibration_simulator(prob)
        # calib_time covers the whole method, pool annealing AND selection,
        # so core_minutes below is total wall-clock x cores. That is the same
        # accounting 02-methods-calibration.tex states for the other methods.
        calib_time = @elapsed begin
            pp_theta, pp_M, nev, yield = plausible_population(
                make_simulate,
                D.lo,
                D.hi,
                THETA_LO,
                THETA_HI;
                n_restart=N_RESTART,
                seed=SEED,
            )
            M_sel = pp_M .+ SIGMA_RUV .* randn(MersenneTwister(SEED + 9999), size(pp_M))
            P, Xstd = inclusion_prob(M_sel, D.target, K_NN)
            beta, sel, ks = select_vpop(P, Xstd; seed=SEED)
        end
        fit[scenario] = (; pp_theta, pp_M, nev, yield, calib_time, P, Xstd, beta, sel, ks)
        save_fit()
    else
        (; pp_theta, pp_M, nev, yield, calib_time, P, Xstd, beta, sel, ks) = fit[scenario]
        print("  (loaded from cache)  ")
    end
    println(
        "  plausible patients: $(size(pp_theta,1))/$N_RESTART ",
        "(yield $(round(100yield, digits=1))%, $(round(mean(nev), digits=1)) evals each, ",
        "$(round(calib_time/60, digits=1)) min)",
    )
    # Share of the Vpop kept with probability 1 (beta*P >= 1). Near 0 means
    # selection is proportional sampling as the paper describes. Large means
    # it is mostly a threshold on P.
    frac_saturated = count(sel .& (P .* beta .>= 1)) / count(sel)
    println(
        "  $METHOD: selected $(count(sel))/$(length(sel))  ",
        "beta=$(round(beta, sigdigits=3))  KS($(NOUT)d)=$(round(ks, digits=3))  ",
        "saturated=$(round(100frac_saturated, digits=1))% of Vpop",
    )

    p_traj = data_plot(D)
    pool_idx = rand(MersenneTwister(SEED), 1:size(pp_theta, 1), min(150, size(pp_theta, 1)))
    sel_idx = findall(sel)   # every selected patient -- the real Vpop membership, used for eval below
    # A full run can select thousands of patients, and all of them go into
    # the eval CSVs. But each ODE trajectory solve for the figure is expensive
    # and single-threaded, so cap the plot the same way pool_idx is. The plot
    # then stays fast regardless of Vpop size.
    sel_plot_idx =
        length(sel_idx) > 150 ? rand(MersenneTwister(SEED), sel_idx, 150) : sel_idx
    add_trajectories!(
        p_traj,
        prob,
        cbs,
        eachrow(pp_theta[pool_idx, :]);
        color=C_POOL,
        label="plausible pool",
        lw=0.8,
        alpha=0.25,
    )
    add_trajectories!(
        p_traj,
        prob,
        cbs,
        eachrow(pp_theta[sel_plot_idx, :]);
        color=C_SEL,
        label="Vpop",
        lw=1.2,
        alpha=0.5,
    )
    savefig(p_traj, joinpath(figdir, "2-vpop-trajectories-$scenario-$METHOD.png"))

    p_par = plot(
        layout=(1, 2),
        size=(950, 400),
        legend=:top,
        legendfontsize=7,
        dpi=DPI,
        margin=MARGIN,
    )
    for (i, (col, vals)) in enumerate([
        (:dmax, exp.(pp_theta[sel, 1])),
        (:wOR, inv_logit_sq.(pp_theta[sel, 2])),
    ])
        stephist!(
            p_par[i],
            truth[!, col],
            bins=40,
            normalize=:pdf,
            lw=2.5,
            c=:black,
            label="truth",
            title=String(col),
            xlabel=String(col),
        )
        stephist!(
            p_par[i],
            vals,
            bins=40,
            normalize=:pdf,
            lw=2,
            c=C_SEL,
            ls=:dash,
            label="Vpop",
        )
    end
    savefig(p_par, joinpath(figdir, "3-parameter-recovery-$scenario-$METHOD.png"))

    # W1 (Wasserstein-1) vs the held-out sims-test.rds. That file is never
    # used to fit f_D or the box L. gan_eval.jl:42, map_eval.R:179, and
    # post-smc-abc.R:125 all score against the same file. See README.md.
    # One draw of 1000 parameter sets (02-methods-postproc.tex's fixed Vpop
    # size, not part of the algorithm), then the SAME 1000 patients in every
    # arm. A plausible patient is one parameter set dosed 4 ways, so the arm
    # blocks of allen-eval-samples.csv are paired row-for-row.
    draw = rand(MersenneTwister(SEED + 777), sel_idx, 1000)
    for (ia, a) in enumerate(ARMS)
        c1, c2 = arm_cols(ia)
        append!(
            samples,
            DataFrame(
                method=METHOD,
                scenario=scenario,
                arm=a,
                dmax=exp.(pp_theta[draw, 1]),
                wOR=inv_logit_sq.(pp_theta[draw, 2]),
                Y28=exp.(pp_M[draw, c1]),
                Y56=exp.(pp_M[draw, c2]),
            ),
        )
    end

    s = samples[(samples.scenario .== scenario) .& (samples.method .== METHOD), :]
    wl28 = get_w1(safe_log.(s.Y28), safe_log.(obs_ref.T28))
    wl56 = get_w1(safe_log.(s.Y56), safe_log.(obs_ref.T56))
    append!(
        summary,
        DataFrame(
            method=METHOD,
            scenario=scenario,
            core_minutes=calib_time / 60 * THREADS,
            ruv_sigma=SIGMA_RUV,
            n_selected=count(sel),
            beta=beta,
            ks=ks,
            frac_saturated=frac_saturated,
            w1_raw_Y28=get_w1(s.Y28, obs_ref.T28),
            w1_raw_Y56=get_w1(s.Y56, obs_ref.T56),
            w1_log_Y28=wl28,
            w1_log_Y56=wl56,
            fold_Y28=exp(wl28),
            fold_Y56=exp(wl56),
            pct_err_Y28=100 * (exp(wl28) - 1),
            pct_err_Y56=100 * (exp(wl56) - 1),
        ),
    )
end

println("\n", summary)

# method/scenario/core_minutes/w1_raw_* are required by compare-methods.R's
# column selection. The rest are this script's own diagnostics.
CSV.write(joinpath(resultsdir, "allen-eval-samples.csv"), samples)
CSV.write(joinpath(resultsdir, "allen-eval-summary.csv"), summary)
