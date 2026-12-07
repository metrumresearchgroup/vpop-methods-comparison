############################################################
# gan_eval.jl  (MULTI-SCENARIO) — LOG-SCALE W1 + FOLD/% INTERPRETATION
#
# Key changes vs prior:
#   • Outcome W1 is computed on log-scale: W1(log(Y_obs), log(Y_gen))
#   • Report fold mismatch = exp(W1_log), percent mismatch = 100*(fold-1)
#   • Keep raw W1 for reference (optional)
#   • For logit(wOR): report W1 on logit scale + approximate prob-point mismatch
############################################################

############################
# 0) Environment setup
############################
cd(@__DIR__)
using Pkg; Pkg.activate("../..")
using ProjectRoot

using Flux
using DifferentialEquations
using Distributions
using Parameters: @unpack
using Random
using Plots
using CSV
using RData
using Tidier
using ComponentArrays
using Statistics
using DataFrames
using JLD2

Random.seed!(1111)

############################
# 1) User configuration
############################
models = [
    ("dense",  joinpath(@__DIR__, "artifacts/gan_dense/gan_model.jld2")),
    ("sparse", joinpath(@__DIR__, "artifacts/gan_sparse/gan_model.jld2")),
]

eval_data_path = @projectroot("data", "derived", "sims-test.rds")

out_root = joinpath(@__DIR__, "results")
mkpath(out_root)

n_per_arm = 1000

sampling_mode = :unpaired   # :paired or :unpaired

eval_arms = ["pbo", "cobi", "cetu+erki", "cobi+erki"]

n_boot = 1000

# If you want an interpretable “probability-point mismatch” for wOR on logit scale,
# choose a reference p0 (e.g., baseline wOR from prob0, or 0.5).
wOR_ref_p0 = 0.5

############################
# 2) Synthetic truth (benchmark targets) in TRANSFORMED space
############################
mu_log_dmax_truth     = -3.1602
sigma_log_dmax_truth  =  0.1025
mu_logit_wOR_truth    =  4.1147
sigma_logit_wOR_truth =  4.1923

############################
# 3) Load model + helpers for TRUE ODE simulation (shared)
############################
include(@projectroot("script", "gan", "funcs.jl"))
include(@projectroot("model", "julia", "mapk.jl"))

tspan = (0.0, 56.0)
prob  = ODEProblem(mapkQSP!, u0, tspan, p)

train_params = load(@projectroot("data", "derived", "params-train.rds"))
u0_med, p_med = compute_mean_params(train_params, prob)
prob0 = remake(prob; u0=u0_med, p=p_med)

############################
# 4) Build regimen callbacks (shared)
############################
cmt_map = Dict(
    10 => :MEKi_gut,
    7  => :RTK1i_blood,
    12 => :ERKi_gut
)

cb_by_arm = Dict{String,Any}()
cb_by_arm["pbo"] = nothing
cb_by_arm["cobi"] = ev(; odeprob=prob0, time=0.0, amt=60.0, ii=1.0, addl=20, cmt=10, cmt_map=cmt_map)
cb_by_arm["cetu+erki"] = CallbackSet(
    ev(; odeprob=prob0, time=0.0, amt=450.0, ii=7.0, addl=7,  cmt=7,  cmt_map=cmt_map),
    ev(; odeprob=prob0, time=0.0, amt=400.0, ii=1.0, addl=20, cmt=12, cmt_map=cmt_map)
)
cb_by_arm["cobi+erki"] = CallbackSet(
    ev(; odeprob=prob0, time=0.0, amt=60.0,  ii=1.0, addl=20, cmt=10, cmt_map=cmt_map),
    ev(; odeprob=prob0, time=0.0, amt=400.0, ii=1.0, addl=20, cmt=12, cmt_map=cmt_map)
)

for a in eval_arms
    haskey(cb_by_arm, a) || error("No callback defined for arm=$(a)")
end

############################
# 5) Utilities (shared)
############################
logit_to_prob(x) = 1.0 / (1.0 + exp(-x))
prob_to_logit(p) = log(p / (1 - p))

# For W1 on log(Y), we must ensure strict positivity.
# You already filter invalid outputs; this is just defensive.
safe_log(x) = log(max(x, eps(Float64)))

function clamp_logd(logd::AbstractVector, dmin, dmax; enabled::Bool=true)
    enabled ? clamp.(logd, Float32(log(dmin)), Float32(log(dmax))) : logd
end

function clamp_logit_wor(logitw::AbstractVector; eps::Float32=1f-6, lo=-25.0, hi=25.0)
    lo_eps = Float32(log(eps / (1 - eps)))
    hi_eps = Float32(log((1 - eps) / eps))
    lo_all = max(Float32(lo), lo_eps)
    hi_all = min(Float32(hi), hi_eps)
    clamp.(logitw, lo_all, hi_all)
end

function compute_outputs(dmax, wOR, arm::AbstractString; prob=prob0, clamp_eps=1f-6)
    dmax_ = max(dmax, clamp_eps)
    wOR_  = clamp(wOR, clamp_eps, 1 - clamp_eps)

    p_new = ComponentArray(prob.p)
    p_new[:dmax] = dmax_
    p_new[:wOR]  = wOR_

    cb = cb_by_arm[arm]
    prob_ = remake(prob; p=p_new, callback=cb)

    sol = solve(prob_, Tsit5(); saveat=1.0)
    if sol.retcode != :Success
        return (NaN, NaN)
    end

    y28 = sol(28.0)[:CELLS]
    y56 = sol(56.0)[:CELLS]

    if !(isfinite(y28) && isfinite(y56)) || y28 <= 0 || y56 <= 0
        return (NaN, NaN)
    end
    return (Float64(y28), Float64(y56))
end

# 1D Wasserstein-1 for equal weights (matches your R function)
function get_w1(y_obs::AbstractVector, y_sim::AbstractVector)
    @assert length(y_obs) == length(y_sim)
    return mean(abs.(sort(y_obs) .- sort(y_sim)))
end

# Fold + percent interpretation for LOG-SCALE W1
fold_from_w1log(w1log::Real) = exp(w1log)
pct_from_fold(fold::Real) = 100 * (fold - 1)

# Bootstrap mean / sd CI
function bootstrap_mu_sigma(x::AbstractVector; n_boot::Int=1000, rng=Random.GLOBAL_RNG)
    x = Float64.(x)
    n = length(x)
    μs = Vector{Float64}(undef, n_boot)
    σs = Vector{Float64}(undef, n_boot)
    for b in 1:n_boot
        idx = rand(rng, 1:n, n)
        xb = x[idx]
        μs[b] = mean(xb)
        σs[b] = std(xb)
    end
    return quantile(μs, (0.025, 0.975)), quantile(σs, (0.025, 0.975))
end

pct_bias(xhat, xtrue) = 100 * (xhat - xtrue) / xtrue

# Approx probability-point mismatch for a logit-distance around a reference p0
# If W1_logit = δ, then p shifts from p0 to σ(logit(p0)+δ).
function probpoint_from_logitdist(δ::Real, p0::Real)
    l0 = prob_to_logit(p0)
    p1 = logit_to_prob(l0 + δ)
    return 100 * (p1 - p0)  # percentage points (e.g., 2.3 means +2.3 points)
end

############################
# 6) Load evaluation data once (shared)
############################
eval_data = load(eval_data_path)
observations = @eval @filter(eval_data, arm in $eval_arms)

obs_end = observations[in.(observations.time, Ref((28.0, 56.0))), :]
wide = unstack(obs_end, [:arm, :ID], :time, :TUMOR)
rename!(wide, Dict(Symbol("28.0") => :Y28, Symbol("56.0") => :Y56))
wide = wide[completecases(wide[:, [:Y28, :Y56]]), :]

obs_arm = Vector{String}(wide.arm)
obs_Y28 = Float64.(wide.Y28)
obs_Y56 = Float64.(wide.Y56)

# Filter obs to positive (needed for log)
obs_ok = isfinite.(obs_Y28) .& isfinite.(obs_Y56) .& (obs_Y28 .> 0) .& (obs_Y56 .> 0)
obs_arm = obs_arm[obs_ok]
obs_Y28 = obs_Y28[obs_ok]
obs_Y56 = obs_Y56[obs_ok]

println("\nEval dataset: ", eval_data_path)
println("Paired rows available (arm,ID) after >0 filter: ", length(obs_Y28))
println("Arms in eval paired data: ", unique(obs_arm))

############################
# 7) Evaluate each model
############################
all_summary = DataFrame()
all_w1_by_arm = DataFrame()
all_samples = DataFrame()

for (scenario, model_path) in models
    println("\n==============================")
    println("Scenario: ", scenario)
    println("Model: ", model_path)
    println("==============================")

    out_dir = joinpath(out_root, scenario)
    mkpath(out_dir)

    m = load(model_path)
    HP = m["HP"]
    arms = m["arms"]
    arm_to_idx = m["arm_to_idx"]
    generator = m["generator"]

    for a in eval_arms
        haskey(arm_to_idx, a) || error("eval arm=$(a) missing from artifact arms=$(arms)")
    end

    # build arm labels for generation
    arm_gen = vcat([fill(a, n_per_arm) for a in eval_arms]...)
    n_gen = length(arm_gen)

    # sample generator params
    if sampling_mode == :paired
        z0 = randn(Float32, HP.latent_dim, n_per_arm)
        θ0 = generator(z0)
        logd0   = clamp_logd(vec(θ0[1, :]), HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
        logitw0 = clamp_logit_wor(vec(θ0[2, :]); eps=HP.wor_eps, lo=HP.wor_logit_min, hi=HP.wor_logit_max)

        gen_logd   = repeat(Float64.(logd0), length(eval_arms))
        gen_logitw = repeat(Float64.(logitw0), length(eval_arms))
    else
        z = randn(Float32, HP.latent_dim, n_gen)
        θ = generator(z)
        logd   = clamp_logd(vec(θ[1, :]), HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
        logitw = clamp_logit_wor(vec(θ[2, :]); eps=HP.wor_eps, lo=HP.wor_logit_min, hi=HP.wor_logit_max)

        gen_logd   = Float64.(logd)
        gen_logitw = Float64.(logitw)
    end

    gen_dmax = exp.(gen_logd)
    gen_wOR  = logit_to_prob.(gen_logitw)

    # simulate endpoints
    gen_Y28 = Vector{Float64}(undef, n_gen)
    gen_Y56 = Vector{Float64}(undef, n_gen)

    for i in 1:n_gen
        y28, y56 = compute_outputs(gen_dmax[i], gen_wOR[i], arm_gen[i])
        gen_Y28[i] = y28
        gen_Y56[i] = y56
    end

    ok = isfinite.(gen_Y28) .& isfinite.(gen_Y56) .& (gen_Y28 .> 0) .& (gen_Y56 .> 0)
    if sum(ok) < n_gen
        println("WARNING: dropping ", n_gen - sum(ok), " rows (bad ODE outputs).")
    end

    arm_gen_ok    = arm_gen[ok]
    gen_logd_ok   = gen_logd[ok]
    gen_logitw_ok = gen_logitw[ok]
    gen_dmax_ok   = gen_dmax[ok]
    gen_wOR_ok    = gen_wOR[ok]
    gen_Y28_ok    = gen_Y28[ok]
    gen_Y56_ok    = gen_Y56[ok]
    n_ok = length(gen_dmax_ok)

    # ----------------------------
    # Parameter stats + W1
    # ----------------------------
    μ_logd_hat = mean(gen_logd_ok);  σ_logd_hat = std(gen_logd_ok)
    μ_logitw_hat = mean(gen_logitw_ok); σ_logitw_hat = std(gen_logitw_ok)

    μ_logd_ci, σ_logd_ci = bootstrap_mu_sigma(gen_logd_ok; n_boot=n_boot)
    μ_logitw_ci, σ_logitw_ci = bootstrap_mu_sigma(gen_logitw_ok; n_boot=n_boot)

    bias_μ_logd    = pct_bias(μ_logd_hat, mu_log_dmax_truth)
    bias_σ_logd    = pct_bias(σ_logd_hat, sigma_log_dmax_truth)
    bias_μ_logitw  = pct_bias(μ_logitw_hat, mu_logit_wOR_truth)
    bias_σ_logitw  = pct_bias(σ_logitw_hat, sigma_logit_wOR_truth)

    truth_logd   = rand(Normal(mu_log_dmax_truth, sigma_log_dmax_truth), n_ok)
    truth_logitw = rand(Normal(mu_logit_wOR_truth, sigma_logit_wOR_truth), n_ok)

    w1_logd   = get_w1(truth_logd, gen_logd_ok)           # log scale => fold interpretable
    fold_logd = fold_from_w1log(w1_logd)
    pct_logd  = pct_from_fold(fold_logd)

    w1_logitw = get_w1(truth_logitw, gen_logitw_ok)       # logit scale => NOT fold
    # Approx “probability-point mismatch” around p0
    wor_pp_at_p0 = probpoint_from_logitdist(w1_logitw, wOR_ref_p0)

    # ----------------------------
    # Outcomes: LOG-SCALE W1 + fold/% interpretation
    # ----------------------------
    # Pooled (all arms)
    n_pool = min(length(obs_Y28), length(gen_Y28_ok))  # enforce equal length for W1 as defined
    obs_Y28_pool = obs_Y28[1:n_pool]
    obs_Y56_pool = obs_Y56[1:n_pool]
    gen_Y28_pool = gen_Y28_ok[1:n_pool]
    gen_Y56_pool = gen_Y56_ok[1:n_pool]

    # Raw W1 (optional)
    w1_Y28_raw_all = get_w1(obs_Y28_pool, gen_Y28_pool)
    w1_Y56_raw_all = get_w1(obs_Y56_pool, gen_Y56_pool)

    # Log-scale W1 (main)
    w1_logY28_all = get_w1(safe_log.(obs_Y28_pool), safe_log.(gen_Y28_pool))
    w1_logY56_all = get_w1(safe_log.(obs_Y56_pool), safe_log.(gen_Y56_pool))

    fold_Y28_all = exp(w1_logY28_all)
    fold_Y56_all = exp(w1_logY56_all)

    pct_Y28_all = 100 * (fold_Y28_all - 1)
    pct_Y56_all = 100 * (fold_Y56_all - 1)

    # Per-arm W1 on log(Y) + fold/%
    w1_rows = DataFrame(
        scenario=String[], arm=String[], metric=String[],
        w1_log=Float64[], fold=Float64[], pct=Float64[],
        w1_raw=Float64[],
        n_obs=Int[], n_gen=Int[]
    )

    for a in eval_arms
        obs_idx = findall(==(a), obs_arm)
        gen_idx = findall(==(a), arm_gen_ok)

        n_obs_a = length(obs_idx)
        n_gen_a = length(gen_idx)

        if n_obs_a == 0 || n_gen_a == 0
            push!(w1_rows, (scenario, a, "Y28", NaN, NaN, NaN, NaN, n_obs_a, n_gen_a))
            push!(w1_rows, (scenario, a, "Y56", NaN, NaN, NaN, NaN, n_obs_a, n_gen_a))
            continue
        end

        n_a = min(n_obs_a, n_gen_a)
        obs28 = obs_Y28[obs_idx][1:n_a]
        gen28 = gen_Y28_ok[gen_idx][1:n_a]
        obs56 = obs_Y56[obs_idx][1:n_a]
        gen56 = gen_Y56_ok[gen_idx][1:n_a]

        w1_raw_28 = get_w1(obs28, gen28)
        w1_raw_56 = get_w1(obs56, gen56)

        w1_log_28 = get_w1(safe_log.(obs28), safe_log.(gen28))
        w1_log_56 = get_w1(safe_log.(obs56), safe_log.(gen56))

        fold28 = exp(w1_log_28); pct28 = 100*(fold28 - 1)
        fold56 = exp(w1_log_56); pct56 = 100*(fold56 - 1)

        push!(w1_rows, (scenario, a, "Y28", w1_log_28, fold28, pct28, w1_raw_28, n_obs_a, n_gen_a))
        push!(w1_rows, (scenario, a, "Y56", w1_log_56, fold56, pct56, w1_raw_56, n_obs_a, n_gen_a))
    end

    # training runtime (optional)
    train_runtime_path = joinpath(dirname(model_path), "t_run_gan_train.jld2")
    train_seconds = NaN
    if isfile(train_runtime_path)
        t_run = JLD2.load_object(train_runtime_path)
        if hasproperty(t_run, :time)
            train_seconds = getproperty(t_run, :time)
        end
    end

    # ----------------------------
    # Write per-scenario outputs
    # ----------------------------
    df_summary = DataFrame(
        method = "GAN",
        scenario = scenario,
        model_path = model_path,
        eval_data_path = string(eval_data_path),
        sampling_mode = string(sampling_mode),
        n_per_arm = n_per_arm,
        n_gen_ok = n_ok,
        train_seconds = train_seconds,

        mu_log_dmax_hat = μ_logd_hat,
        mu_log_dmax_ci_lo = μ_logd_ci[1],
        mu_log_dmax_ci_hi = μ_logd_ci[2],
        sigma_log_dmax_hat = σ_logd_hat,
        sigma_log_dmax_ci_lo = σ_logd_ci[1],
        sigma_log_dmax_ci_hi = σ_logd_ci[2],
        mu_log_dmax_truth = mu_log_dmax_truth,
        sigma_log_dmax_truth = sigma_log_dmax_truth,
        pct_bias_mu_log_dmax = bias_μ_logd,
        pct_bias_sigma_log_dmax = bias_σ_logd,
        w1_log_dmax = w1_logd,
        fold_w1_log_dmax = fold_logd,
        pct_w1_log_dmax = pct_logd,

        mu_logit_wOR_hat = μ_logitw_hat,
        mu_logit_wOR_ci_lo = μ_logitw_ci[1],
        mu_logit_wOR_ci_hi = μ_logitw_ci[2],
        sigma_logit_wOR_hat = σ_logitw_hat,
        sigma_logit_wOR_ci_lo = σ_logitw_ci[1],
        sigma_logit_wOR_ci_hi = σ_logitw_ci[2],
        mu_logit_wOR_truth = mu_logit_wOR_truth,
        sigma_logit_wOR_truth = sigma_logit_wOR_truth,
        pct_bias_mu_logit_wOR = bias_μ_logitw,
        pct_bias_sigma_logit_wOR = bias_σ_logitw,
        w1_logit_wOR = w1_logitw,
        wOR_ref_p0 = wOR_ref_p0,
        w1_logit_wOR_probpoint_at_p0 = wor_pp_at_p0,

        # outcomes — pooled
        w1_Y28_raw_all = w1_Y28_raw_all,
        w1_Y56_raw_all = w1_Y56_raw_all,

        w1_logY28_all = w1_logY28_all,
        w1_logY56_all = w1_logY56_all,
        fold_Y28_all = fold_Y28_all,
        fold_Y56_all = fold_Y56_all,
        pct_Y28_all = pct_Y28_all,
        pct_Y56_all = pct_Y56_all
    )

    df_samples = DataFrame(
        method = fill("GAN", n_ok),
        scenario = fill(scenario, n_ok),
        sample_id = collect(1:n_ok),
        arm = arm_gen_ok,
        dmax = gen_dmax_ok,
        wOR = gen_wOR_ok,
        log_dmax = gen_logd_ok,
        logit_wOR = gen_logitw_ok,
        Y28 = gen_Y28_ok,
        Y56 = gen_Y56_ok,
        logY28 = safe_log.(gen_Y28_ok),
        logY56 = safe_log.(gen_Y56_ok)
    )

    CSV.write(joinpath(out_dir, "gan_eval_summary.csv"), df_summary)
    CSV.write(joinpath(out_dir, "gan_eval_w1_by_arm.csv"), w1_rows)
    CSV.write(joinpath(out_dir, "gan_eval_samples.csv"), df_samples)

    # Diagnostics PNGs (optional): now also show log-scale outcome overlays
    p1 = histogram(df_samples.log_dmax; normalize=:probability, alpha=0.5, label="Generated", title="log(dmax) — $scenario")
    histogram!(p1, truth_logd; normalize=:probability, alpha=0.5, label="Truth draw")
    savefig(p1, joinpath(out_dir, "diag_log_dmax.png"))

    p2 = histogram(df_samples.logit_wOR; normalize=:probability, alpha=0.5, label="Generated", title="logit(wOR) — $scenario")
    histogram!(p2, truth_logitw; normalize=:probability, alpha=0.5, label="Truth draw")
    savefig(p2, joinpath(out_dir, "diag_logit_wOR.png"))

    p3 = histogram(df_samples.logY28; normalize=:probability, alpha=0.5, label="Generated", title="log(Y28) pooled — $scenario")
    histogram!(p3, safe_log.(obs_Y28); normalize=:probability, alpha=0.5, label="Observed eval")
    savefig(p3, joinpath(out_dir, "diag_logY28_pooled.png"))

    p4 = histogram(df_samples.logY56; normalize=:probability, alpha=0.5, label="Generated", title="log(Y56) pooled — $scenario")
    histogram!(p4, safe_log.(obs_Y56); normalize=:probability, alpha=0.5, label="Observed eval")
    savefig(p4, joinpath(out_dir, "diag_logY56_pooled.png"))

    # accumulate combined outputs
    global all_summary = vcat(all_summary, df_summary)
    global all_w1_by_arm = vcat(all_w1_by_arm, w1_rows)
    global all_samples = vcat(all_samples, df_samples)

    println("Saved scenario outputs in: ", out_dir)
end

############################
# 8) Write combined outputs
############################
CSV.write(joinpath(out_root, "gan_eval_summary_all.csv"), all_summary)
CSV.write(joinpath(out_root, "gan_eval_w1_by_arm_all.csv"), all_w1_by_arm)
CSV.write(joinpath(out_root, "gan_eval_samples_all.csv"), all_samples)

println("\nWrote combined outputs in: ", out_root)
println("  gan_eval_summary_all.csv")
println("  gan_eval_w1_by_arm_all.csv")
println("  gan_eval_samples_all.csv")
