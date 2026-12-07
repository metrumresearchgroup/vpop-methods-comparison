############################################################
# surrogate_train_dense.jl
#
# Surrogate-only training for MAPK QSP: CONDITIONAL on regimen
# Multi-endpoint: Y28 + Y56 (CELLS)
#
# Trains S([log(dmax); logit(wOR); onehot(arm)]) -> [log(Y28)-1; log(Y56)-1]
#
# Outputs:
#   artifacts/surr_dense/surrogate_model.jld2
#   artifacts/surr_dense/loss_surrogate.csv
#
# Notes:
#   - Uses TRUE ODE to generate training pairs (θ, arm) -> endpoints.
#   - No GAN training here.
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
using Random
using CSV
using RData
using Tidier
using ComponentArrays
using UnPack
using Statistics
using DataFrames
using JLD2
using Plots
using StatsPlots

Random.seed!(1111)

############################
# 1) Hyperparameters / configuration
############################
HP = (
    # Surrogate training
    n_surr            = 6000,
    batch_size        = 512,
    epochs            = 200,          # or use steps instead
    s_optimizer       = ADAM(1e-3),

    # Support / clamps for dmax (training support)
    dmin              = 0.01,
    dmax              = 0.20,
    clamp_to_support  = true,

    # Support / clamps for wOR (logit space)
    wor_eps           = 1f-6,
    wor_logit_min     = -25.0,
    wor_logit_max     =  25.0,

    # Arms to include
    arm_keep          = ["pbo", "cobi", "cetu+erki", "cobi+erki"],

    # Output folder (relative to this script dir)
    out_dir           = "artifacts/surr_dense",

    # Diagnostics
    print_every       = 10
)

############################
# 2) Load model + helpers
############################
include(@projectroot("script", "gan", "funcs.jl"))
include(@projectroot("model", "julia", "mapk.jl"))

tspan = (0.0, 56.0)
prob  = ODEProblem(mapkQSP!, u0, tspan, p)

train_data   = load(@projectroot("data", "derived", "sims-train.rds"))
train_params = load(@projectroot("data", "derived", "params-train.rds"))

# Keep only requested arms
observations = @eval @filter(train_data, arm in $HP.arm_keep)

# Align "true params" to observed IDs (used only to build median baseline prob0)
ids_obs = unique(observations.ID)
train_params_sub = train_params[in.(train_params.ID, Ref(ids_obs)), :]

println("IDs in observations:      ", length(ids_obs))
println("IDs in params-train full: ", length(unique(train_params.ID)))
println("IDs in params subset:     ", length(unique(train_params_sub.ID)))

# Baseline prob0 using medians
u0_med, p_med = compute_mean_params(train_params_sub, prob)
prob0 = remake(prob; u0=u0_med, p=p_med)

############################
# 3) Regimen callbacks (per-arm)
############################
cmt_map = Dict(
    10 => :MEKi_gut,
    7  => :RTK1i_blood,
    12 => :ERKi_gut
)

cb_by_arm = Dict{String,Any}()

cb_by_arm["pbo"] = nothing

cb_by_arm["cobi"] = ev(; odeprob=prob0,
    time=0.0, amt=60.0, ii=1.0, addl=20,
    cmt=10, cmt_map=cmt_map
)

cb_by_arm["cetu+erki"] = CallbackSet(
    ev(; odeprob=prob0, time=0.0, amt=450.0, ii=7.0, addl=7,  cmt=7,  cmt_map=cmt_map),
    ev(; odeprob=prob0, time=0.0, amt=400.0, ii=1.0, addl=20, cmt=12, cmt_map=cmt_map)
)

cb_by_arm["cobi+erki"] = CallbackSet(
    ev(; odeprob=prob0, time=0.0, amt=60.0,  ii=1.0, addl=20, cmt=10, cmt_map=cmt_map),
    ev(; odeprob=prob0, time=0.0, amt=400.0, ii=1.0, addl=20, cmt=12, cmt_map=cmt_map)
)

for a in HP.arm_keep
    haskey(cb_by_arm, a) || error("No callback defined for arm=$(a)")
end

############################
# 4) Utilities (features, transforms, clamping)
############################
logYfeat(y) = log(y) - 1.0

sigmoid(x) = 1f0 / (1f0 + exp(-x))
logit_to_prob(x) = 1.0 / (1.0 + exp(-x))

stack2(v1::AbstractVector, v2::AbstractVector) = permutedims(hcat(v1, v2))  # (2, N)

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

############################
# 5) TRUE ODE endpoints (labels for surrogate)
############################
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
        return (NaN32, NaN32)
    end

    y28 = sol(28.0)[:CELLS]
    y56 = sol(56.0)[:CELLS]

    if !(isfinite(y28) && isfinite(y56)) || y28 <= 0 || y56 <= 0
        return (NaN32, NaN32)
    end

    return (Float32(y28), Float32(y56))
end

############################
# 6) Arm encoding
############################
arms = collect(HP.arm_keep)
K    = length(arms)
arm_to_idx = Dict(a => i for (i, a) in enumerate(arms))

function onehot_arm(a::AbstractString, arm_to_idx::Dict{String,Int}, K::Int)
    v = zeros(Float32, K)
    v[arm_to_idx[a]] = 1f0
    return v
end

############################
# 7) Build surrogate training set via ODE sampling
############################
println("\n[Surrogate] Generating training set via TRUE ODE...")

logd_s   = rand(Uniform(log(HP.dmin), log(HP.dmax)), HP.n_surr)
logitw_s = rand(Uniform(HP.wor_logit_min, HP.wor_logit_max), HP.n_surr)

# Apply clamps if desired (keeps sampling stable if bounds get edited later)
logd_s   = clamp_logd(Float32.(logd_s), HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
logitw_s = clamp_logit_wor(Float32.(logitw_s); eps=HP.wor_eps, lo=HP.wor_logit_min, hi=HP.wor_logit_max)

dmax_s = exp.(Float64.(logd_s))
wOR_s  = logit_to_prob.(Float64.(logitw_s))

arm_idx_s = rand(1:K, HP.n_surr)
arm_s     = [arms[i] for i in arm_idx_s]
A_s       = hcat([onehot_arm(a, arm_to_idx, K) for a in arm_s]...)  # (K, n_surr)

Y28_s = Vector{Float32}(undef, HP.n_surr)
Y56_s = Vector{Float32}(undef, HP.n_surr)

n_bad = 0
for i in 1:HP.n_surr
    y28, y56 = compute_outputs(dmax_s[i], wOR_s[i], arm_s[i])
    Y28_s[i] = y28
    Y56_s[i] = y56
    n_bad += (isnan(y28) || isnan(y56)) ? 1 : 0
end
println("Generated: $(HP.n_surr) samples; bad/NaN: $n_bad")

# Filter invalid rows (important!)
good = findall(i -> isfinite(Y28_s[i]) && isfinite(Y56_s[i]) && Y28_s[i] > 0 && Y56_s[i] > 0,
               1:HP.n_surr)

println("Keeping valid samples: ", length(good), " / ", HP.n_surr)

logd_s   = logd_s[good]
logitw_s = logitw_s[good]
A_s      = A_s[:, good]
Y28_s    = Y28_s[good]
Y56_s    = Y56_s[good]

Xθ_s     = stack2(logd_s, logitw_s)                                        # (2, N)
X_in_s   = vcat(Xθ_s, A_s)                                                 # (2+K, N)
Y_feat_s = stack2(Float32.(logYfeat.(Y28_s)), Float32.(logYfeat.(Y56_s)))  # (2, N)

N = size(X_in_s, 2)

############################
# 8) Define surrogate network
############################
surrogate = Chain(
    Dense(2 + K, 64, leakyrelu),
    Dense(64, 64, leakyrelu),
    Dense(64, 2)  # [feat28, feat56]
)

loss_mse(ŷ, y) = Flux.mse(ŷ, y)

opt_state = Flux.setup(HP.s_optimizer, surrogate);

############################
# 9) Mini-batch training loop
############################
println("\n[Surrogate] Training...")
loss_hist = Float32[]

for epoch in 1:HP.epochs
    # shuffle indices
    perm = randperm(N)

    # iterate batches
    for bstart in 1:HP.batch_size:N
        bend = min(bstart + HP.batch_size - 1, N)
        idx  = perm[bstart:bend]

        Xb = X_in_s[:, idx]
        Yb = Y_feat_s[:, idx]

        grads = Flux.gradient(surrogate) do m
            loss_mse(m(Xb), Yb)
        end
        Flux.update!(opt_state, surrogate, grads[1])
    end

    # full-batch training loss monitor (cheap enough)
    L = Float32(loss_mse(surrogate(X_in_s), Y_feat_s))
    push!(loss_hist, L)

    if epoch % HP.print_every == 0
        println("Epoch $epoch / $(HP.epochs) | loss = $(round(L, sigdigits=5))")
    end
end

############################
# 10) Save artifact
############################
out_dir = joinpath(@__DIR__, HP.out_dir)
mkpath(out_dir)

model_path = joinpath(out_dir, "surrogate_model.jld2")
jldsave(model_path;
    HP=HP,
    arms=arms,
    arm_to_idx=arm_to_idx,
    surrogate=surrogate
)

df_loss = DataFrame(epoch = 1:length(loss_hist), loss = Float64.(loss_hist))
CSV.write(joinpath(out_dir, "loss_surrogate.csv"), df_loss)

println("\nSaved surrogate artifact:")
println("  ", model_path)
println("Saved loss curve:")
println("  ", joinpath(out_dir, "loss_surrogate.csv"))

############################
# 11) Example usage (quick sanity check)
############################
# Predict endpoints for a random (θ, arm), returning Y28,Y56 in original scale
function surrogate_predict_Y(dmax::Float64, wOR::Float64, arm::String;
                             surrogate=surrogate, arms=arms, arm_to_idx=arm_to_idx)
    K = length(arms)
    A = onehot_arm(arm, arm_to_idx, K)

    logd   = Float32(log(dmax))
    wORc   = clamp(Float32(wOR), HP.wor_eps, 1f0-HP.wor_eps)
    logitw = Float32(log(wORc / (1f0 - wORc)))

    x = vcat(Float32[logd, logitw], A)            # (2+K,)
    ŷ = surrogate(reshape(x, :, 1))              # (2,1)

    feat28 = ŷ[1,1]
    feat56 = ŷ[2,1]

    # invert feat: feat = log(Y) - 1  =>  Y = exp(feat + 1)
    Y28 = exp(Float64(feat28 + 1f0))
    Y56 = exp(Float64(feat56 + 1f0))
    return (Y28, Y56)
end

# quick check
dtest = 0.05
wtest = 0.6
armt  = arms[1]
y28_hat, y56_hat = surrogate_predict_Y(dtest, wtest, armt)
println("\nSanity check prediction for dmax=$dtest, wOR=$wtest, arm=$armt:")
println("  Ŷ28=$(round(y28_hat, sigdigits=5)), Ŷ56=$(round(y56_hat, sigdigits=5))")

############################
# 10b) Visual / quantitative check: observed vs predicted
############################

println("\n[Surrogate] Visual check: observed vs predicted (train set)")

out_dir = joinpath(@__DIR__, HP.out_dir)
mkpath(out_dir)

# --- Build paired observed endpoints per (arm, ID) ---
obs_end = observations[in.(observations.time, Ref((28.0, 56.0))), :]

wide_obs = unstack(obs_end, [:arm, :ID], :time, :Y)
rename!(wide_obs, Dict(Symbol("28.0") => :Y28_obs, Symbol("56.0") => :Y56_obs))
wide_obs = wide_obs[completecases(wide_obs[:, [:Y28_obs, :Y56_obs]]), :]

println("Paired observed rows: ", nrow(wide_obs))
println("Arms present: ", unique(wide_obs.arm))

# --- Auto-detect parameter column names (ID, dmax, wOR) ---
println("\n[Surrogate] Inspecting parameter table columns...")
println("train_params_sub columns:\n  ", join(string.(names(train_params_sub)), ", "))

# Always save a column list for easy inspection
CSV.write(joinpath(out_dir, "train_params_sub_columns_preview.csv"),
          DataFrame(colname = string.(names(train_params_sub))))

function find_col_by_patterns(df::DataFrame, patterns::Vector{Regex})
    for nm in names(df)
        s = String(nm)
        for r in patterns
            if occursin(r, s)
                return nm
            end
        end
    end
    return nothing
end

id_col = "ID" 

dmax_col = find_col_by_patterns(train_params_sub, [
    r"(?i)^dmax$", r"(?i)d_max", r"(?i)\bdmax\b"
])

wor_col  = find_col_by_patterns(train_params_sub, [
    r"(?i)^wor$", r"(?i)^wOR$", r"(?i)w_or", r"(?i)\bwor\b"
])

if dmax_col === nothing || wor_col === nothing
    println("\n⚠️  Could not auto-detect parameter columns:")
    println("  dmax_col = ", dmax_col)
    println("  wor_col  = ", wor_col)
    println("Inspect: ", joinpath(out_dir, "train_params_sub_columns_preview.csv"))
    error("Missing required parameter columns for plotting section. Please set dmax_col and wor_col manually.")
end

println("\nDetected parameter columns:")
println("  ID   = ", id_col)
println("  dmax = ", dmax_col)
println("  wOR  = ", wor_col)

# --- Join observed endpoints with parameters (normalize names to :dmax, :wOR) ---
df_chk = leftjoin(wide_obs, train_params_sub[:, [id_col, dmax_col, wor_col]], on=id_col)
rename!(df_chk, Dict(dmax_col => :dmax, wor_col => :wOR))

df_chk = df_chk[completecases(df_chk[:, [:dmax, :wOR]]), :]

println("Rows with params joined: ", nrow(df_chk))

# --- Build surrogate input matrix for df_chk and predict ---
@unpack wor_eps, clamp_to_support, dmin, dmax, wor_logit_min, wor_logit_max = HP

function build_surrogate_inputs(dmax_vec::AbstractVector, wOR_vec::AbstractVector,
                                arm_vec::AbstractVector{<:AbstractString};
                                arm_to_idx::Dict{String,Int}, K::Int,
                                wor_eps::Float32, clamp_to_support::Bool,
                                dmin::Float64, dmax::Float64,
                                wor_logit_min::Float32, wor_logit_max::Float32)

    N = length(dmax_vec)
    @assert length(wOR_vec) == N
    @assert length(arm_vec) == N

    logd   = Float32.(log.(Float64.(dmax_vec)))
    wORc   = clamp.(Float32.(wOR_vec), wor_eps, 1f0 - wor_eps)
    logitw = Float32.(log.(wORc ./ (1f0 .- wORc)))

    if clamp_to_support
        logd   = clamp_logd(logd, dmin, dmax; enabled=true)
        logitw = clamp_logit_wor(logitw; eps=wor_eps, lo=wor_logit_min, hi=wor_logit_max)
    end

    A = Matrix{Float32}(undef, K, N)
    for i in 1:N
        a = String(arm_vec[i])
        A[:, i] = onehot_arm(a, arm_to_idx, K)
    end

    Xθ = stack2(logd, logitw)  # (2, N)
    return vcat(Xθ, A)         # (2+K, N)
end

X_chk = build_surrogate_inputs(df_chk.dmax, df_chk.wOR, Vector{String}(df_chk.arm);
                               arm_to_idx=arm_to_idx, K=K,
                               wor_eps=wor_eps, clamp_to_support=clamp_to_support,
                               dmin=Float64(dmin), dmax=Float64(dmax),
                               wor_logit_min=Float32(wor_logit_min), wor_logit_max=Float32(wor_logit_max))

Yhat_feat = surrogate(X_chk)  # (2, N)

# invert feat: feat = log(Y) - 1  =>  Y = exp(feat + 1)
df_chk.Y28_pred = exp.(Float64.(vec(Yhat_feat[1, :]) .+ 1f0))
df_chk.Y56_pred = exp.(Float64.(vec(Yhat_feat[2, :]) .+ 1f0))

# --- Metrics on log scale ---
function rmse_log(obs::AbstractVector, pred::AbstractVector)
    e = log.(Float64.(pred)) .- log.(Float64.(obs))
    return sqrt(mean(e .^ 2))
end

function median_fold_error(obs::AbstractVector, pred::AbstractVector)
    e = abs.(log.(Float64.(pred)) .- log.(Float64.(obs)))
    return exp(median(e))  # median multiplicative error factor
end

rmse28 = rmse_log(df_chk.Y28_obs, df_chk.Y28_pred)
rmse56 = rmse_log(df_chk.Y56_obs, df_chk.Y56_pred)
mfe28  = median_fold_error(df_chk.Y28_obs, df_chk.Y28_pred)
mfe56  = median_fold_error(df_chk.Y56_obs, df_chk.Y56_pred)

println("\nMetrics (train sanity check):")
println("  Log-RMSE:         Y28 = $(round(rmse28, sigdigits=5)), Y56 = $(round(rmse56, sigdigits=5))")
println("  Median fold error: Y28 = $(round(mfe28, sigdigits=5))×, Y56 = $(round(mfe56, sigdigits=5))×")

# --- Plot helpers ---
function scatter_obs_pred(df::DataFrame, yobs::Symbol, ypred::Symbol; title::String, fname::String)
    x = Float64.(df[!, yobs])
    y = Float64.(df[!, ypred])

    # guard: drop nonpositive (log scale)
    keep = (x .> 0) .& (y .> 0) .& isfinite.(x) .& isfinite.(y)
    x = x[keep]; y = y[keep]

    lo = min(minimum(x), minimum(y))
    hi = max(maximum(x), maximum(y))

    p = scatter(x, y;
        xscale=:log10, yscale=:log10,
        xlabel=String(yobs), ylabel=String(ypred),
        title=title, label="",
        markersize=3, alpha=0.6)

    plot!(p, [lo, hi], [lo, hi]; lw=2, label="y=x")
    savefig(p, joinpath(out_dir, fname))
    return p
end

# --- Overall plots ---
scatter_obs_pred(df_chk, :Y28_obs, :Y28_pred; title="Observed vs Predicted (Y28) — all arms", fname="obs_vs_pred_Y28_all.png")
scatter_obs_pred(df_chk, :Y56_obs, :Y56_pred; title="Observed vs Predicted (Y56) — all arms", fname="obs_vs_pred_Y56_all.png")

# --- Per-arm grids ---
arms_present = unique(df_chk.arm)

plots28 = []
plots56 = []

for a in arms_present
    dfa = df_chk[df_chk.arm .== a, :]
    push!(plots28, scatter_obs_pred(dfa, :Y28_obs, :Y28_pred; title="Y28 — arm=$(a)", fname="__tmp.png"))
    push!(plots56, scatter_obs_pred(dfa, :Y56_obs, :Y56_pred; title="Y56 — arm=$(a)", fname="__tmp.png"))
end

p28_grid = plot(plots28...; layout=(ceil(Int, length(plots28)/2), 2), size=(1000, 800))
savefig(p28_grid, joinpath(out_dir, "obs_vs_pred_Y28_by_arm.png"))

p56_grid = plot(plots56...; layout=(ceil(Int, length(plots56)/2), 2), size=(1000, 800))
savefig(p56_grid, joinpath(out_dir, "obs_vs_pred_Y56_by_arm.png"))

# --- Save comparison table ---
CSV.write(joinpath(out_dir, "obs_pred_check.csv"), df_chk)

println("\nSaved outputs to:")
println("  ", out_dir)
println("  obs_vs_pred_Y28_all.png")
println("  obs_vs_pred_Y56_all.png")
println("  obs_vs_pred_Y28_by_arm.png")
println("  obs_vs_pred_Y56_by_arm.png")
println("  obs_pred_check.csv")
println("  train_params_sub_columns_preview.csv")



############################
# 10c) Boxplots: Observed vs Predicted by arm
############################
println("\n[Surrogate] Boxplot comparison (Observed vs Predicted by arm)")

# log-scale values
df_chk.logY28_obs  = log.(Float64.(df_chk.Y28_obs))
df_chk.logY28_pred = log.(Float64.(df_chk.Y28_pred))
df_chk.logY56_obs  = log.(Float64.(df_chk.Y56_obs))
df_chk.logY56_pred = log.(Float64.(df_chk.Y56_pred))

# Convert to long format
function make_long(df, obs_col, pred_col, endpoint)
    n = nrow(df)

    DataFrame(
        arm = vcat(df.arm, df.arm),
        source = vcat(fill("Observed", n), fill("Predicted", n)),
        endpoint = fill(endpoint, 2n),
        value = vcat(df[!, obs_col], df[!, pred_col])
    )
end

df_long28 = make_long(df_chk, :logY28_obs, :logY28_pred, "Y28")
df_long56 = make_long(df_chk, :logY56_obs, :logY56_pred, "Y56")

function boxplot_obs_pred(df_long; title, fname=nothing)
    p = groupedboxplot(
        string.(df_long.arm),
        df_long.value,
        group=df_long.source,
        bar_position=:dodge,
        xlabel="Arm",
        ylabel="log(Y)",
        title=title,
        legend=:topright,
        xrotation=45
    )

    if fname !== nothing
        savefig(p, joinpath(out_dir, fname))
    end
    return p
end

p28 = boxplot_obs_pred(
    df_long28;
    title="Y28",
    fname="boxplot_logY28_obs_vs_pred_by_arm.png"
)

p56 = boxplot_obs_pred(
    df_long56;
    title="Y56",
    fname="boxplot_logY56_obs_vs_pred_by_arm.png"
)

# Combine into one figure
p_combined = plot(p28, p56; layout=(1,2), size=(1200, 500))
savefig(p_combined, joinpath(out_dir, "boxplot_logY28_Y56_obs_vs_pred_by_arm_combined.png"))

println("Saved:")
println("  boxplot_logY28_obs_vs_pred_by_arm.png")
println("  boxplot_logY56_obs_vs_pred_by_arm.png")
println("  boxplot_logY28_Y56_obs_vs_pred_by_arm_combined.png")