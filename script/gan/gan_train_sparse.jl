############################################################
# gan_train_sparse.jl
#
# GAN for PMx Modeling (MAPK QSP): CONDITIONAL on regimen
#   MULTI-ENDPOINT (Y28 + Y56) + (dmax + wOR)
#
# Training scenario: Sparse information (Nobs = 10 per arm)
# Dataset: data/derived/sims-qsp.rds
#
# This script:
#   1) Loads sparse training data and constructs per-arm callbacks
#   2) Trains a surrogate S([θ; arm]) -> [log(Y28)-1, log(Y56)-1]
#   3) Trains GAN (G + D) using surrogate gradients (optional true-ODE injections)
#   4) Saves trained model artifact + training diagnostics + training runtime
#
# IMPORTANT:
#   - No benchmark evaluation / 1000-per-arm generation here.
#     That belongs in gan_eval.jl (run on sims-test.rds).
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
# 1) Hyperparameters / configuration
############################
HP = (
    # GAN
    latent_dim        = 4,
    batch_size        = 32,   # sparse-safe; must be <= n_obs after pairing
    epochs            = 200,  # often needs more epochs when data are sparse

    # Optimizers
    d_optimizer       = ADAM(5e-4, (0.5, 0.999)),
    g_optimizer       = ADAM(5e-4, (0.5, 0.999)),
    s_optimizer       = ADAM(1e-3),

    # Stabilizers
    label_noise       = 0.00f0,
    d_steps_per_epoch = 5,

    # Surrogate training
    n_surr            = 6000,
    surr_train_steps  = 2500,

    # Support / clamps for dmax (training support)
    dmin              = 0.01,
    dmax              = 0.20,
    clamp_to_support  = true,

    # Support / clamps for wOR (logit space)
    wor_eps           = 1f-6,
    wor_logit_min     = -25.0,  # you may later tighten to ~[-14,14]
    wor_logit_max     =  25.0,

    # D background fake (helps D learn outside observed region)
    use_bg_fake       = true,
    bg_fake_frac      = 0.50,
    bg_Ymin           = 0.01,
    bg_Ymax           = 10.0,

    # D true-ODE fake injection (teaches D not to overfit surrogate artifacts)
    use_true_fakes    = true,
    truthD_every      = 5,
    truthD_batch      = 128,

    # True-ODE diagnostic for G (sparse)
    diag_every        = 10,

    # Live plotting / training diagnostics
    plot_every        = 1,
    show_window       = true,

    # Arms to include in training
    arm_keep          = ["pbo", "cobi", "cetu+erki", "cobi+erki"],

    # Output folder (relative to this script dir)
    out_dir           = "artifacts/gan_sparse"
)

############################
# 2) Load model + helpers
############################
# funcs.jl is assumed to contain:
#   - compute_mean_params(df, prob)
#   - ev(; odeprob=..., time, amt, ii, addl, cmt, cmt_map=...)
include(@projectroot("script", "gan", "funcs.jl"))
include(@projectroot("model", "julia", "mapk.jl"))

tspan = (0.0, 56.0)
prob  = ODEProblem(mapkQSP!, u0, tspan, p)

# SPARSE dataset
train_data   = load(@projectroot("data", "derived", "sims-qsp.rds"))
train_params = load(@projectroot("data", "derived", "params-train.rds"))

# Keep only requested arms
observations = @eval @filter(train_data, arm in $HP.arm_keep)

# Align "true params" to observed IDs (used only to build median baseline prob0)
ids_obs = unique(observations.ID)
train_params_sub = train_params[in.(train_params.ID, Ref(ids_obs)), :]

println("IDs in observations:      ", length(ids_obs))
println("IDs in params-train full: ", length(unique(train_params.ID)))
println("IDs in params subset:     ", length(unique(train_params_sub.ID)))

# Build baseline prob0 using medians (your helper)
u0_med, p_med = compute_mean_params(train_params_sub, prob)
prob0 = remake(prob; u0=u0_med, p=p_med)

############################
# 3) Regimen callbacks (per-arm)
############################
# Mapping of dosing compartment index to model state symbol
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
# 4) Paired endpoints: Y(28) and Y(56) per (arm, ID)
############################
obs_end = observations[in.(observations.time, Ref((28.0, 56.0))), :]

wide = unstack(obs_end, [:arm, :ID], :time, :Y)
rename!(wide, Dict(Symbol("28.0") => :Y28, Symbol("56.0") => :Y56))
wide = wide[completecases(wide[:, [:Y28, :Y56]]), :]

println("Loaded paired observations: N = ", nrow(wide))
println("Arms present in wide: ", unique(wide.arm))

############################
# 5) Arm encoding + observed arrays
############################
arms = collect(HP.arm_keep)
K    = length(arms)

arm_to_idx = Dict(a => i for (i, a) in enumerate(arms))

function onehot_arm(a::AbstractString, arm_to_idx::Dict{String,Int}, K::Int)
    v = zeros(Float32, K)
    v[arm_to_idx[a]] = 1f0
    return v
end

obs_arm = Vector{String}(wide.arm)
obs_Y28 = Float32.(wide.Y28)
obs_Y56 = Float32.(wide.Y56)
n_obs   = length(obs_Y28)

# One-hot arm matrix for each observed row: (K, n_obs)
obs_A = hcat([onehot_arm(a, arm_to_idx, K) for a in obs_arm]...)

# Sparse safety: don't allow batch_size > available paired rows
if HP.batch_size > n_obs
    error("HP.batch_size=$(HP.batch_size) > n_obs=$(n_obs). Reduce batch_size for sparse training.")
end

############################
# 6) Utilities (features, clamping, batching)
############################
logYfeat(y) = log(y) - 1.0
as_row(x::AbstractVector) = reshape(x, 1, :)
sigmoid(x) = 1f0 / (1f0 + exp(-x))
logit_to_prob(x) = 1.0 / (1.0 + exp(-x))
stack2(v1::AbstractVector, v2::AbstractVector) = permutedims(hcat(v1, v2))  # (2, B)

function cat_feat_arm(x::AbstractMatrix, A::AbstractMatrix)
    @assert size(x, 2) == size(A, 2)
    return vcat(x, A)
end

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
# 7) TRUE ODE endpoints (used by surrogate training + diagnostics)
############################
function compute_outputs(dmax, wOR, arm::AbstractString; prob=prob0, clamp_eps=1f-6)
    dmax_ = max(dmax, clamp_eps)
    wOR_  = clamp(wOR, clamp_eps, 1 - clamp_eps)

    p_new = ComponentArray(prob.p)
    p_new[:dmax] = dmax_
    p_new[:wOR]  = wOR_

    cb = cb_by_arm[arm]
    prob_ = remake(prob; p=p_new, callback=cb)

    # Use regular saveat for stable interpolation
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
# 8) Networks (conditional)
############################
generator = Chain(
    Dense(HP.latent_dim, 16, leakyrelu),
    Dense(16, 16, leakyrelu),
    Dense(16, 2)  # [log(dmax), logit(wOR)]
)

surrogate = Chain(
    Dense(2 + K, 64, leakyrelu),
    Dense(64, 64, leakyrelu),
    Dense(64, 2)  # [feat28, feat56]
)

discriminator = Chain(
    Dense(2 + K, 32, leakyrelu),
    Dense(32, 32, leakyrelu),
    Dense(32, 16, leakyrelu),
    Dense(16, 1, sigmoid)  # P(fake)
)

############################
# 9) Losses + optimizer state
############################
loss_bce(pred, labels) = Flux.binarycrossentropy(pred, labels)

d_opt_state = Flux.setup(HP.d_optimizer, discriminator)
g_opt_state = Flux.setup(HP.g_optimizer, generator)
s_opt_state = Flux.setup(HP.s_optimizer, surrogate)

# Initialize G near baseline
dmax0 = Float32(prob0.p[:dmax])
wOR0  = Float32(prob0.p[:wOR])
wOR0c = clamp(wOR0, HP.wor_eps, 1f0 - HP.wor_eps)
logit_wOR0 = Float32(log(wOR0c / (1f0 - wOR0c)))
generator[end].bias .= Float32[log(dmax0 * 1.1f0), logit_wOR0]

############################
# 10) Train surrogate
############################
println("\n[Surrogate] Training...")

logd_s   = rand(Uniform(log(HP.dmin), log(HP.dmax)), HP.n_surr)
logitw_s = rand(Uniform(HP.wor_logit_min, HP.wor_logit_max), HP.n_surr)

dmax_s = exp.(logd_s)
wOR_s  = logit_to_prob.(logitw_s)

arm_idx_s = rand(1:K, HP.n_surr)
arm_s     = [arms[i] for i in arm_idx_s]
A_s       = hcat([onehot_arm(a, arm_to_idx, K) for a in arm_s]...)  # (K, n_surr)

Y28_s = Vector{Float32}(undef, HP.n_surr)
Y56_s = Vector{Float32}(undef, HP.n_surr)

for i in 1:HP.n_surr
    y28, y56 = compute_outputs(dmax_s[i], wOR_s[i], arm_s[i])
    Y28_s[i] = y28
    Y56_s[i] = y56
end

Xθ_s     = stack2(Float32.(logd_s), Float32.(logitw_s))  # (2, n_surr)
X_in_s   = vcat(Xθ_s, A_s)                               # (2+K, n_surr)
Y_feat_s = stack2(Float32.(logYfeat.(Y28_s)), Float32.(logYfeat.(Y56_s)))  # (2, n_surr)

for step in 1:HP.surr_train_steps
    grads = Flux.gradient(surrogate) do m
        Flux.mse(m(X_in_s), Y_feat_s)
    end
    Flux.update!(s_opt_state, surrogate, grads[1])

    if step % 250 == 0
        println("  step $step / $(HP.surr_train_steps)")
    end
end

############################
# 11) GAN training loop
############################
println("\n[GAN] Training...")

d_losses      = Float32[]
g_losses_surr = Float32[]
g_losses_true = Float32[]
g_true_epochs = Int[]

p_live = plot(title="Training losses (live)", xlabel="Epoch", ylabel="Loss", legend=:topright)
display(p_live)
if HP.show_window
    try; gui(); catch; end
end

t_run = @timed begin
    for epoch in 1:HP.epochs

        # ----------------------------
        # (A) Discriminator update
        # ----------------------------
        idx = rand(1:n_obs, HP.batch_size)

        real_x = stack2(Float32.(logYfeat.(obs_Y28[idx])),
                        Float32.(logYfeat.(obs_Y56[idx])))  # (2, B)
        real_A = obs_A[:, idx]                              # (K, B)
        X_real = cat_feat_arm(real_x, real_A)               # (2+K, B)

        z = randn(Float32, HP.latent_dim, HP.batch_size)
        θ = generator(z)                                    # (2, B)

        logd   = clamp_logd(vec(θ[1, :]), HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
        logitw = clamp_logit_wor(vec(θ[2, :]); eps=HP.wor_eps, lo=HP.wor_logit_min, hi=HP.wor_logit_max)

        Xθ_fake   = stack2(logd, logitw)                    # (2, B)
        X_in_fake = vcat(Xθ_fake, real_A)                   # (2+K, B)
        fake_x    = surrogate(X_in_fake)                    # (2, B)
        X_fake    = cat_feat_arm(fake_x, real_A)            # (2+K, B)

        # Background fakes: random endpoints + random arms
        if HP.use_bg_fake
            n_bg   = Int(round(HP.bg_fake_frac * HP.batch_size))
            bg_y28 = rand(Uniform(HP.bg_Ymin, HP.bg_Ymax), n_bg)
            bg_y56 = rand(Uniform(HP.bg_Ymin, HP.bg_Ymax), n_bg)

            bg_x = stack2(Float32.(logYfeat.(bg_y28)),
                          Float32.(logYfeat.(bg_y56)))      # (2, n_bg)

            bg_arm_idx = rand(1:K, n_bg)
            bg_A = hcat([onehot_arm(arms[i], arm_to_idx, K) for i in bg_arm_idx]...)  # (K, n_bg)

            X_bg   = cat_feat_arm(bg_x, bg_A)
            X_fake = hcat(X_fake, X_bg)
        end

        # True-ODE fake injection (periodic)
        if HP.use_true_fakes && (epoch % HP.truthD_every == 0)
            zt = randn(Float32, HP.latent_dim, HP.truthD_batch)
            θt = generator(zt)

            logd_t   = clamp_logd(vec(θt[1, :]), HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
            logitw_t = clamp_logit_wor(vec(θt[2, :]); eps=HP.wor_eps, lo=HP.wor_logit_min, hi=HP.wor_logit_max)

            dmax_t = exp.(Float64.(logd_t))
            wOR_t  = logit_to_prob.(Float64.(logitw_t))

            arm_idx_t = rand(1:K, HP.truthD_batch)
            arm_t     = [arms[i] for i in arm_idx_t]
            A_t       = hcat([onehot_arm(a, arm_to_idx, K) for a in arm_t]...)  # (K, Bt)

            Y28_tf = Vector{Float32}(undef, HP.truthD_batch)
            Y56_tf = Vector{Float32}(undef, HP.truthD_batch)
            for i in 1:HP.truthD_batch
                y28, y56 = compute_outputs(dmax_t[i], wOR_t[i], arm_t[i])
                Y28_tf[i] = y28
                Y56_tf[i] = y56
            end

            tf_x = stack2(Float32.(logYfeat.(Y28_tf)),
                          Float32.(logYfeat.(Y56_tf)))
            X_tf = cat_feat_arm(tf_x, A_t)

            X_fake = hcat(X_fake, X_tf)
        end

        X = hcat(X_fake, X_real)
        y = as_row(vcat(ones(Float32, size(X_fake, 2)),
                        zeros(Float32, size(X_real, 2))))

        if HP.label_noise > 0
            y .+= HP.label_noise .* rand(Float32, size(y))
        end

        for _ in 1:HP.d_steps_per_epoch
            gradsD = Flux.gradient(discriminator) do m
                loss_bce(m(X), y)
            end
            Flux.update!(d_opt_state, discriminator, gradsD[1])
        end

        # ----------------------------
        # (B) Generator update
        # ----------------------------
        z = randn(Float32, HP.latent_dim, HP.batch_size)
        target_labels = zeros(Float32, 1, HP.batch_size)

        # Condition generator step on the same arm mix as real batch
        A_g = real_A

        g_loss_surr = 0f0
        gradsG = Flux.gradient(generator) do m
            θg = m(z)

            logd_g   = clamp_logd(vec(θg[1, :]), HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
            logitw_g = clamp_logit_wor(vec(θg[2, :]); eps=HP.wor_eps, lo=HP.wor_logit_min, hi=HP.wor_logit_max)

            Xθg  = stack2(logd_g, logitw_g)
            X_in = vcat(Xθg, A_g)
            xg   = surrogate(X_in)
            Xg   = cat_feat_arm(xg, A_g)

            pred = discriminator(Xg)
            g_loss_surr = Float32(loss_bce(pred, target_labels))
            g_loss_surr
        end
        Flux.update!(g_opt_state, generator, gradsG[1])

        # ----------------------------
        # (C) Monitoring (cheap)
        # ----------------------------
        d_loss = Float32(loss_bce(discriminator(X), y))
        push!(d_losses, d_loss)
        push!(g_losses_surr, g_loss_surr)

        if epoch % HP.diag_every == 0
            # True-ODE diagnostic loss (no gradients to G; just a signal)
            z_eval = randn(Float32, HP.latent_dim, HP.batch_size)
            θe = generator(z_eval)

            logd_e   = clamp_logd(vec(θe[1, :]), HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
            logitw_e = clamp_logit_wor(vec(θe[2, :]); eps=HP.wor_eps, lo=HP.wor_logit_min, hi=HP.wor_logit_max)

            d_eval = exp.(Float64.(logd_e))
            w_eval = logit_to_prob.(Float64.(logitw_e))

            arm_idx_e = rand(1:K, HP.batch_size)
            arm_e     = [arms[i] for i in arm_idx_e]
            A_e       = hcat([onehot_arm(a, arm_to_idx, K) for a in arm_e]...)  # (K, B)

            Y28_e = Vector{Float32}(undef, HP.batch_size)
            Y56_e = Vector{Float32}(undef, HP.batch_size)
            for i in 1:HP.batch_size
                y28, y56 = compute_outputs(d_eval[i], w_eval[i], arm_e[i])
                Y28_e[i] = y28
                Y56_e[i] = y56
            end

            feat_e = stack2(Float32.(logYfeat.(Y28_e)),
                            Float32.(logYfeat.(Y56_e)))
            X_e = cat_feat_arm(feat_e, A_e)

            g_loss_true = Float32(loss_bce(discriminator(X_e), target_labels))
            push!(g_losses_true, g_loss_true)
            push!(g_true_epochs, epoch)
        end

        # ----------------------------
        # (D) Live plot
        # ----------------------------
        if epoch % HP.plot_every == 0
            plot!(p_live, 1:length(d_losses), d_losses; color=:red, lw=2, legend=false)
            plot!(p_live, 1:length(g_losses_surr), g_losses_surr; color=:blue, lw=2)
            if !isempty(g_losses_true)
                plot!(p_live, g_true_epochs, g_losses_true; color=:cyan, lw=2, marker=:none)
            end
            display(p_live)
            if HP.show_window
                try; gui(); catch; end
            end
        end

        if epoch % 10 == 0
            msg_true = (!isempty(g_true_epochs) && g_true_epochs[end] == epoch) ?
                string(round(g_losses_true[end], sigdigits=4)) : "NA"
            println("Epoch $epoch | D=$(round(d_loss, sigdigits=4)) | G_surr=$(round(g_loss_surr, sigdigits=4)) | G_true=$msg_true")
        end
    end
end

############################
# 12) Save trained artifact + training diagnostics
############################
# Create output folder
out_dir = joinpath(@__DIR__, HP.out_dir)
mkpath(out_dir)

# Save model + metadata required for evaluation
model_path = joinpath(out_dir, "gan_model.jld2")

jldsave(model_path; HP=HP, arms=arms, arm_to_idx=arm_to_idx,
        generator=generator, surrogate=surrogate, discriminator=discriminator)

# Save training runtime
JLD2.save_object(joinpath(out_dir, "t_run_gan_train.jld2"), t_run)

# Save loss curves
df_loss = DataFrame(
    epoch = collect(1:length(d_losses)),
    d_loss = Float64.(d_losses),
    g_loss_surr = Float64.(g_losses_surr)
)

if !isempty(g_losses_true)
    df_true = DataFrame(epoch = g_true_epochs, g_loss_true = Float64.(g_losses_true))
    CSV.write(joinpath(out_dir, "loss_g_true.csv"), df_true)
end

CSV.write(joinpath(out_dir, "loss_train.csv"), df_loss)

println("\nSaved trained GAN artifact:")
println("  ", joinpath(out_dir, "gan_model.jld2"))
println("Saved training runtime:")
println("  ", joinpath(out_dir, "t_run_gan_train.jld2"))
println("Saved loss curves:")
println("  ", joinpath(out_dir, "loss_train.csv"))
if !isempty(g_losses_true)
    println("  ", joinpath(out_dir, "loss_g_true.csv"))
end
