############################################################
# GAN for PMx Modeling (MAPK QSP): MULTI-ENDPOINT (Y28 + Y56) + (dmax + wOR)
# ----------------------------------------------------------
# IMPORTANT DATA CONSISTENCY FIX:
#   - params-train.rds has 11000 IDs (11 arms * 1000/arm)
#   - sims-train.rds has  4000 IDs (only 4 arms kept)
# Therefore:
#   - "true params" used in diagnostics MUST be subset to the IDs that appear
#     in observations (i.e., in sims-train for the kept arms).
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
using Plots, StatsPlots
using CSV
using RData
using Tidier, TidierStrings
using ComponentArrays
using Parameters: @unpack
using Statistics
using DataFrames

Random.seed!(1111)

############################
# 1) Hyperparameters (edit here)
############################
const HP = (
    # GAN
    latent_dim        = 4,
    batch_size        = 600,
    epochs            = 100,

    # Optimizers
    d_optimizer       = ADAM(5e-4, (0.5, 0.999)),
    g_optimizer       = ADAM(5e-4, (0.5, 0.999)),

    # Stabilizers
    label_noise       = 0.00f0,
    d_steps_per_epoch = 5,

    # Surrogate training
    n_surr            = 5000,
    surr_train_steps  = 2000,

    # Support / clamps for dmax (keep clamp consistent with this)
    dmin              = 0.01,
    dmax              = 0.20,
    clamp_to_support  = true,

    # Support / clamps for wOR (in probability space)
    wor_eps           = 1f-6,          # avoid exactly 0/1
    wor_logit_min     = -25.0,         # clamp on logit scale (training support)
    wor_logit_max     =  25.0,

    # D "background fake" (teaches D behavior outside observed region)
    use_bg_fake       = true,
    bg_fake_frac      = 0.50,
    bg_Ymin           = 0.01,
    bg_Ymax           = 10.0,

    # D "true-ODE fake" injection
    use_true_fakes    = true,
    truthD_every      = 5,
    truthD_batch      = 128,

    # True-ODE diagnostic for G
    diag_every        = 5,

    # Live plotting
    plot_every        = 1,
    show_window       = true,

    # Diagnostics
    n_show            = 1000,

    # Training arms
    #arm_keep          = ["pbo", "cobi", "cetu+erki", "cobi+erki"]
    arm_keep          = ["pbo"]
)

############################
# 2) Load model code + build baseline ODEProblem
############################
include(@projectroot("script", "gan", "funcs.jl"))
include(@projectroot("model", "julia", "mapk.jl"))

tspan = (0.0, 56.0)
prob  = ODEProblem(mapkQSP!, u0, tspan, p)

regimens     = load(@projectroot("data", "derived", "dosing-evs.rds"))
train_data   = load(@projectroot("data", "derived", "sims-train.rds"))
train_params = load(@projectroot("data", "derived", "params-train.rds"))

# Keep observations only for the arms you are training on
observations = @eval @filter(train_data, arm in $HP.arm_keep)

# IMPORTANT: subset TRUE params to IDs that actually appear in observations
ids_obs = unique(observations.ID)
train_params_sub = train_params[in.(train_params.ID, Ref(ids_obs)), :]

println("IDs in observations:      ", length(ids_obs))
println("IDs in params-train full: ", length(unique(train_params.ID)))
println("IDs in params subset:     ", length(unique(train_params_sub.ID)))

# Baseline prob: medians computed from the PARAMS YOU'RE USING FOR THIS RUN
# (you can use full train_params too, but using the subset keeps things aligned)
u0_mean, p_mean = compute_mean_params(train_params_sub, prob)  # your helper says medians
prob0 = remake(prob; u0=u0_mean, p=p_mean)

# Optional baseline check
begin
    sol = solve(prob0, Tsit5())
    tumor_baseline = [sol(ti)[:CELLS] for ti in sol.t]
    display(plot(sol.t, tumor_baseline, xlabel="Time (days)", ylabel="Tumor cells", label="Baseline"))
end

############################
# 3) Extract paired endpoints Y(28), Y(56) per subject
############################
# We want *paired* endpoints per ID so training is consistent.
obs_end = filter(:time => t -> t in (28.0, 56.0), observations)
wide = unstack(obs_end, :ID, :time, :Y)  # columns: ID, 28.0, 56.0
rename!(wide, Dict(Symbol("28.0") => :Y28, Symbol("56.0") => :Y56))
wide = wide[completecases(wide[:, [:Y28, :Y56]]), :]

target_Y28 = Float32.(wide.Y28)
target_Y56 = Float32.(wide.Y56)

println("Loaded paired observations: N = ", length(target_Y28))

############################
# 4) Small utilities
############################
# Feature transform for each endpoint
logYfeat(y) = log(y) - 1.0

# Stack two vectors into (2,B) for Flux
stack2(f1::AbstractVector, f2::AbstractVector) = permutedims(hcat(f1, f2))  # (2,B)

# For labels (1,B)
as_row(x::AbstractVector) = reshape(x, 1, :)

# logistic (Float32-friendly)
sigmoid(x) = 1f0 / (1f0 + exp(-x))
logit_to_prob(x) = 1.0 / (1.0 + exp(-x))

function overlay_hist(a, b; bins=30, labels=("A","B"), xlabel="", xscale=:identity)
    p = histogram(a; bins=bins, normalize=:probability, alpha=0.45,
                  label=labels[1], xlabel=xlabel, xscale=xscale)
    histogram!(p, b; bins=bins, normalize=:probability, alpha=0.45, label=labels[2])
    return p
end

# Clamp log(dmax) to surrogate support range
function clamp_logd(logd::AbstractVector, dmin, dmax; enabled::Bool=true)
    enabled ? clamp.(logd, Float32(log(dmin)), Float32(log(dmax))) : logd
end

# Clamp logit(wOR) to keep away from 0/1 and within training coverage
function clamp_logit_wor(logitw::AbstractVector; eps::Float32=1f-6, lo=-10.0, hi=10.0)
    lo_eps = Float32(log(eps / (1 - eps)))
    hi_eps = Float32(log((1 - eps) / eps))
    lo_all = max(Float32(lo), lo_eps)
    hi_all = min(Float32(hi), hi_eps)
    clamp.(logitw, lo_all, hi_all)
end

############################
# 5) Mechanistic simulator (truth model)
############################
"""
    compute_outputs(dmax, wOR; prob=prob0, saveat=(28.0,56.0), clamp_eps=1f-6)

Runs TRUE ODE with parameters `dmax` (>0) and `wOR` (0–1),
returns (Y28, Y56) where Y(t) = CELLS.
"""
function compute_outputs(dmax, wOR; prob=prob0, saveat=(28.0, 56.0), clamp_eps=1f-6)
    dmax_ = max(dmax, clamp_eps)
    wOR_  = clamp(wOR, clamp_eps, 1 - clamp_eps)

    p_new = ComponentArray(prob.p)
    p_new[:dmax] = dmax_
    p_new[:wOR]  = wOR_

    prob_ = remake(prob; p = p_new)
    sol_  = solve(prob_, Tsit5(); saveat = collect(saveat))

    return (sol_[1][:CELLS], sol_[2][:CELLS])
end

############################
# 6) Models: Generator, Discriminator, Surrogate
############################
# Generator: z -> θ = [log(dmax), logit(wOR)]  (2 x B)
generator = Chain(
    Dense(HP.latent_dim, 16, leakyrelu),
    Dense(16, 16, leakyrelu),
    Dense(16, 2)
)

# Discriminator: feature x (2D) -> P(fake)
discriminator = Chain(
    Dense(2, 32, leakyrelu),
    Dense(32, 32, leakyrelu),
    Dense(32, 16, leakyrelu),
    Dense(16, 1, sigmoid)
)

# Surrogate: θ (2D) -> feature x (2D)
surrogate = Chain(
    Dense(2, 64, leakyrelu),
    Dense(64, 64, leakyrelu),
    Dense(64, 2)
)

############################
# 7) Losses + optimizer states
############################
loss_bce(pred, labels) = Flux.binarycrossentropy(pred, labels)

d_opt_state = Flux.setup(HP.d_optimizer, discriminator)
g_opt_state = Flux.setup(HP.g_optimizer, generator)

# Initialize G near baseline: use baseline prob0 params
dmax0 = Float32(prob0.p[:dmax])
wOR0  = Float32(prob0.p[:wOR])
wOR0c = clamp(wOR0, HP.wor_eps, 1f0 - HP.wor_eps)
logit_wOR0 = Float32(log(wOR0c / (1f0 - wOR0c)))

generator[end].bias .= Float32[log(dmax0 * 1.1f0), logit_wOR0]

############################
# 8) Optional discriminator pretraining (2D feature space)
############################
function pretrain_discriminator_2d!(D, real_Y28, real_Y56, opt_state; epochs=5, batch_size=500,
                                   bg_Ymin=0.05, bg_Ymax=18.0)
    N = length(real_Y28)
    fake_Y28 = rand(Uniform(bg_Ymin, bg_Ymax), N)
    fake_Y56 = rand(Uniform(bg_Ymin, bg_Ymax), N)

    X_real = stack2(Float32.(logYfeat.(real_Y28)), Float32.(logYfeat.(real_Y56))) # (2,N)
    X_fake = stack2(Float32.(logYfeat.(fake_Y28)), Float32.(logYfeat.(fake_Y56))) # (2,N)

    X = hcat(X_fake, X_real)
    y = as_row(vcat(ones(Float32, N), zeros(Float32, N)))

    for ep in 1:epochs
        for i in 1:batch_size:size(X, 2)
            idx = i:min(i+batch_size-1, size(X,2))
            xbatch = X[:, idx]
            ybatch = y[:, idx]
            grads = Flux.gradient(D) do m
                loss_bce(m(xbatch), ybatch)
            end
            Flux.update!(opt_state, D, grads[1])
        end
        println("Discriminator pretrain epoch $ep complete")
    end
end

pretrain_discriminator_2d!(discriminator, target_Y28, target_Y56, d_opt_state;
                           epochs=5, batch_size=500, bg_Ymin=0.05, bg_Ymax=18.0)

############################
# 9) Train surrogate: S(θ) ≈ [log(Y28)-1, log(Y56)-1]
############################
# Sample surrogate training points in transformed space (coverage)
logd_s   = rand(Uniform(log(HP.dmin), log(HP.dmax)), HP.n_surr)
logitw_s = rand(Uniform(HP.wor_logit_min, HP.wor_logit_max), HP.n_surr)

dmax_s = exp.(logd_s)
wOR_s  = logit_to_prob.(logitw_s)

Y28_s = Vector{Float32}(undef, HP.n_surr)
Y56_s = Vector{Float32}(undef, HP.n_surr)
for i in 1:HP.n_surr
    y28, y56 = compute_outputs(dmax_s[i], wOR_s[i])
    Y28_s[i] = Float32(y28)
    Y56_s[i] = Float32(y56)
end

X_s = stack2(Float32.(logd_s), Float32.(logitw_s))         # (2,N)
Y_s = stack2(Float32.(logYfeat.(Y28_s)), Float32.(logYfeat.(Y56_s)))  # (2,N)

optS = Flux.setup(ADAM(1e-3), surrogate)

for _ in 1:HP.surr_train_steps
    gs = Flux.gradient(surrogate) do m
        Flux.mse(m(X_s), Y_s)
    end
    Flux.update!(optS, surrogate, gs[1])
end

############################
# 10) GAN training loop
############################
d_losses      = Float32[]
g_losses_surr = Float32[]
g_losses_true = Float32[]
g_true_epochs = Int[]

p_live = plot(title="Training losses (live)", xlabel="Epoch", ylabel="Loss", legend=:topright)
display(p_live)
if HP.show_window
    try; gui(); catch; end
end

for epoch in 1:HP.epochs

    # ----------------------------
    # (A) Discriminator updates
    # ----------------------------
    idx = rand(1:length(target_Y28), HP.batch_size)
    real_feat = stack2(Float32.(logYfeat.(target_Y28[idx])),
                       Float32.(logYfeat.(target_Y56[idx])))  # (2,B)

    # Generator -> θ = [logd, logitw]
    z = randn(Float32, HP.latent_dim, HP.batch_size)
    θ = generator(z)  # (2,B)

    logd   = clamp_logd(vec(θ[1, :]), HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
    logitw = clamp_logit_wor(vec(θ[2, :]); eps=HP.wor_eps, lo=HP.wor_logit_min, hi=HP.wor_logit_max)

    fake_feat = surrogate(stack2(logd, logitw))  # (2,B)

    # Background fake features
    if HP.use_bg_fake
        n_bg = Int(round(HP.bg_fake_frac * HP.batch_size))
        fake_feat_bg = stack2(Float32.(logYfeat.(rand(Uniform(HP.bg_Ymin, HP.bg_Ymax), n_bg))),
                              Float32.(logYfeat.(rand(Uniform(HP.bg_Ymin, HP.bg_Ymax), n_bg))))
        fake_feat = hcat(fake_feat, fake_feat_bg)
    end

    # Periodic true-ODE fakes
    if HP.use_true_fakes && (epoch % HP.truthD_every == 0)
        zt = randn(Float32, HP.latent_dim, HP.truthD_batch)
        θt = generator(zt)

        logd_t   = clamp_logd(vec(θt[1, :]), HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
        logitw_t = clamp_logit_wor(vec(θt[2, :]); eps=HP.wor_eps, lo=HP.wor_logit_min, hi=HP.wor_logit_max)

        dmax_t = exp.(Float64.(logd_t))
        wOR_t  = logit_to_prob.(Float64.(logitw_t))

        Y28_tf = Vector{Float32}(undef, length(dmax_t))
        Y56_tf = Vector{Float32}(undef, length(dmax_t))
        for i in eachindex(dmax_t)
            y28, y56 = compute_outputs(dmax_t[i], wOR_t[i])
            Y28_tf[i] = Float32(y28)
            Y56_tf[i] = Float32(y56)
        end
        feat_true = stack2(Float32.(logYfeat.(Y28_tf)),
                           Float32.(logYfeat.(Y56_tf)))
        fake_feat = hcat(fake_feat, feat_true)
    end

    X = hcat(fake_feat, real_feat)
    y = as_row(vcat(ones(Float32, size(fake_feat,2)),
                    zeros(Float32, size(real_feat,2))))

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

    g_loss_surr = 0f0
    gradsG = Flux.gradient(generator) do m
        θg = m(z)
        logd_g   = clamp_logd(vec(θg[1, :]), HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
        logitw_g = clamp_logit_wor(vec(θg[2, :]); eps=HP.wor_eps, lo=HP.wor_logit_min, hi=HP.wor_logit_max)

        feat = surrogate(stack2(logd_g, logitw_g))
        pred = discriminator(feat)

        g_loss_surr = Float32(loss_bce(pred, target_labels))
        g_loss_surr
    end
    Flux.update!(g_opt_state, generator, gradsG[1])

    # ----------------------------
    # (C) Monitoring
    # ----------------------------
    d_loss = Float32(loss_bce(discriminator(X), y))
    push!(d_losses, d_loss)
    push!(g_losses_surr, g_loss_surr)

    if epoch % HP.diag_every == 0
        z_eval = randn(Float32, HP.latent_dim, HP.batch_size)
        θe = generator(z_eval)

        logd_eval   = clamp_logd(vec(θe[1, :]), HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
        logitw_eval = clamp_logit_wor(vec(θe[2, :]); eps=HP.wor_eps, lo=HP.wor_logit_min, hi=HP.wor_logit_max)

        d_eval = exp.(Float64.(logd_eval))
        w_eval = logit_to_prob.(Float64.(logitw_eval))

        Y28_eval = Vector{Float32}(undef, length(d_eval))
        Y56_eval = Vector{Float32}(undef, length(d_eval))
        for i in eachindex(d_eval)
            y28, y56 = compute_outputs(d_eval[i], w_eval[i])
            Y28_eval[i] = Float32(y28)
            Y56_eval[i] = Float32(y56)
        end

        feat_eval = stack2(Float32.(logYfeat.(Y28_eval)),
                           Float32.(logYfeat.(Y56_eval)))

        g_loss_true = Float32(loss_bce(discriminator(feat_eval), target_labels))
        push!(g_losses_true, g_loss_true)
        push!(g_true_epochs, epoch)
    end

    # ----------------------------
    # (D) Live plot update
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

############################
# 11) Final evaluation + visualization
############################
# True params for this training set (IDs aligned to observations)
true_dmax = train_params_sub.dmax
true_wOR  = train_params_sub.wOR

# Sample from generator and evaluate with TRUE ODE
z = randn(Float32, HP.latent_dim, HP.n_show)
θ = generator(z)  # (2,n_show)

gen_logd   = clamp_logd(vec(θ[1, :]), HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
gen_logitw = clamp_logit_wor(vec(θ[2, :]); eps=HP.wor_eps, lo=HP.wor_logit_min, hi=HP.wor_logit_max)

gen_dmax = exp.(Float64.(gen_logd))
gen_wOR  = logit_to_prob.(Float64.(gen_logitw))

gen_Y28 = Vector{Float32}(undef, length(gen_dmax))
gen_Y56 = Vector{Float32}(undef, length(gen_dmax))
for i in eachindex(gen_dmax)
    y28, y56 = compute_outputs(gen_dmax[i], gen_wOR[i])
    gen_Y28[i] = Float32(y28)
    gen_Y56[i] = Float32(y56)
end

obs_Y28 = Float32.(target_Y28)
obs_Y56 = Float32.(target_Y56)

# Parameter overlays (use TRUE params subset)
p1  = overlay_hist(gen_dmax, true_dmax; xlabel="dmax",
                   labels=("Generated dmax (n=$(HP.n_show))", "True dmax (n=$(length(true_dmax)))"))
p1b = overlay_hist(gen_wOR, true_wOR; xlabel="wOR",
                   labels=("Generated wOR (n=$(HP.n_show))", "True wOR (n=$(length(true_wOR)))"))

# Endpoint overlays
p2a = overlay_hist(gen_Y28, obs_Y28; xlabel="Tumor size at day 28",
                   labels=("Generated Y(28) (n=$(HP.n_show))", "Observed Y(28) (n=$(length(obs_Y28)))"))
p2b = overlay_hist(gen_Y56, obs_Y56; xlabel="Tumor size at day 56",
                   labels=("Generated Y(56) (n=$(HP.n_show))", "Observed Y(56) (n=$(length(obs_Y56)))"))

display(plot(p1, p1b, p2a, p2b, layout=(1,4), size=(1500,350)))

# Feature scatter + discriminator score
feat_obs = stack2(Float32.(logYfeat.(obs_Y28)), Float32.(logYfeat.(obs_Y56)))
feat_gen = stack2(Float32.(logYfeat.(gen_Y28)), Float32.(logYfeat.(gen_Y56)))
p_fake_obs = vec(discriminator(feat_obs))
p_fake_gen = vec(discriminator(feat_gen))

p3 = scatter(vec(feat_obs[1,:]), vec(feat_obs[2,:]),
             ms=4, alpha=0.7, label="Observed",
             xlabel="log(Y28)-1", ylabel="log(Y56)-1",
             title="Feature space: observed vs generated")
scatter!(p3, vec(feat_gen[1,:]), vec(feat_gen[2,:]),
         ms=3, alpha=0.4, label="Generated")

p4 = histogram(p_fake_obs; bins=30, alpha=0.45, normalize=:probability,
               xlabel="D output P(fake)", ylabel="Probability", label="Observed",
               title="Discriminator scores")
histogram!(p4, p_fake_gen; bins=30, alpha=0.45, normalize=:probability, label="Generated")

display(plot(p3, p4, layout=(1,2), size=(1000,350)))

############################
# 12) Save results
############################
df_out = vcat(
    DataFrame(metric="Y(28)", group=vcat(fill("Generated Y(28)", HP.n_show), fill("Observed Y(28)", length(obs_Y28))),
              value=vcat(Float64.(gen_Y28), Float64.(obs_Y28))),
    DataFrame(metric="Y(56)", group=vcat(fill("Generated Y(56)", HP.n_show), fill("Observed Y(56)", length(obs_Y56))),
              value=vcat(Float64.(gen_Y56), Float64.(obs_Y56))),
    DataFrame(metric="dmax",  group=vcat(fill("Generated dmax", HP.n_show), fill("True dmax", length(true_dmax))),
              value=vcat(Float64.(gen_dmax), Float64.(true_dmax))),
    DataFrame(metric="wOR",   group=vcat(fill("Generated wOR", HP.n_show), fill("True wOR", length(true_wOR))),
              value=vcat(Float64.(gen_wOR), Float64.(true_wOR)))
)

CSV.write("res-gan-train.csv", df_out)
println("Wrote res-gan-train.csv")
