############################################################
# GAN for PMx Modeling (MAPK QSP): MULTI-ENDPOINT (Y28 + Y56)
# ----------------------------------------------------------
# Goal:
#   Train a GAN to generate plausible mechanistic parameters (here: dmax)
#   such that simulated tumor sizes at day 28 and 56 match observed data.
#
# Key design choices:
#   • Discriminator (D) operates on a 2D feature:
#       x = [log(Y(28)) - 1,  log(Y(56)) - 1]  (shape: 2 x batch)
#   • Generator (G) outputs log(dmax)
#   • Surrogate (S) maps log(dmax) -> x (2 outputs), providing gradients for G
#   • TRUE ODE is used for:
#       - Surrogate training targets
#       - Periodic injection of "true fakes" for D (no ODE gradients)
#       - Diagnostics and final evaluation
#
# Conventions:
#   • D outputs P(fake)
#   • Labels: fake = 1, real = 0
#   • G is trained to make D predict "real" (label 0) on generated samples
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

    # Surrogate support for dmax (IMPORTANT: keep clamp consistent with this)
    dmin              = 0.01,
    dmax              = 0.20,
    clamp_to_support  = true,

    # D "background fake" (teaches D behavior outside observed region)
    use_bg_fake       = true,
    bg_fake_frac      = 0.50,
    bg_Ymin           = 0.01,
    bg_Ymax           = 10.0,

    # D "true-ODE fake" injection (ESSENTIAL to avoid surrogate-only D)
    use_true_fakes    = true,
    truthD_every      = 5,
    truthD_batch      = 128,

    # True-ODE diagnostic for G
    diag_every        = 5,

    # Live plotting
    plot_every        = 1,
    show_window       = true,

    # Diagnostics
    n_show            = 1000
)

############################
# 2) Load model code + build baseline ODEProblem
############################
include(@projectroot("script", "gan", "funcs.jl"))
include(@projectroot("model", "julia", "mapk.jl"))

tspan = (0.0, 56.0)
prob  = ODEProblem(mapkQSP!, u0, tspan, p)

# Build baseline "mean vpop" problem
vpop = CSV.read(@projectroot("data", "derived", "mapk_vpop.csv"), DataFrame)
u0_mean, p_mean = compute_mean_params(vpop, prob)
prob0 = remake(prob; u0=u0_mean, p=p_mean)

# Optional baseline check (safe to comment out once you trust the pipeline)
begin
    sol = solve(prob0, Tsit5())
    tumor_baseline = [sol(ti)[:CELLS] for ti in sol.t]
    display(plot(sol.t, tumor_baseline, xlabel="Time (days)", ylabel="Tumor cells", label="Baseline"))
end

############################
# 3) Load synthetic observations + align baseline parameters
############################
synth_data   = load(@projectroot("data", "derived", "synthetic-data.rds"))
observations = synth_data[3]
true_params  = synth_data[4]

# Merge synthetic parameter overrides into baseline p_mean
keys_syn = Symbol.(synth_data[1][4])
vals_syn = exp.(values(synth_data[1][1]))
p_update = ComponentArray(NamedTuple{tuple(keys_syn...)}(vals_syn))
p_update = ComponentArray((; p_mean..., p_update...))
prob0    = remake(prob0; p=p_update)

# --- Extract paired endpoints Y(28), Y(56) per subject ---
function find_idcol(df::DataFrame)
    candidates = (:ID, :Id, :id, :SUBJECT, :Subject, :subject, :SUBJ, :subj)
    for c in candidates
        if c in names(df)
            return c
        end
    end
    return nothing
end

idcol = find_idcol(observations)

if idcol !== nothing
    obs_end = observations[observations.time .∈ (28.0, 56.0), :]
    wide = unstack(obs_end, idcol, :time, :TUMOR)  # columns: idcol, 28.0, 56.0
    rename!(wide, Dict(Symbol("28.0") => :Y28, Symbol("56.0") => :Y56))
    wide = wide[completecases(wide[:, [:Y28, :Y56]]), :]

    target_Y28 = Float32.(wide.Y28)
    target_Y56 = Float32.(wide.Y56)
else
    y28 = observations[observations.time .== 28.0, :Y]
    y56 = observations[observations.time .== 56.0, :Y]
    N = min(length(y28), length(y56))
    target_Y28 = Float32.(y28[1:N])
    target_Y56 = Float32.(y56[1:N])
end

println("Loaded paired observations: N = ", length(target_Y28))

############################
# 4) Small utilities
############################
# Feature transform for each endpoint
logYfeat(y) = log(y) - 1.0

# Stack two feature vectors into (2, B) for Flux
stack2(f1::AbstractVector, f2::AbstractVector) = permutedims(hcat(f1, f2))  # (2,B)

# For labels (1, B)
as_row(x::AbstractVector) = reshape(x, 1, :)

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

############################
# 5) Mechanistic simulator (truth model)
############################
"""
    compute_outputs(dmax; prob=prob0)

Runs the TRUE ODE with parameter dmax and returns (Y28, Y56).
"""
function compute_outputs(dmax; prob=prob0)
    p_new = ComponentArray(prob.p)
    p_new[:dmax] = dmax
    prob_ = remake(prob; p=p_new)
    sol_  = solve(prob_, Tsit5(); saveat=[28.0, 56.0])
    y28 = sol_[1][:CELLS]
    y56 = sol_[2][:CELLS]
    return (y28, y56)
end

############################
# 6) Models: Generator, Discriminator, Surrogate
############################
# Generator: z -> log(dmax)
generator = Chain(
    Dense(HP.latent_dim, 16, leakyrelu),
    Dense(16, 16, leakyrelu),
    Dense(16, 1)
)

# Discriminator: 2D feature -> P(fake)
discriminator = Chain(
    Dense(2, 32, leakyrelu),
    Dense(32, 32, leakyrelu),
    Dense(32, 16, leakyrelu),
    Dense(16, 1, sigmoid)
)

# Surrogate: log(dmax) -> 2D feature [log(Y28)-1, log(Y56)-1]
surrogate = Chain(
    Dense(1, 64, leakyrelu),
    Dense(64, 64, leakyrelu),
    Dense(64, 2)
)

############################
# 7) Losses + optimizer states
############################
loss_bce(pred, labels) = Flux.binarycrossentropy(pred, labels)

d_opt_state = Flux.setup(HP.d_optimizer, discriminator)
g_opt_state = Flux.setup(HP.g_optimizer, generator)

# Initialize G near baseline dmax (helps early training)
dmax0 = prob0.p[:dmax]
generator[end].bias .= Float32.(log.([dmax0] .* 1.1))

############################
# 8) Optional discriminator pretraining (2D)
############################
"""
    pretrain_discriminator_2d!(D, real_Y28, real_Y56, opt_state; epochs=5, batch_size=500)

Pretrains D to separate observed 2D features vs random background 2D features.
"""
function pretrain_discriminator_2d!(D, real_Y28, real_Y56, opt_state; epochs=5, batch_size=500,
                                   bg_Ymin=0.05, bg_Ymax=18.0)
    N = length(real_Y28)
    fake_Y28 = rand(Uniform(bg_Ymin, bg_Ymax), N)
    fake_Y56 = rand(Uniform(bg_Ymin, bg_Ymax), N)

    X_real = stack2(Float32.(logYfeat.(real_Y28)), Float32.(logYfeat.(real_Y56))) # (2,N)
    X_fake = stack2(Float32.(logYfeat.(fake_Y28)), Float32.(logYfeat.(fake_Y56))) # (2,N)

    X = hcat(X_fake, X_real)  # fakes first, then reals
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
# 9) Train surrogate: S(log(dmax)) ≈ [log(Y28)-1, log(Y56)-1]
############################
dmax_s = exp.(rand(Uniform(log(HP.dmin), log(HP.dmax)), HP.n_surr))

Y28_s = Vector{Float32}(undef, HP.n_surr)
Y56_s = Vector{Float32}(undef, HP.n_surr)
for (i, d) in enumerate(dmax_s)
    y28, y56 = compute_outputs(d)
    Y28_s[i] = Float32(y28)
    Y56_s[i] = Float32(y56)
end

X_s = reshape(Float32.(log.(dmax_s)), 1, :)  # (1,N)
F28 = Float32.(logYfeat.(Y28_s))
F56 = Float32.(logYfeat.(Y56_s))
Y_s = stack2(F28, F56)                       # (2,N)

optS = Flux.setup(ADAM(1e-3), surrogate)

for _ in 1:HP.surr_train_steps
    gs = Flux.gradient(surrogate) do m
        Flux.mse(m(X_s), Y_s)
    end
    Flux.update!(optS, surrogate, gs[1])
end

# Quick surrogate sanity check (optional)
begin
    d_test = exp.(range(log(HP.dmin), log(HP.dmax), length=200))
    y28_ode = Vector{Float64}(undef, length(d_test))
    y56_ode = Vector{Float64}(undef, length(d_test))
    for (i,d) in enumerate(d_test)
        y28_ode[i], y56_ode[i] = compute_outputs(d)
    end

    X_test  = reshape(Float32.(log.(d_test)), 1, :)
    feat_s  = surrogate(X_test)  # (2,200)
    y28_surr = exp.(vec(feat_s[1, :]) .+ 1f0)
    y56_surr = exp.(vec(feat_s[2, :]) .+ 1f0)

    pchk1 = plot(d_test, y28_ode, xscale=:log10, label="ODE", xlabel="dmax", ylabel="Y(28)", title="Surrogate check: Y(28)")
    plot!(pchk1, d_test, y28_surr, xscale=:log10, label="Surrogate")
    pchk2 = plot(d_test, y56_ode, xscale=:log10, label="ODE", xlabel="dmax", ylabel="Y(56)", title="Surrogate check: Y(56)")
    plot!(pchk2, d_test, y56_surr, xscale=:log10, label="Surrogate")
    display(plot(pchk1, pchk2, layout=(1,2), size=(950,350)))
end

############################
# 10) GAN training loop
############################
d_losses      = Float32[]
g_losses_surr = Float32[]
g_losses_true = Float32[]   # sparse diagnostic
g_true_epochs = Int[]

# Live plot handle
p_live = plot(title="Training losses (live)", xlabel="Epoch", ylabel="Loss", legend=:topright)
display(p_live)
if HP.show_window
    try; gui(); catch; end
end

for epoch in 1:HP.epochs

    # ========================================================
    # (A) Discriminator updates
    # ========================================================
    idx = rand(1:length(target_Y28), HP.batch_size)
    real_Y28 = target_Y28[idx]
    real_Y56 = target_Y56[idx]
    real_feat = stack2(Float32.(logYfeat.(real_Y28)),
                       Float32.(logYfeat.(real_Y56)))  # (2,B)

    z        = randn(Float32, HP.latent_dim, HP.batch_size)
    gen_logd = vec(generator(z))
    gen_logd = clamp_logd(gen_logd, HP.dmin, HP.dmax; enabled=HP.clamp_to_support)

    fake_feat = surrogate(reshape(gen_logd, 1, :))  # (2,B)

    if HP.use_bg_fake
        n_bg = Int(round(HP.bg_fake_frac * HP.batch_size))
        fake_Y28_bg = rand(Uniform(HP.bg_Ymin, HP.bg_Ymax), n_bg)
        fake_Y56_bg = rand(Uniform(HP.bg_Ymin, HP.bg_Ymax), n_bg)
        fake_feat_bg = stack2(Float32.(logYfeat.(fake_Y28_bg)),
                              Float32.(logYfeat.(fake_Y56_bg)))  # (2,n_bg)
        fake_feat = hcat(fake_feat, fake_feat_bg)
    end

    if HP.use_true_fakes && (epoch % HP.truthD_every == 0)
        zt     = randn(Float32, HP.latent_dim, HP.truthD_batch)
        logd_t = vec(generator(zt))
        logd_t = clamp_logd(logd_t, HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
        dmax_t = exp.(Float64.(logd_t))

        Y28_tf = Vector{Float32}(undef, length(dmax_t))
        Y56_tf = Vector{Float32}(undef, length(dmax_t))
        for (i,d) in enumerate(dmax_t)
            y28, y56 = compute_outputs(d)
            Y28_tf[i] = Float32(y28)
            Y56_tf[i] = Float32(y56)
        end
        feat_true = stack2(Float32.(logYfeat.(Y28_tf)),
                           Float32.(logYfeat.(Y56_tf)))  # (2,truthD_batch)
        fake_feat = hcat(fake_feat, feat_true)
    end

    X = hcat(fake_feat, real_feat)  # (2, Nfake + Nreal)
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

    # ========================================================
    # (B) Generator update (surrogate gradients)
    # ========================================================
    z             = randn(Float32, HP.latent_dim, HP.batch_size)
    target_labels = zeros(Float32, 1, HP.batch_size)

    g_loss_surr = 0f0
    gradsG = Flux.gradient(generator) do m
        logd = vec(m(z))
        logd = clamp_logd(logd, HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
        feat = surrogate(reshape(logd, 1, :))   # (2,B)
        pred = discriminator(feat)             # (1,B)
        g_loss_surr = Float32(loss_bce(pred, target_labels))
        g_loss_surr
    end
    Flux.update!(g_opt_state, generator, gradsG[1])

    # ========================================================
    # (C) Monitoring (cheap + sparse true-ODE diagnostic)
    # ========================================================
    d_loss = Float32(loss_bce(discriminator(X), y))
    push!(d_losses, d_loss)
    push!(g_losses_surr, g_loss_surr)

    if epoch % HP.diag_every == 0
        z_eval    = randn(Float32, HP.latent_dim, HP.batch_size)
        logd_eval = vec(generator(z_eval))
        logd_eval = clamp_logd(logd_eval, HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
        d_eval    = exp.(Float64.(logd_eval))

        Y28_eval = Vector{Float32}(undef, length(d_eval))
        Y56_eval = Vector{Float32}(undef, length(d_eval))
        for (i,d) in enumerate(d_eval)
            y28, y56 = compute_outputs(d)
            Y28_eval[i] = Float32(y28)
            Y56_eval[i] = Float32(y56)
        end

        feat_eval = stack2(Float32.(logYfeat.(Y28_eval)),
                           Float32.(logYfeat.(Y56_eval)))  # (2,B)

        g_loss_true = Float32(loss_bce(discriminator(feat_eval), target_labels))
        push!(g_losses_true, g_loss_true)
        push!(g_true_epochs, epoch)
    end

    # ========================================================
    # (D) Live plot update
    # ========================================================
    if epoch % HP.plot_every == 0
        plot!(p_live, 1:length(d_losses), d_losses; color=:red, label="D loss (train)", lw=2, legend=false)
        plot!(p_live, 1:length(g_losses_surr), g_losses_surr; color=:blue, label="G loss (surrogate)", lw=2)
        if !isempty(g_losses_true)
            plot!(p_live, g_true_epochs, g_losses_true; color=:cyan, label="G loss (true ODE, sparse)", lw=2, marker=:none)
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
p_loss = plot(1:length(d_losses), d_losses;
              label="D loss (train)",
              xlabel="Epoch", ylabel="Loss", title="Training losses",
              lw=2)
plot!(p_loss, 1:length(g_losses_surr), g_losses_surr; label="G loss (surrogate)", lw=2)
if !isempty(g_losses_true)
    plot!(p_loss, g_true_epochs, g_losses_true; label="G loss (true ODE, sparse)", lw=2, marker=:none)
end
display(p_loss)

# Sample from generator and evaluate with TRUE ODE
z = randn(Float32, HP.latent_dim, HP.n_show)
gen_logd = vec(generator(z))
gen_logd = clamp_logd(gen_logd, HP.dmin, HP.dmax; enabled=HP.clamp_to_support)

gen_dmax = exp.(Float64.(gen_logd))

gen_Y28 = Vector{Float32}(undef, length(gen_dmax))
gen_Y56 = Vector{Float32}(undef, length(gen_dmax))
for (i,d) in enumerate(gen_dmax)
    y28, y56 = compute_outputs(d)
    gen_Y28[i] = Float32(y28)
    gen_Y56[i] = Float32(y56)
end

# True parameters + observed endpoints
true_dmax = true_params.dmax
obs_Y28   = Float32.(target_Y28)
obs_Y56   = Float32.(target_Y56)

# Histogram overlays
p1  = overlay_hist(gen_dmax, true_dmax;
                   xlabel="dmax",
                   labels=("Generated dmax (n=$(HP.n_show))", "True dmax (n=$(length(true_dmax)))"))

p2a = overlay_hist(gen_Y28, obs_Y28;
                   xlabel="Tumor size at day 28",
                   labels=("Generated Y(28) (n=$(HP.n_show))", "Observed Y(28) (n=$(length(obs_Y28)))"))

p2b = overlay_hist(gen_Y56, obs_Y56;
                   xlabel="Tumor size at day 56",
                   labels=("Generated Y(56) (n=$(HP.n_show))", "Observed Y(56) (n=$(length(obs_Y56)))"))

# 2D feature scatter + discriminator score (cheap diagnostic)
feat_obs = stack2(Float32.(logYfeat.(obs_Y28)), Float32.(logYfeat.(obs_Y56)))  # (2,Nobs)
feat_gen = stack2(Float32.(logYfeat.(gen_Y28)), Float32.(logYfeat.(gen_Y56)))  # (2,Ngen)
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

display(plot(p1, p2a, p2b, layout=(1,3), size=(1200,350)))
display(plot(p3, p4, layout=(1,2), size=(1000,350)))

# Violin + boxplot overlays (dmax, Y28, Y56)
df_dmax = DataFrame(
    group = vcat(fill("Generated dmax", HP.n_show), fill("True dmax", length(true_dmax))),
    value = vcat(Float64.(gen_dmax), Float64.(true_dmax))
)

df_Y28 = DataFrame(
    group = vcat(fill("Generated Y(28)", HP.n_show), fill("Observed Y(28)", length(obs_Y28))),
    value = vcat(Float64.(gen_Y28), Float64.(obs_Y28))
)

df_Y56 = DataFrame(
    group = vcat(fill("Generated Y(56)", HP.n_show), fill("Observed Y(56)", length(obs_Y56))),
    value = vcat(Float64.(gen_Y56), Float64.(obs_Y56))
)

pdmax = violin(df_dmax.group, df_dmax.value;
               legend=false, title="dmax distribution (violin + box)",
               xlabel="", ylabel="dmax", linewidth=0)
boxplot!(pdmax, df_dmax.group, df_dmax.value; legend=false, fillalpha=0.0, linewidth=2)

pY28 = violin(df_Y28.group, df_Y28.value;
              legend=false, title="Tumor endpoint Y(28) (violin + box)",
              xlabel="", ylabel="Y(28)", linewidth=0)
boxplot!(pY28, df_Y28.group, df_Y28.value; legend=false, fillalpha=0.0, linewidth=2)

pY56 = violin(df_Y56.group, df_Y56.value;
              legend=false, title="Tumor endpoint Y(56) (violin + box)",
              xlabel="", ylabel="Y(56)", linewidth=0)
boxplot!(pY56, df_Y56.group, df_Y56.value; legend=false, fillalpha=0.0, linewidth=2)

display(plot(pdmax, pY28, pY56, layout=(1,3), size=(1200,350)))

############################
# 12) Save results
############################
df_all = vcat(
    DataFrame(metric="Y(28)", group=df_Y28.group, value=df_Y28.value),
    DataFrame(metric="Y(56)", group=df_Y56.group, value=df_Y56.value),
    DataFrame(metric="dmax",  group=df_dmax.group, value=df_dmax.value)
)
CSV.write("res-gan-multi-ep.csv", df_all)
println("Wrote res-gan.csv")
