############################################################
# GAN for PMx Modeling (MAPK QSP): works well
# ----------------------------------------------------------
# Goal:
#   Train a GAN to generate plausible mechanistic parameters (here: dmax)
#   such that the simulated tumor size at day 56 matches observed data.
#
# Key design choices:
#   • Discriminator (D) operates on a 1D feature:  x = log(Y(56)) - 1
#   • Generator (G) outputs log(dmax)
#   • Surrogate (S) maps log(dmax) -> x, providing gradients for G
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
    label_noise       = 0.00f0,     # use small value (e.g. 0.01f0) only if D overfits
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
    bg_fake_frac      = 0.50,       # fraction of batch_size
    bg_Ymin           = 0.01,
    bg_Ymax           = 10.0,

    # D "true-ODE fake" injection (ESSENTIAL to avoid surrogate-only D)
    use_true_fakes    = true,
    truthD_every      = 5,          # inject every N epochs
    truthD_batch      = 128,        # small to control cost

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

# Observed tumor endpoint at day 56
target_Y = @pull(@filter(observations, time == 56.0), Y)

# Merge synthetic parameter overrides into baseline p_mean
keys_syn = Symbol.(synth_data[1][4])
vals_syn = exp.(values(synth_data[1][1]))
p_update = ComponentArray(NamedTuple{tuple(keys_syn...)}(vals_syn))
p_update = ComponentArray((; p_mean..., p_update...))
prob0    = remake(prob0; p=p_update)

############################
# 4) Small utilities
############################
# Feature that D sees
logYfeat(y) = log(y) - 1.0

# Helpers for Flux (we use (features, batch) convention)
as_row(x::AbstractVector) = reshape(x, 1, :)

function overlay_hist(a, b; bins=30, labels=("A","B"), xlabel="", xscale=:identity)
    p = histogram(a; bins=bins, normalize=:probability, alpha=0.45,
                  label=labels[1], xlabel=xlabel, xscale=xscale)
    histogram!(p, b; bins=bins, normalize=:probability, alpha=0.45, label=labels[2])
    return p
end

# Clamp log(dmax) to surrogate support range (optional but recommended)
function clamp_logd(logd::AbstractVector, dmin, dmax; enabled::Bool=true)
    enabled ? clamp.(logd, Float32(log(dmin)), Float32(log(dmax))) : logd
end

############################
# 5) Mechanistic simulator (truth model)
############################
"""
    compute_output(dmax; prob=prob0)

Runs the TRUE ODE with parameter dmax and returns tumor cell count at day 56.
"""
function compute_output(dmax; prob=prob0)
    p_new = ComponentArray(prob.p)
    p_new[:dmax] = dmax
    prob_ = remake(prob; p=p_new)
    sol_  = solve(prob_, Tsit5(); saveat=56.0)
    return sol_[end][:CELLS]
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

# Discriminator: feature x -> P(fake)
discriminator = Chain(
    Dense(1, 32, leakyrelu),
    Dense(32, 32, leakyrelu),
    Dense(32, 16, leakyrelu),
    Dense(16, 1, sigmoid)
)

# Surrogate: log(dmax) -> feature x = log(Y)-1
surrogate = Chain(
    Dense(1, 32, leakyrelu),
    Dense(32, 32, leakyrelu),
    Dense(32, 1)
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
# 8) Optional discriminator pretraining
############################
"""
    pretrain_discriminator!(D, real_Y, opt_state; epochs=5, batch_size=500)

Pretrains D to separate observed features vs random background features.
This can stabilize early GAN dynamics.
"""
function pretrain_discriminator!(D, real_Y, opt_state; epochs=5, batch_size=500)
    fake_Y = rand(Uniform(0.05, 18.0), length(real_Y))

    X = vcat(logYfeat.(real_Y), logYfeat.(fake_Y))
    y = vcat(zeros(Float32, length(real_Y)), ones(Float32, length(fake_Y)))

    for ep in 1:epochs
        for i in 1:batch_size:length(X)
            idx = i:min(i+batch_size-1, length(X))
            xbatch = as_row(Float32.(X[idx]))
            ybatch = as_row(Float32.(y[idx]))

            grads = Flux.gradient(D) do m
                loss_bce(m(xbatch), ybatch)
            end
            Flux.update!(opt_state, D, grads[1])
        end
        println("Discriminator pretrain epoch $ep complete")
    end
end

pretrain_discriminator!(discriminator, target_Y, d_opt_state)

############################
# 9) Train surrogate: S(log(dmax)) ≈ log(Y(56)) - 1
############################
# Sample dmax across support (log-uniform is typical for positive rates/scales)
dmax_s    = exp.(rand(Uniform(log(HP.dmin), log(HP.dmax)), HP.n_surr))
Y_s_mech  = Float32[compute_output(d) for d in dmax_s]  # TRUE ODE targets

X_s = as_row(Float32.(log.(dmax_s)))            # (1, N)
Y_s = as_row(Float32.(logYfeat.(Y_s_mech)))     # (1, N)

optS = Flux.setup(ADAM(1e-3), surrogate)

for _ in 1:HP.surr_train_steps
    gs = Flux.gradient(surrogate) do m
        Flux.mse(m(X_s), Y_s)
    end
    Flux.update!(optS, surrogate, gs[1])
end

# Quick surrogate sanity check
begin
    d_test = exp.(range(log(HP.dmin), log(HP.dmax), length=200))
    Y_ode  = [compute_output(d) for d in d_test]
    X_test = reshape(Float32.(log.(d_test)), 1, :)
    feat_s = vec(surrogate(X_test))          # ≈ log(Y)-1
    Y_surr = exp.(feat_s .+ 1f0)             # back-transform to Y

    pchk = plot(d_test, Y_ode, xscale=:log10, label="ODE", xlabel="dmax", ylabel="Y(56)",
                title="Surrogate check")
    plot!(pchk, d_test, Y_surr, xscale=:log10, label="Surrogate")
    display(pchk)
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
    # Sample REAL batch from observed Y(56)
    idx = rand(1:length(target_Y), HP.batch_size)
    real_Y    = Float32.(target_Y[idx])
    real_feat = Float32.(logYfeat.(real_Y))   # (B,)

    # Generate FAKE batch (surrogate-space)
    z         = randn(Float32, HP.latent_dim, HP.batch_size)
    gen_logd  = vec(generator(z))             # (B,)
    gen_logd  = clamp_logd(gen_logd, HP.dmin, HP.dmax; enabled=HP.clamp_to_support)

    fake_feat = vec(surrogate(as_row(gen_logd)))  # (B,)

    # Optional: background fakes teach D behavior outside observed region
    if HP.use_bg_fake
        n_bg        = Int(round(HP.bg_fake_frac * HP.batch_size))
        fake_Y_bg   = rand(Uniform(HP.bg_Ymin, HP.bg_Ymax), n_bg)
        fake_feat_bg = Float32.(logYfeat.(fake_Y_bg))
        fake_feat    = vcat(fake_feat, fake_feat_bg)
    end

    # Critical: periodically inject TRUE-ODE fakes into D training
    if HP.use_true_fakes && (epoch % HP.truthD_every == 0)
        zt        = randn(Float32, HP.latent_dim, HP.truthD_batch)
        logd_t    = vec(generator(zt))
        logd_t    = clamp_logd(logd_t, HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
        dmax_t    = exp.(Float64.(logd_t))  # compute_output is Float64-friendly

        Y_truefake = Float32[compute_output(d) for d in dmax_t]
        feat_true  = Float32.(logYfeat.(Y_truefake))

        fake_feat  = vcat(fake_feat, feat_true)
    end

    # Build D minibatch: fakes then reals
    X = as_row(vcat(fake_feat, real_feat))
    y = as_row(vcat(ones(Float32, length(fake_feat)), zeros(Float32, length(real_feat))))

    # Optional: label noise (rarely needed; helps if D becomes too confident)
    if HP.label_noise > 0
        y .+= HP.label_noise .* rand(Float32, size(y))
    end

    # Take multiple D steps per epoch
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
    target_labels = zeros(Float32, 1, HP.batch_size)  # G wants D to say "real"

    g_loss_surr = 0f0
    gradsG = Flux.gradient(generator) do m
        logd = vec(m(z))
        logd = clamp_logd(logd, HP.dmin, HP.dmax; enabled=HP.clamp_to_support)
        feat = surrogate(as_row(logd))          # (1,B)
        pred = discriminator(feat)              # (1,B)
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

    # Sparse diagnostic: evaluate G via TRUE ODE (no backprop)
    if epoch % HP.diag_every == 0
        z_eval    = randn(Float32, HP.latent_dim, HP.batch_size)
        logd_eval = vec(generator(z_eval))
        logd_eval = clamp_logd(logd_eval, HP.dmin, HP.dmax; enabled=HP.clamp_to_support)

        d_eval    = exp.(Float64.(logd_eval))
        Y_eval    = Float32[compute_output(d) for d in d_eval]
        feat_eval = as_row(Float32.(logYfeat.(Y_eval)))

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

# Static loss curves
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
gen_Y    = Float32[compute_output(d) for d in gen_dmax]

# True parameters + observed endpoints
true_dmax = true_params.dmax
obs_Y     = Float32.(target_Y)

# Histogram overlays
p1 = overlay_hist(gen_dmax, true_dmax;
                  xlabel="dmax",
                  labels=("Generated dmax (n=$(HP.n_show))", "True dmax (n=$(length(true_dmax)))"))

p2 = overlay_hist(gen_Y, obs_Y;
                  xlabel="Tumor size at day 56",
                  labels=("Generated Y(56) (n=$(HP.n_show))", "Observed Y(56) (n=$(length(obs_Y)))"))

# Discriminator boundary plot 
Y_grid = range(0.01, 7.0, length=200) 
x_grid = as_row(Float32.(logYfeat.(Y_grid))) 
p_fake = vec(discriminator(x_grid)') 
p3 = plot(Y_grid, p_fake, xlabel="Y", ylabel="P(fake)", ylim=(0,1), title="Discriminator boundary") 
histogram!(twinx(), gen_Y, alpha=0.35, normalize=:probability, label="Generated Y (n=$(HP.n_show))") 
histogram!(twinx(), obs_Y, alpha=0.35, normalize=:probability, label="Observed Y (all)")

display(plot(p1, p2, p3, layout=(1,3), size=(1200,350)))

# Violin + boxplot overlays (dmax and Y)
df_dmax = DataFrame(
    group = vcat(fill("Generated dmax", HP.n_show), fill("True dmax", length(true_dmax))),
    value = vcat(Float64.(gen_dmax), Float64.(true_dmax))
)

df_Y = DataFrame(
    group = vcat(fill("Generated Y(56)", HP.n_show), fill("Observed Y(56)", length(obs_Y))),
    value = vcat(Float64.(gen_Y), Float64.(obs_Y))
)

pdmax = violin(df_dmax.group, df_dmax.value;
               legend=false,
               title="dmax distribution (violin + box)",
               xlabel="", ylabel="dmax", linewidth=0)
boxplot!(pdmax, df_dmax.group, df_dmax.value; legend=false, fillalpha=0.0, linewidth=2)

pY = violin(df_Y.group, df_Y.value;
            legend=false,
            title="Tumor endpoint Y(56) (violin + box)",
            xlabel="", ylabel="Y(56)", linewidth=0)
boxplot!(pY, df_Y.group, df_Y.value; legend=false, fillalpha=0.0, linewidth=2)

display(plot(pdmax, pY, layout=(1,2), size=(900,350)))

############################
# 12) Save results
############################
# Save both distributions to a single long-form CSV for downstream plotting
df_all = vcat(
    DataFrame(metric="Y(56)", group=df_Y.group, value=df_Y.value),
    DataFrame(metric="dmax",  group=df_dmax.group, value=df_dmax.value)
)
CSV.write("res-gan.csv", df_all)
println("Wrote res-gan.csv")
