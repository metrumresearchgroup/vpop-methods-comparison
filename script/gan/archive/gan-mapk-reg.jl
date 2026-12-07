############################################################
# GAN for PMx Modeling (MAPK QSP) — cleaned + organized
#
# Goal:
#   Train a GAN to generate plausible QSP parameters (here: dmax)
#   so that simulated tumor size at day 56 matches observed data.
#
# High-level structure:
#   1) Load model + data; define baseline ODEProblem
#   2) Define helper utilities (feature transform, simulator)
#   3) Define GAN (G, D) and optimizers
#   4) Pretrain D (optional, helps stabilize early training)
#   5) Train surrogate S: log(dmax) -> log(Y(56)) - 1
#   6) Train GAN:
#        - D trains on REAL observed features vs FAKE surrogate features
#        - G trains through surrogate to fool D (no ODE gradients)
#   7) Evaluate with the true ODE + plot diagnostics
#
# Notes / conventions:
#   - Discriminator outputs P(fake)
#   - Labels: fake = 1, real = 0
#   - Generator targets "real" => label 0
#   - The ODE model is used for evaluation/visualization, not for G gradients
#   - Added regularization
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
using SciMLSensitivity           # included for future adjoint-based variants
using CSV
using RData
using Tidier, TidierStrings
using ComponentArrays
using Parameters: @unpack

# Reproducibility: keep fixed while iterating on code/hyperparams
Random.seed!(123)
#Random.seed!(1)  # works-ish
#Random.seed!(111)

############################
# 1) Load model code + build baseline ODEProblem
############################
include(@projectroot("script", "gan", "funcs.jl"))
include(@projectroot("model", "julia", "mapk.jl"))

# ODE horizon: we care about tumor at day 56
tspan = (0.0, 56.0)
prob  = ODEProblem(mapkQSP!, u0, tspan, p)

# Load reference vPop and compute mean initial conditions / parameters
vpop = CSV.read(@projectroot("data", "derived", "mapk_vpop.csv"), DataFrame)
u0_mean, p_mean = compute_mean_params(vpop, prob)

# Baseline problem used as a template for all simulations
prob0 = remake(prob; u0=u0_mean, p=p_mean)

# Quick baseline check (optional)
sol = solve(prob0, Tsit5())
tumor_baseline = [sol(ti)[:CELLS] for ti in sol.t]
plot(sol.t, tumor_baseline, xlabel="Time (days)", ylabel="Tumor cells", label="Baseline")

############################
# 2) Load synthetic observations + align baseline parameters
############################
synth_data   = load(@projectroot("data", "derived", "synthetic-data.rds"))
observations = synth_data[3]      # tumor observations over time
true_params  = synth_data[4]      # ground-truth parameters (evaluation only)

# Training target: tumor size at day 56
target_Y = @pull(@filter(observations, time == 56.0), TUMOR)

# Align prob0 parameters to synthetic-data baseline (synth_data stores log-params)
keys_syn = Symbol.(synth_data[1][4])
vals_syn = exp.(values(synth_data[1][1]))

p_update = ComponentArray(NamedTuple{tuple(keys_syn...)}(vals_syn))
p_update = ComponentArray((; p_mean..., p_update...))
prob0    = remake(prob0; p=p_update)

############################
# 3) Small utilities
############################

# Feature transform used by discriminator: stabilize scale / reduce skewness
# We feed D: x = log(Y) - 1
logYfeat(y) = log(y) - 1.0

# Helper: reshape a Vector to a (1, N) "mini-batch" for Flux Dense layers
as_row(x::AbstractVector) = reshape(x, 1, :)

############################
# 4) Mechanistic simulator (truth model)
############################
function compute_output(dmax; prob=prob0)
    # Each call must be independent: copy parameter container (avoid mutation leaks)
    p_new = ComponentArray(prob.p)
    p_new[:dmax] = dmax

    # Solve only at the endpoint to reduce cost
    prob_ = remake(prob; p=p_new)
    sol_  = solve(prob_, Tsit5(); saveat=56.0)

    # Return tumor cells at final time
    return sol_[end][:CELLS]
end

############################
# 5) GAN architecture (G + D)
############################
latent_dim = 1    # dimension of latent noise z
n_params   = 1    # only dmax (1 parameter) is generated

# Generator outputs log(dmax); we exponentiate to ensure positivity
generator = Chain(
    Dense(latent_dim, 4, leakyrelu),
    Dense(4, 8, leakyrelu),
    Dense(8, n_params)
)

# Discriminator input is 1-D feature: log(Y)-1
# Output is P(fake) ∈ (0,1)
discriminator = Chain(
    Dense(1, 4, leakyrelu),
    Dense(4, 8, leakyrelu),
    Dense(8, 4, leakyrelu),
    Dense(4, 1, sigmoid)
)

############################
# 6) Training setup (loss + optimizers)
############################
loss_fn(pred, labels) = Flux.binarycrossentropy(pred, labels)

d_optimizer = ADAM(5e-4, (0.5, 0.999))
g_optimizer = ADAM(1e-3, (0.5, 0.999))

d_opt_state = Flux.setup(d_optimizer, discriminator)
g_opt_state = Flux.setup(g_optimizer, generator)

# Initialize generator bias close to baseline dmax to avoid extreme starting outputs
dmax0 = prob0.p[:dmax]
generator[end].bias .= log.([dmax0] .* 1.1)

############################
# 7) Optional discriminator pretraining
############################
function pretrain_discriminator!(D, real_Y, opt_state; epochs=5, batch_size=500)
    # Pretraining idea:
    #   Give D a simple classification problem:
    #     - "real" = observed Y
    #     - "fake" = broad random values
    #   This helps stabilize early GAN steps.

    fake_Y = rand(Uniform(0.05, 18.0), length(real_Y))

    # Feature space for D: log(Y) - 1
    X = vcat(logYfeat.(real_Y), logYfeat.(fake_Y))

    # Labels: real=0, fake=1 (consistent with "P(fake)" output)
    y = vcat(zeros(Float32, length(real_Y)), ones(Float32, length(fake_Y)))

    # Mini-batch SGD over pretrain data
    for ep in 1:epochs
        for i in 1:batch_size:length(X)
            idx = i:min(i+batch_size-1, length(X))
            xbatch = as_row(Float32.(X[idx]))
            ybatch = as_row(Float32.(y[idx]))

            grads = gradient(D) do m
                loss_fn(m(xbatch), ybatch)
            end
            Flux.update!(opt_state, D, grads[1])
        end
        println("Discriminator pretrain epoch $ep complete")
    end
end

pretrain_discriminator!(discriminator, target_Y, d_opt_state)

############################
# 8) Train surrogate S(log(dmax)) ≈ log(Y(56)) - 1
############################
# Why we need a surrogate:
#   The ODE solve is expensive and not used for differentiating generator updates.
#   We instead train a fast neural approximation S so gradients can flow:
#     z -> G -> dmax -> S -> feature -> D -> loss

# Number of training samples for surrogate
n_surr = 5000

# Sampling strategy for surrogate training:
#   Sample dmax across a plausible range (uniform in log-space is robust).
# IMPORTANT: Choose dmin/dmax wide enough to cover regions G might explore.
# Your current values (0.02, 0.1) are VERY narrow; widen if you see saturation.
dmin, dmax = 0.01, 0.10
#dmin, dmax = prob0.p[:dmax] / 50, prob0.p[:dmax] * 50
#dmin = quantile(true_params.dmax, 0.001) / 2
#dmax = quantile(true_params.dmax, 0.999) * 2
dmax_s = exp.(rand(Uniform(log(dmin), log(dmax)), n_surr))

# Mechanistic outputs for surrogate training pairs
Y_s_mech = Float32[compute_output(d) for d in dmax_s]

# Surrogate training data:
#   input  X_s: log(dmax)
#   output Y_s: log(Y(56)) - 1
X_s = as_row(Float32.(log.(dmax_s)))
Y_s = as_row(Float32.(logYfeat.(Y_s_mech)))

# Surrogate model (small MLP)
surrogate = Chain(
    Dense(1, 16, leakyrelu),
    Dense(16, 16, leakyrelu),
    Dense(16, 1)
)

optS = Flux.setup(ADAM(1e-3), surrogate)

# Train surrogate with MSE
# Tip: if surrogate accuracy is poor, increase network width/depth or n_surr,
# and consider normalizing X_s and Y_s.
for _ in 1:2000
    gs = gradient(surrogate) do m
        Flux.mse(m(X_s), Y_s)
    end
    Flux.update!(optS, surrogate, gs[1])
end

# quick check for surrogate vs ODE
d_test = exp.(range(log(dmin), log(dmax), length=200))
Y_ode  = [compute_output(d) for d in d_test]
Y_surr = vec(surrogate(reshape(Float32.(log.(d_test)), 1, :)))
Y_surr_back = exp.(Y_surr .+ 1f0)

plot(d_test, Y_ode, xscale=:log10, label="ODE", xlabel="dmax", ylabel="Y(56)")
plot!(d_test, Y_surr_back, xscale=:log10, label="Surrogate")


############################
# 9) GAN training loop (with generator regularization)
############################

batch_size = 600 #500 #250 #600
epochs     = 100 #300

d_losses = Float32[]
g_losses = Float32[]

# Label smoothing magnitude for D
label_noise = 0.05f0

# -----------------------------
# Generator regularizer settings
# -----------------------------
# Regularizer operates on log(dmax) to:
#   - discourage mode collapse (too narrow dmax)
#   - discourage drift to extreme low/high dmax
#
# In this synthetic study, we can set the "prior" target moments from true_params.
# In real data, replace these with a literature prior or expert-chosen values.
μ_prior = Float32(mean(log.(true_params.dmax)))
σ_prior = Float32(std(log.(true_params.dmax)))

λ_reg = 0.05f0  # strength of regularizer; try 0.01–0.2

for epoch in 1:epochs

    # --------------------------------------------------------
    # (A) Discriminator update
    # --------------------------------------------------------
    # Sample a mini-batch from observed tumor endpoints (real data)
    idx    = rand(1:length(target_Y), batch_size)
    real_Y = Float32.(target_Y[idx])

    # Generate a batch of parameters from generator
    # We operate in log-space for stability:
    #   gen_logd = log(dmax)
    z        = randn(Float32, latent_dim, batch_size)
    gen_logd = Float32.(vec(generator(z)))     # (batch_size,)
    gen_dmax = exp.(gen_logd)                  # positive (not needed in D step unless you want it)

    # Fake features for D via surrogate: surrogate takes log(dmax) as input,
    # and returns feature-space tumor outcome (log(Y)-1).
    fake_feat = Float32.(vec(surrogate(as_row(gen_logd))))   # length=batch_size

    # Real features for D: transform observed Y into same feature space
    real_feat = Float32.(logYfeat.(real_Y))                  # length=batch_size

    # Build discriminator training batch: (1, 2*batch_size)
    X = as_row(vcat(fake_feat, real_feat))

    # Labels: fake=1, real=0 (consistent with D output = P(fake))
    y = as_row(vcat(ones(Float32, batch_size),
                    zeros(Float32, batch_size)))

    # Optional label noise / smoothing to avoid overconfident D
    y .+= label_noise .* rand(Float32, size(y))

    # Update D multiple times per G update (stability trick)
    for _ in 1:2
        gradsD = gradient(discriminator) do D
            loss_fn(D(X), y)
        end
        Flux.update!(d_opt_state, discriminator, gradsD[1])
    end

    # --------------------------------------------------------
    # (B) Generator update (GAN loss + dmax moment regularizer)
    # --------------------------------------------------------
    # Generator wants D to predict "real" => label 0
    z = randn(Float32, latent_dim, batch_size)
    target_labels = zeros(Float32, 1, batch_size)

    gradsG = gradient(generator) do G
        # Generate log(dmax)
        gen_logd = Float32.(vec(G(z)))

        # Push through surrogate to get feature-space tumor output
        yhat = surrogate(as_row(gen_logd))   # shape (1, batch_size)

        # (1) GAN objective: fool discriminator into outputting "real" (0)
        L_gan = loss_fn(discriminator(yhat), target_labels)

        # (2) Regularizer: keep log(dmax) distribution near prior moments
        #     This prevents the generator from "cheating" by collapsing into
        #     only low or only high dmax solutions that match Y(56).
        L_reg = (mean(gen_logd) - μ_prior)^2 + (std(gen_logd) - σ_prior)^2

        # Total generator loss
        L_gan + λ_reg * L_reg
    end
    Flux.update!(g_opt_state, generator, gradsG[1])

    # --------------------------------------------------------
    # (C) Monitoring (losses)
    # --------------------------------------------------------
    # D loss (in surrogate feature space)
    d_loss = Float32(loss_fn(discriminator(X), y))

    # Optional "reality check": evaluate generator with TRUE ODE,
    # then score using the discriminator (diagnostic only).
    z_eval     = randn(Float32, latent_dim, batch_size)
    gen_logd_e = Float32.(vec(generator(z_eval)))
    gen_d_eval = exp.(gen_logd_e)
    gen_Y_eval = Float32[compute_output(d) for d in gen_d_eval]
    gen_feat_eval = as_row(Float32.(logYfeat.(gen_Y_eval)))

    g_loss = Float32(loss_fn(discriminator(gen_feat_eval), target_labels))

    push!(d_losses, d_loss)
    push!(g_losses, g_loss)

    if epoch % 10 == 0
        println("Epoch $epoch | D loss = $d_loss | G loss = $g_loss")
        println("  G log(dmax): mean=$(mean(gen_logd_e)) std=$(std(gen_logd_e))  (prior mean=$μ_prior std=$σ_prior)")
    end
end


############################
# 10) Visualization + diagnostics
############################

# Loss curves
p_loss = plot(d_losses, label="D loss", xlabel="Epoch", ylabel="Loss", title="Training losses")
plot!(p_loss, g_losses, label="G loss")
display(p_loss)

# Utility: overlay histograms
function overlay_hist(a, b; bins=30, labels=("Generated","True"), xlabel="", xscale=:identity)
    p = histogram(a; bins=bins, normalize=:probability, alpha=0.45,
                  label=labels[1], xlabel=xlabel, xscale=xscale)
    histogram!(p, b; bins=bins, normalize=:probability, alpha=0.45, label=labels[2])
    return p
end

# Sample from generator and evaluate with the TRUE ODE model
n_show = length(true_params.dmax)
z = randn(Float32, latent_dim, n_show)
gen_dmax = exp.(vec(generator(z)))
gen_Y    = Float32[compute_output(d) for d in gen_dmax]

# dmax distribution: generated vs true (true_params is only available in synthetic study)
p1 = overlay_hist(gen_dmax, true_params.dmax, xlabel="dmax", xscale=:log10,
                  labels=("Generated dmax","True dmax"))

# Tumor endpoint distribution: generated vs observed
p2 = overlay_hist(gen_Y, Float32.(target_Y), xlabel="Tumor size at day 56",
                  labels=("Generated Y(56)","Observed Y(56)"))

# Discriminator curve: P(fake) as a function of Y (in feature space)
Y_grid = range(0.01, 7.0, length=200)
x_grid = as_row(Float32.(logYfeat.(Y_grid)))
p_fake = vec(discriminator(x_grid)')     # Vector for plotting

p3 = plot(Y_grid, p_fake, xlabel="Y", ylabel="P(fake)", ylim=(0,1),
          title="Discriminator boundary")

# Overlay densities on second axis
histogram!(twinx(), gen_Y, alpha=0.35, normalize=:probability, label="Generated Y")
histogram!(twinx(), target_Y, alpha=0.35, normalize=:probability, label="Observed Y")

display(plot(p1, p2, p3, layout=(1,3), size=(1200,350)))

# Optional boxplots (requires DataFrame)
# NOTE: DataFrames isn't imported above in your snippet; if you want boxplots,
#       add `using DataFrames` at the top.
try
    df_Y = DataFrame(obs = target_Y, pred = gen_Y)
    df_Y = @pivot_longer(df_Y, obs:pred)
    display(boxplot(df_Y.variable, df_Y.value, legend=false, title="Y(56): observed vs generated"))

    df_dmax = DataFrame(true_dmax = true_params.dmax, gen_dmax = gen_dmax)
    df_dmax = @pivot_longer(df_dmax, true_dmax:gen_dmax)
    display(boxplot(df_dmax.variable, df_dmax.value, legend=false, title="dmax: true vs generated"))

    display(histogram(df_dmax.value, group=df_dmax.variable, normalize=:probability, alpha=0.4))
catch e
    @warn "Skipping DataFrames boxplots/histogram (missing DataFrames or other issue): $e"
end
