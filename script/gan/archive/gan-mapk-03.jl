############################################################
# GAN for PMx Modeling (MAPK QSP) — CLEANED + LIVE MONITORING
#
# Goal:
#   Train a GAN to generate plausible QSP parameters (here: dmax)
#   so that simulated tumor size at day 56 matches observed data.
#
# Key upgrades in this rewrite:
#   (1) Live, updating loss plot for D and G during training
#   (2) Diagnostics overlay uses 1000 generator samples (params + Y)
#   (3) Cleanup + clearer structure + safer bookkeeping
#
# Notes / conventions:
#   - Discriminator outputs P(fake)
#   - Labels: fake = 1, real = 0
#   - Generator targets "real" => label 0
#   - Surrogate S(log(dmax)) ≈ log(Y(56)) - 1 is used for gradients
#   - TRUE ODE is used for evaluation/diagnostics (no ODE gradients for G)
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
using Statistics

# Reproducibility
Random.seed!(123)
#Random.seed!(111)

############################
# 1) Load model code + build baseline ODEProblem
############################
include(@projectroot("script", "gan", "funcs.jl"))
include(@projectroot("model", "julia", "mapk.jl"))

# ODE horizon: endpoint at day 56
tspan = (0.0, 56.0)
prob  = ODEProblem(mapkQSP!, u0, tspan, p)

# Load reference vPop and compute mean initial conditions / parameters
vpop = CSV.read(@projectroot("data", "derived", "mapk_vpop.csv"), DataFrame)
u0_mean, p_mean = compute_mean_params(vpop, prob)

# Baseline problem template
prob0 = remake(prob; u0=u0_mean, p=p_mean)

# Optional baseline check
begin
    sol = solve(prob0, Tsit5())
    tumor_baseline = [sol(ti)[:CELLS] for ti in sol.t]
    display(plot(sol.t, tumor_baseline, xlabel="Time (days)", ylabel="Tumor cells", label="Baseline"))
end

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

# Discriminator feature: stabilize scale and skewness
# D sees x = log(Y) - 1
logYfeat(y) = log(y) - 1.0

# Helper: reshape vector to (1, N) for Flux Dense layers
as_row(x::AbstractVector) = reshape(x, 1, :)

# Simple overlay histogram helper
function overlay_hist(a, b; bins=30, labels=("Generated","True"), xlabel="", xscale=:identity)
    p = histogram(a; bins=bins, normalize=:probability, alpha=0.45,
                  label=labels[1], xlabel=xlabel, xscale=xscale)
    histogram!(p, b; bins=bins, normalize=:probability, alpha=0.45, label=labels[2])
    return p
end

############################
# 4) Mechanistic simulator (truth model)
############################
function compute_output(dmax; prob=prob0)
    # Copy parameter container to avoid mutation leaks
    p_new = ComponentArray(prob.p)
    p_new[:dmax] = dmax

    # Solve at endpoint only (fast)
    prob_ = remake(prob; p=p_new)
    sol_  = solve(prob_, Tsit5(); saveat=56.0)

    return sol_[end][:CELLS]
end

############################
# 5) GAN architecture (G + D) + surrogate S
############################
latent_dim = 1   # z dimension
n_params   = 1   # only dmax

# Generator outputs log(dmax); we exponentiate to ensure positivity
generator = Chain(
    Dense(latent_dim, 4, leakyrelu),
    Dense(4, 8, leakyrelu),
    Dense(8, n_params)
)

# Discriminator input is 1-D feature: log(Y) - 1
# Output is P(fake) ∈ (0,1)
# discriminator = Chain(
#     Dense(1, 4, leakyrelu),
#     Dense(4, 8, leakyrelu),
#     Dense(8, 4, leakyrelu),
#     Dense(4, 1, sigmoid)
# )

discriminator = Chain(
    Dense(1, 32, leakyrelu),
    Dense(32, 32, leakyrelu),
    Dense(32, 16, leakyrelu),
    Dense(16, 1, sigmoid)
)


# Surrogate: log(dmax) -> log(Y(56)) - 1
surrogate = Chain(
    Dense(1, 16, leakyrelu),
    Dense(16, 16, leakyrelu),
    Dense(16, 1)
)

############################
# 6) Training setup (loss + optimizers)
############################
loss_fn(pred, labels) = Flux.binarycrossentropy(pred, labels)

d_optimizer = ADAM(5e-4, (0.5, 0.999))
#g_optimizer = ADAM(1e-3, (0.5, 0.999))
g_optimizer = ADAM(5e-4, (0.5, 0.999))

d_opt_state = Flux.setup(d_optimizer, discriminator)
g_opt_state = Flux.setup(g_optimizer, generator)

# Initialize generator bias near baseline dmax to avoid extreme starts
dmax0 = prob0.p[:dmax]
generator[end].bias .= log.([dmax0] .* 1.1)

############################
# 7) Optional discriminator pretraining
############################
function pretrain_discriminator!(D, real_Y, opt_state; epochs=5, batch_size=500)
    # Pretraining:
    #   "real" = observed Y
    #   "fake" = broad random Y
    # This gives D a head start and often stabilizes early GAN steps.

    fake_Y = rand(Uniform(0.05, 18.0), length(real_Y))
    X = vcat(logYfeat.(real_Y), logYfeat.(fake_Y))

    # Labels: real=0, fake=1 (D outputs P(fake))
    y = vcat(zeros(Float32, length(real_Y)), ones(Float32, length(fake_Y)))

    for ep in 1:epochs
        for i in 1:batch_size:length(X)
            idx = i:min(i+batch_size-1, length(X))
            xbatch = as_row(Float32.(X[idx]))
            ybatch = as_row(Float32.(y[idx]))

            grads = Flux.gradient(D) do m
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
# Why surrogate:
#   ODE is expensive and we don't backprop through solve().
#   Surrogate provides a fast differentiable mapping:
#     z -> G -> log(dmax) -> S -> feature -> D -> loss

n_surr = 5000

# IMPORTANT: range must cover likely generator exploration.
# If G saturates or produces out-of-range dmax, widen this interval.
dmin, dmax = 0.02, 0.10
dmax_s = exp.(rand(Uniform(log(dmin), log(dmax)), n_surr))

# Mechanistic outputs for surrogate training
Y_s_mech = Float32[compute_output(d) for d in dmax_s]

# Training pairs:
#   X_s: log(dmax)
#   Y_s: log(Y(56)) - 1
X_s = as_row(Float32.(log.(dmax_s)))
Y_s = as_row(Float32.(logYfeat.(Y_s_mech)))

optS = Flux.setup(ADAM(1e-3), surrogate)

# Train surrogate with MSE
for _ in 1:2000
    gs = Flux.gradient(surrogate) do m
        Flux.mse(m(X_s), Y_s)
    end
    Flux.update!(optS, surrogate, gs[1])
end

# Optional: quick surrogate sanity check plot
begin
    d_test = exp.(range(log(dmin), log(dmax), length=200))
    Y_ode  = [compute_output(d) for d in d_test]
    Y_surr = vec(surrogate(reshape(Float32.(log.(d_test)), 1, :)))
    Y_surr_back = exp.(Y_surr .+ 1f0)

    pchk = plot(d_test, Y_ode, xscale=:log10, label="ODE", xlabel="dmax", ylabel="Y(56)",
                title="Surrogate check")
    plot!(pchk, d_test, Y_surr_back, xscale=:log10, label="Surrogate")
    display(pchk)
end

############################
# 9) GAN training loop (robust live loss plotting)
############################
batch_size = 600
epochs     = 100 # 100

# Store losses
d_losses        = Float32[]   # D loss in surrogate-space (what D trains on)
g_losses_surr   = Float32[]   # G loss in surrogate-space (always defined; great for live monitoring)
g_losses_true   = Float32[]   # TRUE ODE diagnostic (only computed every diag_every; may be sparse)
g_true_epochs   = Int[]       # epochs where g_losses_true is computed

# Stabilizers
label_noise        = 0.01f0  #0.05f0
d_steps_per_epoch  = 5
diag_every         = 5        # expensive diagnostic frequency

# Live plotting controls
plot_every  = 1               # update plot every N epochs (set to 5/10 if slow)
show_window = true            # tries gui(); safe to leave true

# --- Build a live plot and keep the displayed handle ---
p_live = plot(
    title="Training losses (live)",
    xlabel="Epoch",
    ylabel="Loss",
    legend=:topright
)

# Show once so a window/pane exists
plt_handle = display(p_live)
if show_window
    try
        gui()
    catch
    end
end

for epoch in 1:epochs

    # --------------------------------------------------------
    # (A) Discriminator updates
    # --------------------------------------------------------
    idx = rand(1:length(target_Y), batch_size)
    real_Y = Float32.(target_Y[idx])

    z = randn(Float32, latent_dim, batch_size)
    gen_logd = vec(generator(z))  # log(dmax)

    fake_feat = vec(surrogate(as_row(Float32.(gen_logd))))     # fake features: log(Y)-1
    real_feat = Float32.(logYfeat.(real_Y))                    # real features: log(Y)-1

    X = as_row(vcat(fake_feat, real_feat))

    # Labels: fake=1, real=0 (D outputs P(fake))
    y = as_row(vcat(ones(Float32, batch_size), zeros(Float32, batch_size)))
    y .+= label_noise .* rand(Float32, size(y))

    for _ in 1:d_steps_per_epoch
        gradsD = Flux.gradient(discriminator) do m
            loss_fn(m(X), y)
        end
        Flux.update!(d_opt_state, discriminator, gradsD[1])
    end

    # --------------------------------------------------------
    # (B) Generator update (surrogate gradients)
    # --------------------------------------------------------
    z = randn(Float32, latent_dim, batch_size)
    target_labels = zeros(Float32, 1, batch_size)  # want D to say "real" => 0

    # We'll also compute the surrogate-space G loss for monitoring (cheap, no ODE)
    g_loss_surr = 0f0

    gradsG = Flux.gradient(generator) do m
        gen_logd = vec(m(z))
        feat = surrogate(as_row(Float32.(gen_logd)))  # (1,B)
        pred = discriminator(feat)
        g_loss_surr = Float32(loss_fn(pred, target_labels))
        g_loss_surr
    end
    Flux.update!(g_opt_state, generator, gradsG[1])

    # --------------------------------------------------------
    # (C) Monitoring losses
    # --------------------------------------------------------
    d_loss = Float32(loss_fn(discriminator(X), y))

    push!(d_losses, d_loss)
    push!(g_losses_surr, g_loss_surr)

    # TRUE ODE diagnostic (expensive): compute only every diag_every epochs
    if epoch % diag_every == 0
        z_eval = randn(Float32, latent_dim, batch_size)
        gen_d_eval = exp.(vec(generator(z_eval)))
        gen_Y_eval = Float32[compute_output(d) for d in gen_d_eval]
        gen_feat_eval = as_row(Float32.(logYfeat.(gen_Y_eval)))
        g_loss_true = Float32(loss_fn(discriminator(gen_feat_eval), target_labels))

        push!(g_losses_true, g_loss_true)
        push!(g_true_epochs, epoch)
    end

    # --------------------------------------------------------
    # (D) Live plot update (robust across backends)
    # --------------------------------------------------------
    if epoch % plot_every == 0
        # overwrite=true clears previous series and redraws cleanly
        plot!(
            p_live,
            color = :red,
            1:length(d_losses), d_losses;
            label="D loss (surrogate)",
            overwrite=true,
            legend=false
        )
        plot!(
            p_live,
            color = :blue,
            1:length(g_losses_surr), g_losses_surr;
            label="G loss (surrogate)"
        )

        if !isempty(g_losses_true)
            plot!(
                p_live,
                color = :cyan,
                g_true_epochs, g_losses_true;
                label="G loss (true ODE, sparse)"
            )
        end

        display(p_live)
        if show_window
            try
                gui()
            catch
            end
        end
    end

    if epoch % 10 == 0
        msg_true = (!isempty(g_true_epochs) && g_true_epochs[end] == epoch) ? string(round(g_losses_true[end], sigdigits=4)) : "NA"
        println("Epoch $epoch | D = $(round(d_loss, sigdigits=4)) | G_surr = $(round(g_loss_surr, sigdigits=4)) | G_true = $msg_true")
    end
end


############################
# 10) Visualization + diagnostics
############################

# Final loss curves (static)
p_loss = plot(1:length(d_losses), d_losses;
              label="D loss (surrogate)",
              xlabel="Epoch", ylabel="Loss", title="Training losses",
              lw=2)

plot!(p_loss, 1:length(g_losses_surr), g_losses_surr;
      label="G loss (surrogate)",
      lw=2)

# TRUE ODE loss (sparse epochs) — plot as a line, no markers
if !isempty(g_losses_true)
    plot!(p_loss, g_true_epochs, g_losses_true;
          label="G loss (true ODE, sparse)",
          lw=2,
          marker=:none)
end

display(p_loss)


# --------------------------------------------------------
# Sample from generator and evaluate with TRUE ODE
# --------------------------------------------------------
n_show = 1000
z = randn(Float32, latent_dim, n_show)
gen_dmax = exp.(vec(generator(z)))
gen_Y    = Float32[compute_output(d) for d in gen_dmax]

# Match "true" sample size to 1000 for cleaner overlay
true_dmax = true_params.dmax
true_dmax_cmp = true_dmax[rand(1:length(true_dmax), n_show)]

obs_Y = Float32.(target_Y)
obs_Y_cmp = obs_Y[rand(1:length(obs_Y), n_show)]  # sample observed to n_show for apples-to-apples

# --------------------------------------------------------
# Histogram overlays
# --------------------------------------------------------
p1 = overlay_hist(gen_dmax, true_dmax_cmp, xlabel="dmax", xscale=:log10,
                  labels=("Generated dmax (n=1000)","True dmax (n=1000)"))

p2 = overlay_hist(gen_Y, obs_Y_cmp, xlabel="Tumor size at day 56",
                  labels=("Generated Y(56) (n=1000)","Observed Y(56) (n=1000)"))

# --------------------------------------------------------
# Discriminator curve: P(fake) vs Y + density overlays
# --------------------------------------------------------
Y_grid = range(0.01, 7.0, length=200)
x_grid = as_row(Float32.(logYfeat.(Y_grid)))
p_fake = vec(discriminator(x_grid)')  # vector for plotting

p3 = plot(Y_grid, p_fake, xlabel="Y", ylabel="P(fake)", ylim=(0,1),
          title="Discriminator boundary")

# Overlay densities on secondary axis
histogram!(twinx(), gen_Y, alpha=0.35, normalize=:probability, label="Generated Y (n=1000)")
histogram!(twinx(), obs_Y, alpha=0.35, normalize=:probability, label="Observed Y (all)")

display(plot(p1, p2, p3, layout=(1,3), size=(1200,350)))

# --------------------------------------------------------
# Violin + boxplot overlays (dmax and Y)
#   Uses StatsPlots' violin + boxplot, plotted on the same axes.
#   Tip: For dmax, log-scale the y-axis is often more informative.
# --------------------------------------------------------
try

    # Build long-form data for plotting
    df_dmax = DataFrame(
        group = vcat(fill("True dmax", n_show), fill("Generated dmax", n_show)),
        value = vcat(Float64.(true_dmax_cmp), Float64.(gen_dmax))
    )

    df_Y = DataFrame(
        group = vcat(fill("Observed Y(56)", n_show), fill("Generated Y(56)", n_show)),
        value = vcat(Float64.(obs_Y_cmp), Float64.(gen_Y))
    )

    # --- dmax violin with box overlay ---
    pdmax = violin(df_dmax.group, df_dmax.value;
                   legend=false,
                   title="dmax distribution (violin + box, n=1000 each)",
                   xlabel="",
                   ylabel="dmax",
                   linewidth=0)

    # Overlay a compact boxplot on top of the violin
    boxplot!(pdmax, df_dmax.group, df_dmax.value;
             legend=false,
             fillalpha=0.0,      # transparent boxes (so violin shows)
             linewidth=2)


    # --- Y violin with box overlay ---
    pY = violin(df_Y.group, df_Y.value;
                legend=false,
                title="Tumor endpoint Y(56) (violin + box, n=1000 each)",
                xlabel="",
                ylabel="Y(56)",
                linewidth=0)

    boxplot!(pY, df_Y.group, df_Y.value;
             legend=false,
             fillalpha=0.0,
             linewidth=2)

    display(plot(pdmax, pY, layout=(1,2), size=(900,350)))

catch e
    @warn "Skipping violin+box plots (StatsPlots/DataFrames issue): $e"
end

############################
# 11) Optional boxplots (nice quick visual)
############################
try
    df_Y2 = DataFrame(obs = obs_Y_cmp, pred = gen_Y)
    df_Y2 = @pivot_longer(df_Y2, obs:pred)
    display(boxplot(df_Y2.variable, df_Y2.value, legend=false, title="Y(56): observed vs generated (n=1000)"))

    df_dmax2 = DataFrame(true_dmax = true_dmax_cmp, gen_dmax = gen_dmax)
    df_dmax2 = @pivot_longer(df_dmax2, true_dmax:gen_dmax)
    display(boxplot(df_dmax2.variable, df_dmax2.value, legend=false, title="dmax: true vs generated (n=1000)"))

    display(histogram(df_dmax2.value, group=df_dmax2.variable, normalize=:probability, alpha=0.4))
catch e
    @warn "Skipping DataFrames boxplots/histogram (missing DataFrames or other issue): $e"
end

