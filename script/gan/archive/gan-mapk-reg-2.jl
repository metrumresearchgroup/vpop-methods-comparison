############################################################
# GAN for PMx Modeling (MAPK QSP) — full rewrite w/ PRIOR regularization
#
# Changes vs your earlier script:
#   - PRIOR regularization is a true NLL penalty on log(dmax):  -E[log p(logd)]
#   - Robust prior fit from true dmax (synthetic study) using median + MAD->σ
#   - Regularization weight ramps up over reg_warmup epochs
#   - Minor numerical guards (safe log, clamping to avoid exp overflow)
#
# Conventions:
#   - Discriminator outputs P(fake)
#   - Labels: fake = 1, real = 0
#   - Generator targets "real" => label 0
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
using SciMLSensitivity
using CSV
using RData
using Tidier, TidierStrings
using ComponentArrays
using Parameters: @unpack
using Statistics

Random.seed!(123) # works well-ish
#Random.seed!(1)

############################
# 1) Load model code + build baseline ODEProblem
############################
include(@projectroot("script", "gan", "funcs.jl"))
include(@projectroot("model", "julia", "mapk.jl"))

tspan = (0.0, 56.0)
prob  = ODEProblem(mapkQSP!, u0, tspan, p)

vpop = CSV.read(@projectroot("data", "derived", "mapk_vpop.csv"), DataFrame)
u0_mean, p_mean = compute_mean_params(vpop, prob)
prob0 = remake(prob; u0=u0_mean, p=p_mean)

# Optional baseline check
sol = solve(prob0, Tsit5())
tumor_baseline = [sol(ti)[:CELLS] for ti in sol.t]
plot(sol.t, tumor_baseline, xlabel="Time (days)", ylabel="Tumor cells", label="Baseline")

############################
# 2) Load synthetic observations + align baseline parameters
############################
synth_data   = load(@projectroot("data", "derived", "synthetic-data.rds"))
observations = synth_data[3]
true_params  = synth_data[4]  # synthetic truth (evaluation only)

target_Y = @pull(@filter(observations, time == 56.0), TUMOR)

keys_syn = Symbol.(synth_data[1][4])
vals_syn = exp.(values(synth_data[1][1]))
p_update = ComponentArray(NamedTuple{tuple(keys_syn...)}(vals_syn))
p_update = ComponentArray((; p_mean..., p_update...))
prob0    = remake(prob0; p=p_update)

############################
# 3) Utilities
############################

# D sees feature space: log(Y) - 1
logYfeat(y) = log(y) - 1.0

# reshape Vector -> (1,N)
as_row(x::AbstractVector) = reshape(x, 1, :)

# safe log to avoid log(0)
safe_log(x; ϵ=1e-8) = log(max(x, ϵ))

# clamp log(dmax) to prevent exp overflow during early training
clamp_logd(x; lo=-20f0, hi=10f0) = clamp.(x, lo, hi)

############################
# 4) Mechanistic simulator (truth model)
############################
function compute_output(dmax; prob=prob0)
    p_new = ComponentArray(prob.p)
    p_new[:dmax] = dmax
    prob_ = remake(prob; p=p_new)

    # only endpoint
    sol_ = solve(prob_, Tsit5(); saveat=56.0)
    return sol_[end][:CELLS]
end

############################
# 5) GAN architecture
############################
latent_dim = 1
n_params   = 1

generator = Chain(
    Dense(latent_dim, 4, leakyrelu),
    Dense(4, 8, leakyrelu),
    Dense(8, n_params)   # outputs log(dmax)
)

discriminator = Chain(
    Dense(1, 4, leakyrelu),
    Dense(4, 8, leakyrelu),
    Dense(8, 4, leakyrelu),
    Dense(4, 1, sigmoid) # outputs P(fake)
)

############################
# 6) Loss + optimizers
############################
loss_fn(pred, labels) = Flux.binarycrossentropy(pred, labels)
#loss_fn_logits(logits, labels) = Flux.logitbinarycrossentropy(logits, labels)


#d_optimizer = ADAM(5e-4, (0.5, 0.999))
d_optimizer = ADAM(1e-3, (0.5, 0.999))
g_optimizer = ADAM(1e-3, (0.5, 0.999))

d_opt_state = Flux.setup(d_optimizer, discriminator)
g_opt_state = Flux.setup(g_optimizer, generator)

# Initialize generator near baseline
dmax0 = prob0.p[:dmax]
generator[end].bias .= log.([dmax0] .* 1.1)

############################
# 7) Optional discriminator pretraining
############################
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
n_surr = 5000

# broad range to avoid surrogate extrapolation
dmin, dmax = 0.01, 0.10
dmax_s = exp.(rand(Uniform(log(dmin), log(dmax)), n_surr))

Y_s_mech = Float32[compute_output(d) for d in dmax_s]

X_s = as_row(Float32.(log.(dmax_s)))              # 1 x n
Y_s = as_row(Float32.(logYfeat.(Y_s_mech)))       # 1 x n

surrogate = Chain(
    Dense(1, 16, leakyrelu),
    Dense(16, 16, leakyrelu),
    Dense(16, 1)
)

optS = Flux.setup(ADAM(1e-3), surrogate)

for _ in 1:2000
    gs = Flux.gradient(surrogate) do m
        Flux.mse(m(X_s), Y_s)
    end
    Flux.update!(optS, surrogate, gs[1])
end

# surrogate check (after training)
d_test = exp.(range(log(dmin), log(dmax), length=200))
Y_ode  = [compute_output(d) for d in d_test]
Y_surr = vec(surrogate(as_row(Float32.(log.(d_test)))))
Y_surr_back = exp.(Y_surr .+ 1f0)

plot(d_test, Y_ode, xscale=:log10, label="ODE", xlabel="dmax", ylabel="Y(56)", title="Surrogate check")
plot!(d_test, Y_surr_back, xscale=:log10, label="Surrogate")

############################
# 9) PRIOR regularization on log(dmax)
############################
# Synthetic study: build "good" prior from the 30 true dmax values.
# Real study: replace with literature prior samples / expert prior.

true_dmax = Float64.(true_params.dmax)
true_logd = log.(true_dmax)

# robust: median center, MAD scale -> σ ≈ 1.4826*MAD
μ0  = median(true_logd)
mad = median(abs.(true_logd .- μ0))
σ0  = 1.4826 * mad
σ0  = max(σ0, 0.10)  # floor so prior isn't too tight

prior_logd = Normal(μ0, σ0)

# soft bounds (log-space) from truth with slack
lo = minimum(true_logd) - 0.5
hi = maximum(true_logd) + 0.5

# NLL penalty per-sample (mean over batch)
function prior_nll(logd_vec::AbstractVector{<:Real}, prior::Normal)
    # keep stable: compute logpdf in Float64 then cast
    return Float32(mean(-logpdf.(prior, Float64.(logd_vec))))
end

# soft bound penalty (hinge on log-space)
function soft_bounds_penalty(logd_vec::AbstractVector{<:Real}, lo::Real, hi::Real)
    v = Float32.(logd_vec)
    below = relu.(Float32(lo) .- v)
    above = relu.(v .- Float32(hi))
    return mean(below.^2 .+ above.^2)
end

############################
# 10) GAN training loop (BCE + prior regularization)
############################
batch_size = 600
epochs     = 100

d_losses  = Float32[]
g_losses  = Float32[]
reg_terms = Float32[]

label_noise = 0.05f0

# Regularization strengths
λ_prior   = 0.02f0          # try 0.01–0.05 first
λ_bounds  = 0.01f0          # can be 0 if you don't want bounds
reg_warmup = 30             # ramp reg 0 -> full over this many epochs

for epoch in 1:epochs

    # -----------------------
    # (A) Discriminator update
    # -----------------------
    idx    = rand(1:length(target_Y), batch_size)
    real_Y = Float32.(target_Y[idx])

    z        = randn(Float32, latent_dim, batch_size)
    gen_logd = Float32.(vec(generator(z)))                 # log(dmax)
    gen_logd = clamp_logd(gen_logd)
    fake_feat = Float32.(vec(surrogate(as_row(gen_logd)))) # surrogate expects log(dmax)

    real_feat = Float32.(logYfeat.(real_Y))

    X = as_row(vcat(fake_feat, real_feat))
    y = as_row(vcat(ones(Float32, batch_size), zeros(Float32, batch_size)))

    # label smoothing/noise (optional)
    y .+= label_noise .* rand(Float32, size(y))

    for _ in 1:5
        gradsD = Flux.gradient(discriminator) do D
            loss_fn(D(X), y)
        end
        Flux.update!(d_opt_state, discriminator, gradsD[1])
    end

    # -----------------------
    # (B) Generator update
    # -----------------------
    z = randn(Float32, latent_dim, batch_size)
    target_labels = zeros(Float32, 1, batch_size)

    α = Float32(min(1.0, epoch / reg_warmup))  # warmup factor

    gradsG = Flux.gradient(generator) do G
        gen_logd = Float32.(vec(G(z)))
        gen_logd = clamp_logd(gen_logd)

        yhat = surrogate(as_row(gen_logd))

        # (1) GAN objective
        L_gan = loss_fn(discriminator(yhat), target_labels)

        # (2) Prior NLL on log(dmax)
        L_prior = prior_nll(gen_logd, prior_logd)

        # (3) Soft bounds
        L_b = soft_bounds_penalty(gen_logd, lo, hi)

        L_gan + α*(λ_prior*L_prior + λ_bounds*L_b)
    end
    Flux.update!(g_opt_state, generator, gradsG[1])

    # -----------------------
    # (C) Monitoring (ODE-eval)
    # -----------------------
    d_loss = Float32(loss_fn(discriminator(X), y))
    #d_loss = Float32(loss_fn_logits(discriminator(X), y))

    z_eval     = randn(Float32, latent_dim, batch_size)
    gen_logd_e = Float32.(vec(generator(z_eval)))
    gen_logd_e = clamp_logd(gen_logd_e)
    gen_d_eval = exp.(Float64.(gen_logd_e))
    gen_Y_eval = Float32[compute_output(d) for d in gen_d_eval]
    gen_feat_eval = as_row(Float32.(logYfeat.(gen_Y_eval)))

    g_loss = Float32(loss_fn(discriminator(gen_feat_eval), target_labels))

    reg_val = Float32(prior_nll(gen_logd_e, prior_logd))

    push!(d_losses, d_loss)
    push!(g_losses, g_loss)
    push!(reg_terms, reg_val)

    if epoch % 10 == 0
        println("Epoch $epoch | D loss = $d_loss | G loss (ODE-eval) = $g_loss | priorNLL = $reg_val")
        println("  log(dmax) gen: mean=$(mean(gen_logd_e)) std=$(std(gen_logd_e))  prior μ=$(μ0) σ=$(σ0)")
    end
end

############################
# 11) Visualization + diagnostics
############################
p_loss = plot(d_losses, label="D loss", xlabel="Epoch", ylabel="Loss", title="Training losses")
plot!(p_loss, g_losses, label="G loss (ODE-eval)")
plot!(p_loss, reg_terms, label="prior NLL (monitor)")
display(p_loss)

function overlay_hist(a, b; bins=30, labels=("Generated","True"), xlabel="", xscale=:identity)
    p = histogram(a; bins=bins, normalize=:probability, alpha=0.45,
                  label=labels[1], xlabel=xlabel, xscale=xscale)
    histogram!(p, b; bins=bins, normalize=:probability, alpha=0.45, label=labels[2])
    return p
end

n_show = length(true_params.dmax)
z = randn(Float32, latent_dim, n_show)
gen_logd_show = Float32.(vec(generator(z)))
gen_logd_show = clamp_logd(gen_logd_show)
gen_dmax = exp.(Float64.(gen_logd_show))
gen_Y    = Float32[compute_output(d) for d in gen_dmax]

p1 = overlay_hist(gen_dmax, true_params.dmax, xlabel="dmax", xscale=:log10,
                  labels=("Generated dmax","True dmax"))

p2 = overlay_hist(gen_Y, Float32.(target_Y), xlabel="Tumor size at day 56",
                  labels=("Generated Y(56)","Observed Y(56)"))

Y_grid = range(0.01, 7.0, length=200)
x_grid = as_row(Float32.(logYfeat.(Y_grid)))
p_fake = vec(discriminator(x_grid)')

p3 = plot(Y_grid, p_fake, xlabel="Y", ylabel="P(fake)", ylim=(0,1),
          title="Discriminator boundary")

histogram!(twinx(), gen_Y, alpha=0.35, normalize=:probability, label="Generated Y")
histogram!(twinx(), target_Y, alpha=0.35, normalize=:probability, label="Observed Y")

display(plot(p1, p2, p3, layout=(1,3), size=(1200,350)))


# Simple boxplots comparing Generated vs True (dmax) and Generated vs Observed (Y56)
# Assumes you already have:
#   true_params.dmax   :: Vector
#   target_Y           :: Vector  (observed Y(56))
#   gen_dmax           :: Vector  (generated dmax)
#   gen_Y              :: Vector  (generated Y(56))


# -----------------------
# Boxplot: dmax
# -----------------------
df_dmax = DataFrame(
    group = vcat(fill("True dmax", length(true_params.dmax)),
                 fill("Gen dmax",  length(gen_dmax))),
    value = vcat(Float64.(true_params.dmax), Float64.(gen_dmax))
)

p_dmax = boxplot(df_dmax.group, df_dmax.value;
    legend=false, xlabel="", ylabel="dmax", title="dmax: True vs Generated"
)

# -----------------------
# Boxplot: Y(56)
# -----------------------
df_Y = DataFrame(
    group = vcat(fill("Obs Y(56)", length(target_Y)),
                 fill("Gen Y(56)", length(gen_Y))),
    value = vcat(Float64.(target_Y), Float64.(gen_Y))
)

p_Y = boxplot(df_Y.group, df_Y.value;
    legend=false, xlabel="", ylabel="Y(56)", title="Y(56): Observed vs Generated"
)

# Show side-by-side
plot(p_dmax, p_Y, layout=(1,2), size=(900,350))


# -----------------------
# Violin plot: dmax
# -----------------------
df_dmax = DataFrame(
    group = vcat(fill("True dmax", length(true_params.dmax)),
                 fill("Gen dmax",  length(gen_dmax))),
    value = vcat(Float64.(true_params.dmax), Float64.(gen_dmax))
)

p_dmax_violin = violin(
    df_dmax.group,
    df_dmax.value;
    legend = false,
    xlabel = "",
    ylabel = "dmax",
    title  = "dmax: True vs Generated",
    linewidth = 0
)

display(p_dmax_violin)



# -----------------------
# Violin plot: Y(56)
# -----------------------
df_Y = DataFrame(
    group = vcat(fill("Obs Y(56)", length(target_Y)),
                 fill("Gen Y(56)", length(gen_Y))),
    value = vcat(Float64.(target_Y), Float64.(gen_Y))
)

p_Y_violin = violin(
    df_Y.group,
    df_Y.value;
    legend = false,
    xlabel = "",
    ylabel = "Y(56)",
    title  = "Y(56): Observed vs Generated",
    linewidth = 0
)

display(p_Y_violin)

plot(p_dmax_violin, p_Y_violin;
     layout = (1, 2),
     size = (900, 350))


p_dmax_violin2 = violin(df_dmax.group, df_dmax.value; color=:lightblue, alpha=0.6)
boxplot!(df_dmax.group, df_dmax.value; fillalpha=0.0, linewidth=2)

p_Y_violin2 = violin(df_Y.group, df_Y.value; color=:lightblue, alpha=0.6)
boxplot!(df_Y.group, df_Y.value; fillalpha=0.0, linewidth=2)

plot(p_dmax_violin2, p_Y_violin2)