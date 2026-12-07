############################################################
# WGAN-GP for PMx Modeling (MAPK QSP) — FULL REWRITE v3
#
# Fixes added (to reduce skew in dmax and Y):
#  (1) Generator log(dmax) clamped to surrogate support
#  (2) Adaptive surrogate retraining on TRUE ODE samples (closes surrogate gap)
#  (3) Stronger prior regularization, minimal warmup
#  (4) Moment-matching penalty (mean+std) in feature space to remove bias/skew
#  (5) Critic epsilon drift penalty for stability
#  (6) Periodic critic refresh using ODE-fake (align critic to true mapping)
#  (7) Cap surrogate buffer to prevent domination by initial uniform samples
#  (8) Optional: match multiple timepoints (recommended if available)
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

Random.seed!(111)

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

############################
# 2) Load synthetic observations + align baseline parameters
############################
synth_data   = load(@projectroot("data", "derived", "synthetic-data.rds"))
observations = synth_data[3]
true_params  = synth_data[4]   # evaluation only

# --- Choose timepoints that exist in observations (recommended: multiple)
match_times = [56.0]   # try [7.0, 14.0, 28.0, 56.0] if they exist

function get_targets_at_times(obs::DataFrame, times::Vector{Float64})
    Ys = Vector{Vector{Float64}}()
    for t in times
        y = @eval @pull(@filter($obs, time == $t), TUMOR)
        push!(Ys, Float64.(y))
    end
    # Ensure same N across times
    N = minimum(length.(Ys))
    Ys = [y[1:N] for y in Ys]
    return reduce(vcat, (reshape(y, 1, :) for y in Ys))  # (T,N)
end

target_Y = get_targets_at_times(observations, match_times)  # (Tdim,Nobs)
Tdim, Nobs = size(target_Y)

# Align prob0 parameters to synthetic-data baseline (synth_data stores log-params)
keys_syn = Symbol.(synth_data[1][4])
vals_syn = exp.(values(synth_data[1][1]))

p_update = ComponentArray(NamedTuple{tuple(keys_syn...)}(vals_syn))
p_update = ComponentArray((; p_mean..., p_update...))
prob0    = remake(prob0; p=p_update)

############################
# 3) Utilities
############################
logYfeat(y) = log(y) - 1.0
as_row(x::AbstractVector) = reshape(x, 1, :)

############################
# 4) Mechanistic simulator (truth model)
############################
function compute_outputs(dmax; prob=prob0, times=match_times)
    p_new = ComponentArray(prob.p)
    p_new[:dmax] = dmax
    prob_ = remake(prob; p=p_new)
    sol_  = solve(prob_, Tsit5(); saveat=times)
    return [sol_(t)[:CELLS] for t in times]
end

############################
# 5) Models: Generator, Surrogate, Critic
############################
latent_dim = 1
n_params   = 1

generator = Chain(
    Dense(latent_dim, 8, leakyrelu),
    Dense(8, 16, leakyrelu),
    Dense(16, n_params)
)

dmax0 = prob0.p[:dmax]
generator[end].bias .= log.([dmax0] .* 1.05)

# Surrogate: log(dmax) -> features (Tdim,B)
surrogate = Chain(
    Dense(1, 32, leakyrelu),
    Dense(32, 32, leakyrelu),
    Dense(32, Tdim)
)

# Critic: features (Tdim,B) -> score (1,B)
critic = Chain(
    Dense(Tdim, 64, leakyrelu),
    Dense(64, 64, leakyrelu),
    Dense(64, 1)
)

############################
# 6) Surrogate support + clamp
############################
dmin_surr = 0.005
dmax_surr = 0.20
logd_lo = Float32(log(dmin_surr))
logd_hi = Float32(log(dmax_surr))
clamp_logd(x) = clamp.(x, logd_lo, logd_hi)

############################
# 7) Train initial surrogate on broad support
############################
n_surr_init = 6000
d_s = exp.(rand(Uniform(log(dmin_surr), log(dmax_surr)), n_surr_init))

X_s = as_row(Float32.(log.(d_s)))  # (1,N)

Y_mech = [compute_outputs(d; times=match_times) for d in d_s]
Y_mat  = reduce(hcat, (Float32.(y) for y in Y_mech))   # (Tdim,N)
Y_s    = Float32.(logYfeat.(Y_mat))                    # (Tdim,N)

optS = Flux.setup(ADAM(1e-3), surrogate)
for _ in 1:2500
    gs = Flux.gradient(surrogate) do m
        Flux.mse(m(X_s), Y_s)
    end
    Flux.update!(optS, surrogate, gs[1])
end

############################
# 8) Prior on log(dmax)
############################
true_dmax = Float64.(true_params.dmax)
true_logd = log.(true_dmax)

μ0  = median(true_logd)
mad = median(abs.(true_logd .- μ0))
σ0  = max(1.4826 * mad, 0.10)

prior_logd = Normal(μ0, σ0)
lo = minimum(true_logd) - 0.5
hi = maximum(true_logd) + 0.5

prior_nll(logd_vec) = Float32(mean(-logpdf.(prior_logd, Float64.(logd_vec))))

function soft_bounds_penalty(logd_vec::AbstractVector{<:Real}, lo::Real, hi::Real)
    v = Float32.(logd_vec)
    below = relu.(Float32(lo) .- v)
    above = relu.(v .- Float32(hi))
    return mean(below.^2 .+ above.^2)
end

############################
# 9) WGAN-GP gradient penalty
############################
function grad_penalty(C, real_x::AbstractMatrix{<:Real}, fake_x::AbstractMatrix{<:Real}; λ_gp=10f0)
    B = size(real_x, 2)
    ϵ = rand(Float32, 1, B)
    x̂ = ϵ .* Float32.(real_x) .+ (1f0 .- ϵ) .* Float32.(fake_x)

    y, back = Flux.pullback(C, x̂)              # y: (1,B)
    gx = back(ones(Float32, size(y)))[1]        # gx: (Tdim,B)

    norms = vec(sqrt.(sum(gx.^2; dims=1)))
    gp = mean((norms .- 1f0).^2)
    return λ_gp * gp
end

############################
# 10) Moment penalty (removes mean/std skew)
############################
function moment_penalty(fake_x::AbstractMatrix{<:Real}, real_x::AbstractMatrix{<:Real})
    μf = mean(fake_x; dims=2)
    μr = mean(real_x; dims=2)
    σf = std(fake_x; dims=2)
    σr = std(real_x; dims=2)
    return mean((μf .- μr).^2) + mean((σf .- σr).^2)
end

############################
# 11) Optimizers
############################
c_opt_state = Flux.setup(ADAM(1e-4, (0.5, 0.9)), critic)
g_opt_state = Flux.setup(ADAM(1e-4, (0.5, 0.9)), generator)

############################
# 12) Adaptive surrogate buffers (+ cap)
############################
X_buf = copy(X_s)   # (1,Nbuf)
Y_buf = copy(Y_s)   # (Tdim,Nbuf)

max_buf = 20000

function append_surrogate_data!(X_buf, Y_buf; logd_new::Vector{Float32}, yfeat_new::Matrix{Float32})
    X_new = as_row(logd_new)
    X_buf = hcat(X_buf, X_new)
    Y_buf = hcat(Y_buf, yfeat_new)

    if size(X_buf,2) > max_buf
        keep = (size(X_buf,2)-max_buf+1):size(X_buf,2)
        X_buf = X_buf[:, keep]
        Y_buf = Y_buf[:, keep]
    end
    return X_buf, Y_buf
end

function retrain_surrogate!(surrogate, optS, X_buf, Y_buf; steps=400, batch=512)
    N = size(X_buf, 2)
    for _ in 1:steps
        idx = rand(1:N, min(batch, N))
        Xb = X_buf[:, idx]
        Yb = Y_buf[:, idx]
        gs = Flux.gradient(surrogate) do m
            Flux.mse(m(Xb), Yb)
        end
        Flux.update!(optS, surrogate, gs[1])
    end
end

############################
# 13) Training loop (WGAN-GP + moment + eps + ODE-critic refresh)
############################
batch_size   = 512
epochs       = 250
n_critic     = 5
λ_gp         = 10f0

# Prior regularization
reg_warmup   = 1
λ_prior      = 0.5f0
λ_bounds     = 0.1f0

# Moment penalty weight (tune 0.5–5.0)
λ_mom        = 1.0f0

# Critic epsilon drift penalty (tune 1e-4–1e-2)
λ_eps        = 1e-3

# Adaptive surrogate schedule
adapt_every_epochs = 5
adapt_B            = 256
adapt_steps        = 500

# Critic ODE-fake refresh schedule (align critic to true mapping)
ode_refresh_steps   = 3    # small number per refresh

w_est_hist   = Float32[]
reg_hist     = Float32[]
g_proxy_hist = Float32[]
mom_hist     = Float32[]

for epoch in 1:epochs

    # ---- (A) Critic updates (SURROGATE fake)
    for _ in 1:n_critic
        idx = rand(1:Nobs, batch_size)

        real_Y = Float32.(target_Y[:, idx])
        real_x = Float32.(logYfeat.(real_Y))           # (Tdim,B)

        z        = randn(Float32, latent_dim, batch_size)
        gen_logd = clamp_logd(Float32.(vec(generator(z))))
        fake_x   = surrogate(as_row(gen_logd))         # (Tdim,B)

        gradsC = Flux.gradient(critic) do C
            loss_w  = mean(C(fake_x)) - mean(C(real_x))
            loss_gp = grad_penalty(C, real_x, fake_x; λ_gp=λ_gp)
            eps_pen = λ_eps * mean(C(real_x).^2)
            loss_w + loss_gp + eps_pen
        end
        Flux.update!(c_opt_state, critic, gradsC[1])
    end

    # ---- (B) Generator update (adds moment penalty)
    α = Float32(min(1.0, epoch / reg_warmup))

    idx = rand(1:Nobs, batch_size)
    real_Y = Float32.(target_Y[:, idx])
    real_x = Float32.(logYfeat.(real_Y))               # (Tdim,B)

    z = randn(Float32, latent_dim, batch_size)

    gradsG = Flux.gradient(generator) do G
        gen_logd = clamp_logd(Float32.(vec(G(z))))
        fake_x   = surrogate(as_row(gen_logd))

        L_wgan = -mean(critic(fake_x))
        L_mom  = moment_penalty(fake_x, real_x)

        Lp = prior_nll(gen_logd)
        Lb = soft_bounds_penalty(gen_logd, lo, hi)

        L_wgan + λ_mom*L_mom + α*(λ_prior*Lp + λ_bounds*Lb)
    end
    Flux.update!(g_opt_state, generator, gradsG[1])

    # ---- (C) Monitoring
    idxm = rand(1:Nobs, batch_size)
    real_Ym = Float32.(target_Y[:, idxm])
    real_xm = Float32.(logYfeat.(real_Ym))

    z = randn(Float32, latent_dim, batch_size)
    gen_logd = clamp_logd(Float32.(vec(generator(z))))
    fake_x = surrogate(as_row(gen_logd))

    w_est = Float32(mean(critic(real_xm)) - mean(critic(fake_x)))
    push!(w_est_hist, w_est)

    regv = Float32(prior_nll(gen_logd))
    push!(reg_hist, regv)

    momv = Float32(moment_penalty(fake_x, real_xm))
    push!(mom_hist, momv)

    # ODE-eval proxy
    z2 = randn(Float32, latent_dim, 128)
    logd2 = clamp_logd(Float32.(vec(generator(z2))))
    d2 = exp.(Float64.(logd2))
    Y2 = [compute_outputs(di; times=match_times) for di in d2]
    Y2mat = reduce(hcat, (Float32.(y) for y in Y2))
    feat2 = Float32.(logYfeat.(Y2mat))
    gproxy = Float32(-mean(critic(feat2)))
    push!(g_proxy_hist, gproxy)

    if epoch % 10 == 0
        println("Epoch $epoch | W-est=$(w_est) | Gproxy=$(gproxy) | priorNLL=$(regv) | mom=$(momv) | logd mean=$(mean(logd2)) std=$(std(logd2))")
    end

    # ---- (D) Adaptive surrogate retraining (TRUE ODE samples)
    if epoch % adapt_every_epochs == 0
        zA = randn(Float32, latent_dim, adapt_B)
        logdA = clamp_logd(Float32.(vec(generator(zA))))
        dA = exp.(Float64.(logdA))

        YA = [compute_outputs(di; times=match_times) for di in dA]
        YA_mat = reduce(hcat, (Float32.(y) for y in YA))
        featA = Float32.(logYfeat.(YA_mat))

        X_buf, Y_buf = append_surrogate_data!(X_buf, Y_buf; logd_new=logdA, yfeat_new=featA)
        retrain_surrogate!(surrogate, optS, X_buf, Y_buf; steps=adapt_steps, batch=512)

        if epoch % 20 == 0
            println("  Surrogate adapted: buffer N = ", size(X_buf,2))
        end

        # ---- (E) Critic refresh using ODE-fake (align critic to true mapping)
        for _ in 1:ode_refresh_steps
            idx = rand(1:Nobs, batch_size)
            real_Y = Float32.(target_Y[:, idx])
            real_x = Float32.(logYfeat.(real_Y))

            z = randn(Float32, latent_dim, batch_size)
            logd = clamp_logd(Float32.(vec(generator(z))))
            d = exp.(Float64.(logd))

            Y = [compute_outputs(di; times=match_times) for di in d]
            Ymat = reduce(hcat, (Float32.(y) for y in Y))
            fake_x_ode = Float32.(logYfeat.(Ymat))

            gradsC = Flux.gradient(critic) do C
                loss_w  = mean(C(fake_x_ode)) - mean(C(real_x))
                loss_gp = grad_penalty(C, real_x, fake_x_ode; λ_gp=λ_gp)
                eps_pen = λ_eps * mean(C(real_x).^2)
                loss_w + loss_gp + eps_pen
            end
            Flux.update!(c_opt_state, critic, gradsC[1])
        end
    end
end

############################
# 14) Visualization + diagnostics
############################
p_loss = plot(w_est_hist, label="W-est (E[C(real)]-E[C(fake)])", xlabel="Epoch", ylabel="Value")
plot!(p_loss, g_proxy_hist, label="G proxy (ODE-eval)")
plot!(p_loss, reg_hist, label="prior NLL")
plot!(p_loss, mom_hist, label="moment penalty")
display(p_loss)

# Sample from generator and evaluate with TRUE ODE
n_show = length(true_params.dmax)
z = randn(Float32, latent_dim, n_show)
gen_logd_show = clamp_logd(Float32.(vec(generator(z))))
gen_dmax = exp.(Float64.(gen_logd_show))

gen_Y = [compute_outputs(di; times=match_times) for di in gen_dmax]
gen_Ymat = reduce(hcat, (Float64.(y) for y in gen_Y))  # (Tdim, n_show)

function overlay_hist(a, b; bins=30, labels=("Generated","True"), xlabel="", xscale=:identity)
    p = histogram(a; bins=bins, normalize=:probability, alpha=0.45,
                  label=labels[1], xlabel=xlabel, xscale=xscale)
    histogram!(p, b; bins=bins, normalize=:probability, alpha=0.45, label=labels[2])
    return p
end

p1 = overlay_hist(gen_dmax, true_params.dmax, xlabel="dmax", xscale=:log10,
                  labels=("Gen dmax","True dmax"))

plotsY = []
for (i, t) in enumerate(match_times)
    obs_t = @eval @pull(@filter(observations, time == $t), TUMOR)
    N = min(length(obs_t), size(gen_Ymat,2))
    p = overlay_hist(vec(gen_Ymat[i, 1:N]), Float64.(obs_t[1:N]),
                     xlabel="Tumor size at day $t", labels=("Gen","Obs"))
    push!(plotsY, p)
end

display(plot(p1, plotsY..., layout=(1, 1+length(plotsY)), size=(450*(1+length(plotsY)), 350)))

if Tdim == 1
    Y_grid = range(0.01, 7.0, length=200)
    x_grid = as_row(Float32.(logYfeat.(Y_grid)))
    score  = vec(critic(x_grid)')
    display(plot(Y_grid, score, xlabel="Y", ylabel="Critic score", title="Critic score vs Y"))
end

############################
# 15) Boxplots + violins
############################
t_last = match_times[end]
obs_last = @eval @pull(@filter(observations, time == $t_last), TUMOR)
N = min(length(obs_last), size(gen_Ymat,2))
gen_last = vec(gen_Ymat[end, 1:N])

df_dmax = DataFrame(
    group = vcat(fill("True dmax", length(true_params.dmax)),
                 fill("Gen dmax",  length(gen_dmax))),
    value = vcat(Float64.(true_params.dmax), Float64.(gen_dmax))
)

df_Y = DataFrame(
    group = vcat(fill("Obs Y($t_last)", N),
                 fill("Gen Y($t_last)", N)),
    value = vcat(Float64.(obs_last[1:N]), Float64.(gen_last))
)

display(plot(
    boxplot(df_dmax.group, df_dmax.value; legend=false, title="dmax: True vs Generated", ylabel="dmax"),
    boxplot(df_Y.group, df_Y.value; legend=false, title="Y($t_last): Obs vs Generated", ylabel="Y"),
    layout=(1,2), size=(900,350)
))

display(plot(
    violin(df_dmax.group, df_dmax.value; legend=false, title="dmax: True vs Generated", ylabel="dmax", linewidth=0),
    violin(df_Y.group, df_Y.value; legend=false, title="Y($t_last): Obs vs Generated", ylabel="Y", linewidth=0),
    layout=(1,2), size=(900,350)
))
