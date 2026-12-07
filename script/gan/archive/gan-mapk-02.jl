############################################################
# GAN for PMx Modeling (MAPK QSP) — OPTION A (RECOMMENDED)
#
# Option A principles:
#   - Keep ComponentArrays for PARAMETERS (nice names, easy merging).
#   - Use plain VECTOR states + index-based RHS for AD stability.
#   - No surrogate model.
#   - Generator outputs θ (subset of parameters); gradients flow through ODE
#     via SciMLSensitivity adjoint.
#   - Does NOT modify mapk.jl.
#
# Expand later:
#   - Add parameter symbols to θ_names
#   - Add one override branch (or keep the loop + if/elseif)
#   - Update param_transform if any parameter can be negative/unbounded
############################################################

############################
# 0) Environment setup
############################
cd(@__DIR__)
using Pkg; Pkg.activate("../..")
using ProjectRoot

using Flux
using DifferentialEquations
using SciMLSensitivity
using Distributions
using Random
using Plots, StatsPlots
using CSV
using RData
using Tidier, TidierStrings
using ComponentArrays
using Parameters: @unpack
using Zygote

Random.seed!(123)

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
true_params  = synth_data[4]

target_Y = @pull(@filter(observations, time == 56.0), TUMOR)

keys_syn = Symbol.(synth_data[1][4])
vals_syn = exp.(values(synth_data[1][1]))
p_update = ComponentArray(NamedTuple{tuple(keys_syn...)}(vals_syn))
p_update = ComponentArray((; p_mean..., p_update...))
prob0    = remake(prob0; p=p_update)

############################
# 3) Small utilities
############################
logYfeat(y) = log(y) - 1.0
as_row(x::AbstractVector) = reshape(x, 1, :)

############################
# 4) θ subset (expandable later)
############################
# Parameters the GAN will generate (subset of model parameters)
θ_names = (:dmax,)  # later: (:dmax, :RTK1t, :umax, ...)

n_params   = length(θ_names)
latent_dim = 1

# baseline parameter container (named)
P0 = prob0.p

# Transform raw generator outputs -> parameter values
# Default exp() to keep positive. If you add signed params, branch here.
param_transform(name::Symbol, x::Real) = exp(x)

transform_theta(rawθ::AbstractVector{<:Real}) =
    [Float64(param_transform(θ_names[i], rawθ[i])) for i in eachindex(rawθ)]

θ0_from_baseline() = [Float64(getproperty(P0, nm)) for nm in θ_names]
θ0 = θ0_from_baseline()

############################
# 5) Build state indices (Symbol => Int)
############################
u_syms = Symbol.(keys(prob0.u0))
u_idx  = Dict(s => i for (i, s) in enumerate(u_syms))

const i_TD1         = u_idx[:TD1]
const i_CELLS       = u_idx[:CELLS]
const i_FB1         = u_idx[:FB1]
const i_FB2         = u_idx[:FB2]
const i_FB3         = u_idx[:FB3]
const i_FB4         = u_idx[:FB4]
const i_RTK1i_blood = u_idx[:RTK1i_blood]
const i_RAFi_gut    = u_idx[:RAFi_gut]
const i_RAFi_blood  = u_idx[:RAFi_blood]
const i_MEKi_gut    = u_idx[:MEKi_gut]
const i_MEKi_blood  = u_idx[:MEKi_blood]
const i_ERKi_gut    = u_idx[:ERKi_gut]
const i_ERKi_blood  = u_idx[:ERKi_blood]
const i_AKTi_gut    = u_idx[:AKTi_gut]
const i_AKTi_blood  = u_idx[:AKTi_blood]
const i_MEKi_V3     = u_idx[:MEKi_V3]
const i_RTK1i_gut   = u_idx[:RTK1i_gut]

############################
# 6) Wrapper RHS (vector state + index writes) — AD SAFE
############################
function mapkQSP_theta!(du, u, θ, t)
    # ---- states via indices (works for Vector + Zygote.Buffer) ----
    TD1         = u[i_TD1]
    CELLS       = u[i_CELLS]
    FB1         = u[i_FB1]
    FB2         = u[i_FB2]
    FB3         = u[i_FB3]
    FB4         = u[i_FB4]
    RTK1i_blood = u[i_RTK1i_blood]
    RAFi_gut    = u[i_RAFi_gut]
    RAFi_blood  = u[i_RAFi_blood]
    MEKi_gut    = u[i_MEKi_gut]
    MEKi_blood  = u[i_MEKi_blood]
    ERKi_gut    = u[i_ERKi_gut]
    ERKi_blood  = u[i_ERKi_blood]
    AKTi_gut    = u[i_AKTi_gut]
    AKTi_blood  = u[i_AKTi_blood]
    MEKi_V3     = u[i_MEKi_V3]
    RTK1i_gut   = u[i_RTK1i_gut]

    # ---- params from baseline P0 (ComponentArray) ----
    @unpack RASb, RASt, k1, tau1, k3, tau3, MEKt, MEKb, k2, tau2, ERKb, ERKt, k4, kFB1,
            tauFB1, tau4, S6b, S6t, k6, tau6, k5, tau5, Vmax, dmax, kg, taug, umax, wOR,
            AKTb, AKTt, k8, tau8, PI3Kb, PI3Kt, k7, tau7, ki1, taui1, ki2, taui2, kFB2,
            tauFB2, kFB3, ki4, tauFB3, taui4, BRAFb, BRAFt, CRAFb, CRAFt, ki3, taui3, G13,
            G23, RTK2b, RTK2t, ki5, taui5, G14, RTK1b, RTK1t, kFB4, tauFB4, G24, F1, V1, ka1,
            ke1, p1, G33, G34, RTK3b, F2, V2, ka2, ke2, F3, V3, ka3, ke3, p2, p3, F4, V4, ka4,
            ke4, p4, wRAS, RTK3t, F5, V5, ka5, ke5, p5, r4, r2, r3, r1, q2, V3b, r5, Gdusp,
            Gspry = P0

    # ---- override selected params from θ ----
    @inbounds for i in 1:length(θ_names)
        nm  = θ_names[i]
        val = θ[i]
        if nm === :dmax
            dmax = val
        elseif nm === :RTK1t
            RTK1t = val
        elseif nm === :umax
            umax = val
        elseif nm === :kg
            kg = val
        elseif nm === :taug
            taug = val
        else
            error("Unsupported θ parameter: $nm. Add an override branch.")
        end
    end

    # ---- rules (copied from your model) ----
    RTK1i_C = RTK1i_blood / V1
    RAFi_C  = RAFi_blood / V2
    MEKi_C  = MEKi_blood / V3
    ERKi_C  = ERKi_blood / V4
    AKTi_C  = AKTi_blood / V5
    RTK1i   = p1 * RTK1i_C
    RAFi    = p2 * RAFi_C
    MEKi    = p3 * MEKi_C
    ERKi    = p4 * ERKi_C
    AKTi    = p5 * AKTi_C
    RTK1    = (RTK1b + (RTK1t - RTK1b) * (1 - G13 * HillEQ(FB3, kFB3, tauFB3)) * (1 - G14 * HillEQ(FB4, kFB4, tauFB4))) * (1 - HillEQ(RTK1i, ki1, taui1))
    RTK2    = RTK2b + (RTK2t - RTK2b) * (1 - G23 * HillEQ(FB3, kFB3, tauFB3)) * (1 - G24 * HillEQ(FB4, kFB4, tauFB4))
    RTK3    = RTK3b + (RTK3t - RTK3b) * (1 - G33 * HillEQ(FB3, kFB3, tauFB3)) * (1 - G34 * HillEQ(FB4, kFB4, tauFB4))
    RAS     = (RASb + (RASt - RASb) * HillEQ(RTK1 + RTK2, k1, tau1)) * (1 - Gspry * HillEQ(FB2, kFB2, tauFB2))
    BRAF    = (BRAFb + (BRAFt - BRAFb) * HillEQ(RAS, k2, tau2)) * (1 - HillEQ(RAFi, ki2, taui2))
    CRAF    = CRAFb + (CRAFt - CRAFb) * HillEQ(RAS, k5, tau5)
    MEK     = (MEKb + (MEKt - MEKb) * HillEQ(BRAF + CRAF, k3, tau3)) * (1 - HillEQ(MEKi, ki3, taui3))
    ERK     = (ERKb + (ERKt - ERKb) * HillEQ(MEK, k4, tau4)) * (1 - Gdusp * HillEQ(FB1, kFB1, tauFB1)) * (1 - HillEQ(ERKi, ki4, taui4))
    PI3K    = PI3Kb + (PI3Kt - PI3Kb) * HillEQ(RTK3 + wRAS * RAS, k7, tau7)
    AKT     = (AKTb + (AKTt - AKTb) * HillEQ(PI3K, k8, tau8)) * (1 - HillEQ(AKTi, ki5, taui5))
    S6      = S6b + (S6t - S6b) * HillEQ(wOR * ERK + (1 - wOR) * AKT, k6, tau6)

    # ---- rxns ----
    fb1        = r1 * (ERK - FB1)
    fb2        = r2 * (ERK - FB2)
    fb3        = r3 * (ERK - FB3)
    TD         = r5 * (S6 - TD1)
    cell       = (umax * HillEQ(TD1, kg, taug) - dmax) * CELLS * (1 - CELLS / Vmax)
    fb4        = r4 * (AKT - FB4)
    PK1a_RAFi  = ka2 * F2 * RAFi_gut
    PK1a_MEKi  = ka3 * F3 * MEKi_gut
    PK1a_ERKi  = ka4 * F4 * ERKi_gut
    PK1a_AKTi  = ka5 * F5 * AKTi_gut
    PK2_RTK1i  = ke1 * RTK1i_blood
    PK2_RAFi   = ke2 * RAFi_blood
    PK2_MEKi   = ke3 * MEKi_blood
    PK2_ERKi   = ke4 * ERKi_blood
    PK2_AKTi   = ke5 * AKTi_blood
    PK3_MEKi   = q2 / V3 * MEKi_blood - q2 / V3b * MEKi_V3
    PK1a_RTK1i = ka1 * F1 * RTK1i_gut
    PK1b_RTK1i = ka1 * (1 - F1) * RTK1i_gut
    PK1b_RAFi  = ka2 * (1 - F2) * RAFi_gut
    PK1b_MEKi  = ka3 * (1 - F3) * MEKi_gut
    PK1b_ERKi  = ka4 * (1 - F4) * ERKi_gut
    PK1b_AKTi  = ka5 * (1 - F5) * AKTi_gut

    # ---- ODE writes via indices (AD SAFE) ----
    du[i_AKTi_blood]  =   PK1a_AKTi - PK2_AKTi
    du[i_AKTi_gut]    = - PK1a_AKTi - PK1b_AKTi
    du[i_CELLS]       =   cell
    du[i_ERKi_blood]  =   PK1a_ERKi - PK2_ERKi
    du[i_ERKi_gut]    = - PK1a_ERKi - PK1b_ERKi
    du[i_FB1]         =   fb1
    du[i_FB2]         =   fb2
    du[i_FB3]         =   fb3
    du[i_FB4]         =   fb4
    du[i_MEKi_blood]  =   PK1a_MEKi - PK2_MEKi - PK3_MEKi
    du[i_MEKi_gut]    = - PK1a_MEKi - PK1b_MEKi
    du[i_MEKi_V3]     =   PK3_MEKi
    du[i_RAFi_blood]  =   PK1a_RAFi - PK2_RAFi
    du[i_RAFi_gut]    = - PK1a_RAFi - PK1b_RAFi
    du[i_RTK1i_blood] =   PK1a_RTK1i - PK2_RTK1i
    du[i_RTK1i_gut]   = - PK1a_RTK1i - PK1b_RTK1i
    du[i_TD1]         =   TD

    return nothing
end

# Build θ-problem with VECTOR initial conditions (important for adjoints)
u0_vec = Array(prob0.u0)
probθ  = ODEProblem(mapkQSP_theta!, u0_vec, prob0.tspan, θ0)

############################
# 7) Mechanistic output function (forward vs differentiable)
############################
function compute_output(θ; differentiable::Bool=false)
    prob_ = remake(probθ; p=Float64.(θ))

    if differentiable
        sensealg = InterpolatingAdjoint(autojacvec=ZygoteVJP())
        sol = solve(prob_, Tsit5();
                    saveat=56.0,
                    abstol=1e-8, reltol=1e-8,
                    sensealg=sensealg)
        return sol[end][i_CELLS]
    else
        sol = solve(prob_, Tsit5();
                    saveat=56.0,
                    abstol=1e-8, reltol=1e-8)
        return sol[end][i_CELLS]
    end
end

############################
# 8) GAN (G + D)
############################
generator = Chain(
    Dense(latent_dim, 4, leakyrelu),
    Dense(4, 8, leakyrelu),
    Dense(8, n_params)   # raw outputs -> transform_theta(...)
)

discriminator = Chain(
    Dense(1, 4, leakyrelu),
    Dense(4, 8, leakyrelu),
    Dense(8, 4, leakyrelu),
    Dense(4, 1, sigmoid) # P(fake)
)

############################
# 9) Training setup
############################
loss_fn(pred, labels) = Flux.binarycrossentropy(pred, labels)

d_optimizer = ADAM(5e-4, (0.5, 0.999))
g_optimizer = ADAM(1e-3, (0.5, 0.999))

d_opt_state = Flux.setup(d_optimizer, discriminator)
g_opt_state = Flux.setup(g_optimizer, generator)

# Initialize generator near baseline (assumes exp-transform => raw ≈ log(θ0))
generator[end].bias .= Float32.(log.(θ0))

############################
# 10) Optional discriminator pretraining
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
# 11) GAN training loop (NO SURROGATE)
############################
batch_size  = 32
epochs      = 100
label_noise = 0.05f0

d_losses = Float32[]
g_losses = Float32[]

for epoch in 1:epochs

    # -----------------------
    # (A) Discriminator update (forward ODE, NO gradients)
    # -----------------------
    idx = rand(1:length(target_Y), batch_size)
    real_Y = Float32.(target_Y[idx])

    z = randn(Float32, latent_dim, batch_size)
    raw = generator(z)  # (n_params, batch)

    fake_Y = Zygote.ignore() do
        [
            compute_output(transform_theta(Float64.(vec(raw[:, j]))); differentiable=false)
            for j in 1:batch_size
        ]
    end

    fake_feat = Float32.(logYfeat.(fake_Y))
    real_feat = Float32.(logYfeat.(real_Y))

    X = as_row(vcat(fake_feat, real_feat))
    y = as_row(vcat(ones(Float32, batch_size), zeros(Float32, batch_size)))
    y .+= label_noise .* rand(Float32, size(y))

    gradsD = Flux.gradient(discriminator) do Dm
        loss_fn(Dm(X), y)
    end
    Flux.update!(d_opt_state, discriminator, gradsD[1])

    d_loss = Float32(loss_fn(discriminator(X), y))

    # -----------------------
    # (B) Generator update (ODE WITH gradients via adjoint)
    # -----------------------
    z = randn(Float32, latent_dim, batch_size)
    target_labels = zeros(Float32, 1, batch_size)

    gradsG = Flux.gradient(generator) do Gm
        rawg = Gm(z)  # (n_params, batch)

        gen_Y = [
            compute_output(transform_theta(Float64.(vec(rawg[:, j]))); differentiable=true)
            for j in 1:batch_size
        ]

        gen_feat = as_row(Float32.(logYfeat.(gen_Y)))
        loss_fn(discriminator(gen_feat), target_labels)
    end
    Flux.update!(g_opt_state, generator, gradsG[1])

    # Monitor G loss (forward only)
    g_loss = Float32(Zygote.ignore() do
        z_eval = randn(Float32, latent_dim, batch_size)
        raw_eval = generator(z_eval)
        ys = [
            compute_output(transform_theta(Float64.(vec(raw_eval[:, j]))); differentiable=false)
            for j in 1:batch_size
        ]
        feat = as_row(Float32.(logYfeat.(ys)))
        loss_fn(discriminator(feat), target_labels)
    end)

    push!(d_losses, d_loss)
    push!(g_losses, g_loss)

    if epoch % 10 == 0
        println("Epoch $epoch | D loss = $d_loss | G loss = $g_loss")
    end
end

############################
# 12) Diagnostics / plots
############################
p_loss = plot(d_losses, label="D loss", xlabel="Epoch", ylabel="Loss", title="Training losses")
plot!(p_loss, g_losses, label="G loss")
display(p_loss)

function overlay_hist(a, b; bins=30, labels=("Generated","True"), xlabel="", xscale=:identity)
    p = histogram(a; bins=bins, normalize=:probability, alpha=0.45,
                  label=labels[1], xlabel=xlabel, xscale=xscale)
    histogram!(p, b; bins=bins, normalize=:probability, alpha=0.45, label=labels[2])
    return p
end

getθ_index(sym::Symbol) = findfirst(==(sym), θ_names)

n_show = length(true_params.dmax)
z = randn(Float32, latent_dim, n_show)
raw_show = generator(z)

θ_samples = [
    transform_theta(Float64.(vec(raw_show[:, j])))
    for j in 1:n_show
]

# Plot dmax distribution if included
i_dmax = getθ_index(:dmax)
if i_dmax !== nothing
    gen_dmax = [θ_samples[j][i_dmax] for j in 1:n_show]
    p1 = overlay_hist(gen_dmax, true_params.dmax, xlabel="dmax", xscale=:log10,
                      labels=("Generated dmax","True dmax"))
    display(p1)
end

# Tumor endpoint distribution
gen_Y = Float32[
    Zygote.ignore() do
        compute_output(θ_samples[j]; differentiable=false)
    end
    for j in 1:n_show
]
p2 = overlay_hist(gen_Y, Float32.(target_Y), xlabel="Tumor size at day 56",
                  labels=("Generated Y(56)","Observed Y(56)"))
display(p2)

# Discriminator boundary
Y_grid = range(0.01, 7.0, length=200)
x_grid = as_row(Float32.(logYfeat.(Y_grid)))
p_fake = vec(discriminator(x_grid)')

p3 = plot(Y_grid, p_fake, xlabel="Y", ylabel="P(fake)", ylim=(0,1),
          title="Discriminator boundary")
histogram!(twinx(), gen_Y, alpha=0.35, normalize=:probability, label="Generated Y")
histogram!(twinx(), target_Y, alpha=0.35, normalize=:probability, label="Observed Y")
display(p3)
