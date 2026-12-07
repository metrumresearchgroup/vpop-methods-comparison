# The Allen Virtual Population method (Allen, Rieger, Musante 2016,
# CPT:PSP 5:140-146). Generic over any model: everything here works in
# theta-space (parameters) and output-space (whatever `simulate` returns).
# Nothing here knows about ODEs, dosing, trials, or arms. The caller builds
# `simulate(theta) -> output vector` and supplies observed data in the same
# units and order as that output. box_and_target fits the box and target
# from that data.
#
# Three pieces:
#   0. box_and_target -- fit the box [lo, hi] and target (mu, Sigma) from
#      observed data. The other two pieces need them.
#   1. plausible_population -- anneal many random restarts until each lands
#      inside the box in output space (a "plausible patient").
#   2. select_vpop -- weight each plausible patient by target-density /
#      pool-density, then tune a single global scale so the selected subset
#      matches the target distribution as closely as possible.

using Random, Statistics, LinearAlgebra, Distributions
using SpecialFunctions: gamma

## ---------------------------------------------------------------------------
# Stage 0: box and target from data.
#
# plausible_population needs a box. inclusion_prob needs a target. Both are
# data statistics (mean/sd, mean/covariance), so this needs only `groups`:
# a list of observation matrices, each n_i x d_i, with columns in the same
# order as `simulate`'s output for that group. A "group" is any set of
# observations known to be independent of the others, e.g. one per
# treatment arm in a parallel-group trial. There, no subject is observed in
# more than one arm, so there is no data to estimate cross-arm correlation
# from. The box and target for the FULL (concatenated) output vector are the
# per-group box/target concatenated, with cross-group covariance set to 0.
#
# The box is mean +/- nsd*sd per column, not sample min/max. That is the
# construction the reference implementation states it used for its output
# ranges (Input_Ranges.m: "mean +/- 3*sigma (from the experimental data)").
# Unlike min/max, it does not collapse at small n. With 10 subjects, the
# min/max box covered only ~50% of the true output range in this project's
# sparse scenario and truncated the plausible pool. Mean +/- 3sd covered
# ~95%. At n=1000 the two agree (E[max of 1000 normals] ~ 3.2sd).
function box_and_target(groups; nsd=3.0)
    mu = vcat([vec(mean(g, dims=1)) for g in groups]...)
    sd = vcat([vec(std(g, dims=1)) for g in groups]...)
    lo = mu .- nsd .* sd
    hi = mu .+ nsd .* sd
    Sigma = zeros(length(mu), length(mu))
    k = 0
    for g in groups
        d = size(g, 2)
        Sigma[(k+1):(k+d), (k+1):(k+d)] = cov(g)
        k += d
    end
    (lo=lo, hi=hi, target=(mu=mu, Sigma=Sigma))
end

## ---------------------------------------------------------------------------
# Stage 1: plausible population.
#
# Instead of sum-of-squared-error to a point target, Allen anneals a box cost
#   g(p) = sum_i max[ (M_i(p)-c_i)^2 - h_i^2, 0 ] / c_i^2
# where c_i, h_i are the box midpoint and half-width. Any M_i(p) inside
# [lo_i,hi_i] contributes zero, so the minimizer is a whole plateau (paper
# Figure 2), not a point. Annealing lands somewhere on it in a handful of
# evaluations.
function box_cost(M, lo, hi)
    any(isnan, M) && return 1e256   # simulate() failed for this theta
    s = 0.0
    for i in eachindex(M)
        c, h = (lo[i] + hi[i]) / 2, (hi[i] - lo[i]) / 2
        t = (M[i] - c)^2 - h^2   # > 0 iff M[i] is outside [lo[i], hi[i]]
        t > 0 && (s += t / max(c^2, 1e-12))
    end
    s   # 0 exactly when every M[i] is inside its box
end

# One restart = one attempt to land anywhere on box_cost's plateau, starting
# from a random theta in [theta_lo, theta_hi].
function anneal_restart(
    rng,
    simulate,
    lo,
    hi,
    theta_lo,
    theta_hi;
    max_iter=400,
    tol=1e-4,
    t0=0.5,
)
    w = theta_hi .- theta_lo
    n = length(theta_lo)
    th = theta_lo .+ w .* rand(rng, n)
    M = simulate(th)
    c = box_cost(M, lo, hi)
    nev = 1
    bth, bM, bc = copy(th), copy(M), c   # best (theta, M, cost) seen so far

    for k = 1:max_iter
        bc <= tol && break   # already on the plateau
        T = t0 / log(k + 1)   # Boltzmann schedule: cools as k grows
        cd = th .+ sqrt(T) .* w .* 0.25 .* randn(rng, n)
        cd = @. clamp(
            ifelse(
                cd < theta_lo,
                2theta_lo - cd,
                ifelse(cd > theta_hi, 2theta_hi - cd, cd),
            ),
            theta_lo,
            theta_hi,
        )   # reflect steps that overshoot a bound back inside

        Mc = simulate(cd)
        cc = box_cost(Mc, lo, hi)
        nev += 1
        # Standard SA acceptance: always accept a downhill move. Accept an
        # uphill move with a probability that shrinks as T cools.
        if cc <= c || rand(rng) < exp(-(cc - c) / max(T, 1e-12))
            th, M, c = cd, Mc, cc
            cc < bc && ((bth, bM, bc) = (copy(cd), copy(Mc), cc))
        end
    end
    bth, bM, bc, nev, bc <= tol
end

# Independent, parallel restarts (Allen's RunScript.m). `make_simulate` is a
# zero-argument factory that returns a fresh `theta -> M` callable. It is
# called once per task rather than once in total, for models whose simulator
# is not safe to share across concurrent calls (e.g. mutable ODE integrator
# state).
function plausible_population(make_simulate, lo, hi, theta_lo, theta_hi; n_restart, seed=1)
    n_theta = length(theta_lo)
    TH = Matrix{Float64}(undef, n_restart, n_theta)
    M = Matrix{Float64}(undef, n_restart, length(lo))
    ok = falses(n_restart)      # did restart i reach the plateau?
    nev = zeros(Int, n_restart) # simulate() evals restart i took

    done = Threads.Atomic{Int}(0)   # progress reporting only
    print_lk = ReentrantLock()
    t0 = time()
    step = max(div(n_restart, 200), 20)

    Threads.@threads for i = 1:n_restart
        simulate = make_simulate()   # fresh instance for this task
        th, Mi, _, ne, good =
            anneal_restart(MersenneTwister(seed + i), simulate, lo, hi, theta_lo, theta_hi)
        TH[i, :] = th
        M[i, :] = Mi
        ok[i] = good
        nev[i] = ne

        d = Threads.atomic_add!(done, 1) + 1
        if d % step == 0 || d == n_restart
            lock(print_lk) do
                el = time() - t0
                eta = el / d * (n_restart - d)
                print(
                    "\r  restarts: $d/$n_restart ($(round(100d/n_restart, digits=1))%)  ",
                    "elapsed $(round(el/60, digits=1))min  ETA $(round(eta/60, digits=1))min   ",
                )
                flush(stdout)
            end
        end
    end
    println()
    # Keep only converged restarts (ok). A failed restart's th/M are
    # meaningless. nev covers all restarts, for the evals-per-restart report.
    TH[ok, :], M[ok, :], nev, count(ok) / n_restart
end

## ---------------------------------------------------------------------------
# Stage 2: selection.
#
# The plausible pool's own density is an artifact of where annealing landed,
# not a statement about which patients are common. So divide it out and
# multiply in the density we actually want:
#   P(keep patient j) = beta * f_D(r_j) / rho_pl(r_j)
# rho_pl is a k-nearest-neighbor density estimate of the pool (the paper's
# nsphereVolume). f_D is the caller's target. beta is a single global scale,
# tuned by simulated annealing so the selected subset matches the target as
# closely as possible, measured by a summed Kolmogorov-Smirnov statistic.

# rho_pl = k / V_d(r). V_d(r) = pi^(d/2)/gamma(d/2+1) * r^d is Allen's
# nsphereVolume.m. The Gamma function makes it hold for any d.
#
# r is the radius of the ball around x_i that contains k sample points,
# COUNTING x_i itself. So r is the distance to the (k-1)-th nearest OTHER
# point, not the k-th. This is a literal port of
# prevalence_select_func.m:60-67. There, knnsearch(VPtree, VPs, 'K', Npts)
# queries each point against a tree built from the same point set, so its
# own nearest "neighbor" is itself at distance 0. MATLAB then takes
# max(DVPs'), the largest of the Npts=5 returned distances (the 4th-nearest
# OTHER point), as the ball radius, while still dividing by Npts=5 in
# Density2 = Npts./BallVolume2. An earlier version of this function used the
# k-th nearest other point instead of the (k-1)-th. That is also a defensible
# kNN density convention, but not what the paper's code computes, so this
# function now matches MATLAB.
function knn_density(X, k)
    n, d = size(X)
    n > k || error(
        "knn_density: pool size ($n) must exceed k_nn ($k) -- increase n_restart " *
            "(or its yield) so the plausible pool has enough points for a k-NN density estimate",
    )
    vol = pi^(d / 2) / gamma(d / 2 + 1)   # volume of a unit d-ball (r=1)
    rho = Vector{Float64}(undef, n)
    Threads.@threads for i = 1:n
        d2 = vec(sum(abs2, X .- X[i:i, :]; dims=2))   # squared distance to every point (incl. itself)
        rk = sqrt(partialsort!(d2, k))   # rank k overall = self(rank 1) + (k-1) others -> (k-1)-th nearest other point
        rho[i] = rk > 0 ? k / (vol * rk^d) : Inf   # tight cluster -> small rk -> large rho
    end
    rho
end

# Builds both halves of P = f_D / rho_pl, plus the standardized outputs
# (Xstd) that the KS test below needs. `target` is a (mu, Sigma) NamedTuple.
function inclusion_prob(M, target, k_nn)
    sd = sqrt.(diag(target.Sigma))
    # Rescale each dimension by its own sd only. This ignores target.Sigma's
    # off-diagonal correlation, so it is not a full whitening, just enough to
    # put every dimension on a comparable scale.
    Xstd = (M .- target.mu') ./ sd'
    fD = pdf(MvNormal(target.mu, Symmetric(target.Sigma)), M')   # target density at each patient's raw output
    fD ./ knn_density(Xstd, k_nn), Xstd
end

# One-sample KS statistic: the largest gap between x's empirical CDF and the
# standard normal CDF. This is meaningful because x is expected to be
# standardized (Xstd). If selection worked, x should look like N(0,1) draws.
function ks_normal(x)
    xs, n = sort(x), length(x)
    maximum(
        max(abs(cdf(Normal(), xs[i]) - (i - 1) / n), abs(i / n - cdf(Normal(), xs[i]))) for
        i = 1:n
    )
end

# Sum ks_normal across every selected column: how far is the selected subset,
# as a whole, from the target? Fewer than 2 selected points cannot give a real
# KS value, so charge a fixed worst-case penalty instead. Otherwise the
# optimizer could "win" by selecting almost nobody.
ks_total(Xstd, sel) =
    count(sel) > 1 ? sum(ks_normal(view(Xstd, sel, c)) for c = 1:size(Xstd, 2)) :
    float(size(Xstd, 2))

# beta is a global scale, tuned by annealing against a stochastic objective
# (each evaluation reselects). This is the same reason Allen anneals here too.
function select_vpop(P, Xstd; seed=1, runs=10, ntests=100, sa_iter=1000)
    rng = MersenneTwister(seed)
    score(lb) = mean(ks_total(Xstd, rand(rng, length(P)) .< P .* 10.0^lb) for _ = 1:runs)

    # Search log10(beta) in a window anchored on MATLAB's maxsf = 1/max(P):
    # the beta at which the single most-likely patient is kept with
    # probability exactly 1. prevalence_select_func.m:96-111 starts there and
    # searches [sf = 1, sf = 10*maxsf]. That assumes max(P) < 1, which holds
    # for its 3-output case but not here (8 outputs: max(P) ~ 60), so the
    # range is inverted. An earlier version of this port silently swapped in
    # [1, 10] when that happened. Now both ends are relative to maxsf, so the
    # range is valid whatever scale P arrives at. Units, pool size, and k_nn
    # all shift every P by a constant, which maxsf absorbs.
    lm = log10(1 / maximum(P))
    lob, hib = lm - 3.0, lm + 4.0
    x = lm
    fx = score(x)
    bx, bf = x, fx

    for k = 1:sa_iter   # same SA pattern as anneal_restart, over one scalar (log10 beta)
        T = 0.5 / log(k + 1)
        cd = clamp(x + sqrt(T) * (hib - lob) * 0.25 * randn(rng), lob, hib)
        fc = score(cd)
        if fc <= fx || rand(rng) < exp(-(fc - fx) / max(T, 1e-12))
            x, fx = cd, fc
            fc < bf && ((bx, bf) = (cd, fc))
        end
    end

    beta = 10.0^bx
    edge = min(bx - lob, hib - bx)
    edge < 0.25 && @warn "select_vpop: fitted log10(beta) = $(round(bx, digits=2)) is within " *
        "$(round(edge, digits=2)) of the search range [$lob, $hib] -- widen it"
    # beta is fixed now, but selection is still a random draw. Keep the best
    # of ntests actual draws as the final Vpop membership.
    best_sel, best_ks = falses(length(P)), Inf
    for _ = 1:ntests
        sel = rand(rng, length(P)) .< P .* beta
        ks = ks_total(Xstd, sel)
        ks < best_ks && ((best_sel, best_ks) = (sel, ks))
    end
    beta, best_sel, best_ks
end

## ---------------------------------------------------------------------------
# Entry point: runs both stages back to back. `make_simulate` must return a
# fresh theta->M callable per parallel task (see plausible_population). M
# must be in the same units and column order as `target.mu`/`target.Sigma`.
# Returns the plausible pool (theta, M) and the selection (sel, beta, ks).
#
# Callers that need to transform M between the two stages (e.g. to add
# measurement noise before selection) should call plausible_population,
# inclusion_prob, and select_vpop directly instead of this wrapper.
function allen_vpop(
    make_simulate,
    lo,
    hi,
    theta_lo,
    theta_hi,
    target;
    n_restart,
    k_nn=5,
    seed=1,
)
    TH, M, nev, yield = plausible_population(make_simulate, lo, hi, theta_lo, theta_hi; n_restart, seed)
    P, Xstd = inclusion_prob(M, target, k_nn)
    beta, sel, ks = select_vpop(P, Xstd; seed)
    (
        theta=TH,
        M=M,
        nev=nev,
        yield=yield,
        sel=sel,
        beta=beta,
        ks=ks,
        Xstd=Xstd,
    )
end
