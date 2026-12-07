# helper functions
function HillEQ(x, k, tau)
    a = max(x,0.0)
    a^k/(tau^k + a^k)
end

function vars_to_map(syms, vals)
    map_ = Dict()
    for i in eachindex(syms)
        map_tmp = Pair(syms[i], vals[i])
        map_ = vcat(map_, map_tmp)
    end
    return map_
end

function vars_to_map(syms, vals)
    [Pair(syms[i], vals[i]) for i in eachindex(syms)]
end

function compute_mean_params(vpop, model)
    # Process vpop data to get mean values by variable
    vpop2 = @chain begin 
        #@pivot_longer(vpop, -VPOP)
        @pivot_longer(vpop, -ID)
        @group_by(variable)
        @mutate(mValue = median(value))
        @ungroup()
        @mutate(variable = str_replace(variable, "_0", ""))
    end

    vpop_mean = Tidier.@distinct(vpop2, variable)

    # Get parameter and variable names from the model
    ps = string.(parameters(model))
    vs = string.(unknowns(model))
    vs = str_replace.(vs, "\\(t\\)", "")

    # Filter for parameters only
    vpop_mean_p = @eval @filter($vpop_mean, variable in $ps)
    vpop_mean_u0 = @eval @filter($vpop_mean, variable in $vs)

    # Convert to symbols and extract values
    keyss = Symbol.(vpop_mean_p.variable)
    valuess = vpop_mean_p.mValue
    p_mean = vars_to_map(keyss, valuess)

    keyss = Symbol.(vpop_mean_u0.variable)
    valuess = vpop_mean_u0.mValue
    u0_mean = vars_to_map(keyss, valuess)
    
    return u0_mean, p_mean
end


function compute_mean_params(vpop, prob)
    # Process vpop data to get mean values by variable
    vpop2 = @chain vpop begin 
        #@pivot_longer(-VPOP)
        @select(-set)
        @pivot_longer(-ID)
        @group_by(variable)
        @mutate(mValue = median(value))
        @ungroup()
        @mutate(variable = str_replace(variable, "_0", ""))
    end

    vpop_mean = Tidier.@distinct(vpop2, variable)

    # Get parameter and variable names from the model
    ps_nms = string.(keys(prob.p))
    vs_nms = string.(keys(prob.u0))

    # Filter for parameters only
    vpop_mean_p = @eval @filter($vpop_mean, variable in $ps_nms)
    vpop_mean_u0 = @eval @filter($vpop_mean, variable in $vs_nms)

    # Convert to symbols and extract values
    keyss = Symbol.(vpop_mean_p.variable)
    valuess = vpop_mean_p.mValue
    p_mean = ComponentArray(NamedTuple{tuple(keyss...)}(valuess))

    keyss = Symbol.(vpop_mean_u0.variable)
    valuess = vpop_mean_u0.mValue
    u0_mean = ComponentArray(NamedTuple{tuple(keyss...)}(valuess))
    
    return u0_mean, p_mean
end


using DifferentialEquations
using ComponentArrays

# Map NONMEM-style cmt codes to named states in your ComponentArray u
CMT_TO_STATE = Dict(
    10 => :MEKi_gut,
    7  => :RTK1i_blood,
    12 => :ERKi_gut
)

"""
    expand_events(events) -> (times::Vector{Float64}, doses_at_time::Vector{Vector{Pair{Symbol,Float64}}})

`events` should be a table-like object where each row has:
  time, amt, ii, addl, cmt, evid

- Expands ii/addl into explicit dose times.
- Groups multiple doses that happen at the same time (e.g. combo at t=0).
- Returns:
    times: sorted unique dose times
    doses_at_time[k]: vector of (state => amt) pairs applied at times[k]
"""
function expand_events(events; cmt_to_state=CMT_TO_STATE)
    # collect expanded dose records
    t_all   = Float64[]
    sym_all = Symbol[]
    amt_all = Float64[]

    for row in eachrow(events)
        # skip non-dosing or zero-amt rows if you want
        evid = hasproperty(row, :evid) ? row.evid : 1
        amt  = Float64(row.amt)
        if evid != 1 || amt == 0
            continue
        end

        t0   = Float64(row.time)
        ii   = Float64(row.ii)
        addl = Int(row.addl)
        cmt  = Int(row.cmt)

        @assert haskey(cmt_to_state, cmt) "Unknown cmt=$cmt; add it to CMT_TO_STATE."
        sym = cmt_to_state[cmt]

        # NONMEM meaning: addl additional doses after the first dose => total = addl + 1
        n_doses = addl + 1

        if ii <= 0
            # if ii is 0, we only apply the first dose (ignore addl repeats)
            n_doses = 1
        end

        for k in 0:(n_doses - 1)
            push!(t_all, t0 + k * ii)
            push!(sym_all, sym)
            push!(amt_all, amt)
        end
    end

    # nothing to do => no callback
    if isempty(t_all)
        return Float64[], Vector{Vector{Pair{Symbol,Float64}}}()
    end

    # group by (rounded) time to avoid Float-key headaches
    # (your times are integers/halves/sevens so this is safe)
    t_round = round.(t_all; digits=8)

    # unique sorted times
    times = sort(unique(t_round))

    # for each unique time, collect all doses at that time (combos will stack)
    doses_at_time = Vector{Vector{Pair{Symbol,Float64}}}(undef, length(times))
    for (i, tt) in pairs(times)
        idx = findall(==(tt), t_round)
        pairs_i = Pair{Symbol,Float64}[]
        for j in idx
            push!(pairs_i, sym_all[j] => amt_all[j])
        end
        doses_at_time[i] = pairs_i
    end

    return times, doses_at_time
end


"""
    regimen_callback(events) -> CallbackSet | nothing

Returns a PresetTimeCallback that adds dose amounts into the specified
named states at the scheduled times. If no dosing events, returns `nothing`.
"""
function regimen_callback(events; cmt_to_state=CMT_TO_STATE)
    times, doses_at_time = expand_events(events; cmt_to_state=cmt_to_state)

    if isempty(times)
        return nothing
    end

    # PresetTimeCallback calls affect! exactly at each time in `times`
    cb = PresetTimeCallback(times) do integrator
        # integrator.u should be a ComponentArray if you built the problem with a ComponentArray u0
        # If it is not, you can wrap it with ComponentArray(integrator.u, axes(prob.u0)) etc.
        t = round(Float64(integrator.t); digits=8)

        # find which scheduled time we're at (exact match due to rounding)
        k = findfirst(==(t), times)
        k === nothing && return

        for (state, amt) in doses_at_time[k]
            integrator.u[state] += amt
        end
    end

    return cb
end


###############################
# 1) State / compartment resolution for ComponentArrays
###############################

# Normalize a state/compartment spec into Int or Symbol
function _normalize_sym_or_index(x)::Union{Int,Symbol}
    if x isa Integer
        return Int(x)
    elseif x isa Symbol
        return x
    elseif x isa AbstractString
        s = strip(x)
        isempty(s) && error("Empty string provided where a name was expected.")
        return Symbol(s)
    else
        error("Expected Int, Symbol, or String; got $(typeof(x)).")
    end
end

"""
    _resolve_state_ref(prob, x; cmt_map=nothing) -> Union{Int,Symbol}

Resolve a state spec into something we can index `integrator.u` with:

- If `x` is Int:
    - if `cmt_map` provided and has key x, return mapped Symbol
    - else validate as 1-based index and return Int

- If `x` is Symbol/String:
    - validate it exists in `prob.u0` (ComponentArray) and return Symbol
"""
function _resolve_state_ref(prob::ODEProblem, x; cmt_map=nothing)::Union{Int,Symbol}
    y = _normalize_sym_or_index(x)

    # Optional CMT integer -> Symbol mapping (NONMEM-ish compartments)
    if y isa Int && cmt_map !== nothing && haskey(cmt_map, y)
        y = cmt_map[y]
    end

    if y isa Int
        1 <= y <= length(prob.u0) ||
            error("State index $(y) out of bounds (1:$(length(prob.u0))).")
        return y
    end

    # Symbol path (ComponentArrays)
    # We validate by attempting to index u0.
    try
        _ = prob.u0[y]  # works for ComponentVector/ComponentArray
        return y
    catch
        # helpful message
        error("State $(y) not found in prob.u0. Available keys: $(collect(keys(prob.u0)))")
    end
end

# Helper to update integrator.u with either Symbol or Int ref
@inline function _u_add!(integrator, ref::Union{Int,Symbol}, val::Real)
    if ref isa Int
        integrator.u[ref] += val
    else
        integrator.u[ref] = integrator.u[ref] + val
    end
    return nothing
end

###############################
# 2) Regimen helpers (unchanged)
###############################

function _regimen_times(time::Real, ii::Union{Nothing,Real}, addl::Integer)
    if isnothing(ii)
        addl > 0 && error("must provide ii when using addl > 0")
        return [float(time)]
    end
    return collect(float(time):float(ii):float(time) + float(ii) * addl)
end

function _infer_infusion(amt::Real, dur::Union{Nothing,Real}, rate::Union{Nothing,Real})
    (dur === nothing && rate === nothing) && return (false, nothing, nothing)

    if dur === nothing
        r = float(rate)
        r <= 0 && error("rate must be > 0")
        return (true, float(amt) / r, r)
    elseif rate === nothing
        d = float(dur)
        d <= 0 && error("dur must be > 0")
        return (true, d, float(amt) / d)
    else
        d = float(dur); r = float(rate)
        d <= 0 && error("dur must be > 0")
        r <= 0 && error("rate must be > 0")
        return (true, d, r)
    end
end

###############################
# 3) Dosing callbacks: bolus + infusion (ComponentArrays)
###############################

"""
    ev(; odeprob, time=0.0, amt, cmt, ii=nothing, addl=0,
        dur=nothing, rate=nothing, rate_state=nothing,
        cmt_map=nothing) -> Callback

ComponentArrays-compatible version of your MTK `ev`.

Key change:
- `cmt` and `rate_state` resolve to either Symbol (preferred) or Int,
  and we update `integrator.u[ref]` directly.
"""
function ev(; odeprob::ODEProblem,
             time::Real = 0.0,
             amt::Real,
             cmt::Union{Integer,Symbol,AbstractString},
             ii::Union{Nothing,Real} = nothing,
             addl::Integer = 0,
             dur::Union{Nothing,Real} = nothing,
             rate::Union{Nothing,Real} = nothing,
             rate_state::Union{Nothing,Integer,Symbol,AbstractString} = nothing,
             cmt_map = nothing)

    cmt_ref = _resolve_state_ref(odeprob, cmt; cmt_map=cmt_map)
    times   = _regimen_times(time, ii, addl)

    is_infusion, dur2, rate2 = _infer_infusion(amt, dur, rate)
    amt_f = float(amt)

    # ---- validation ----
    if !is_infusion
        amt_f > 0 || error("Bolus dosing requires amt > 0 (got amt=$(amt)).")
    else
        rate_state === nothing && error("Infusion requires `rate_state` (e.g. :R_in).")
        if amt_f <= 0
            (dur !== nothing && rate !== nothing) ||
                error("Infusion with amt <= 0 requires BOTH rate and dur to be provided.")
        end
    end

    # ---- bolus ----
    if !is_infusion
        n0       = count(==(0.0), times)
        timespos = filter(>(0.0), times)

        affect!(integrator) = _u_add!(integrator, cmt_ref, amt_f)

        function initialize!(c, u, t, integrator)
            n0 > 0 && _u_add!(integrator, cmt_ref, n0 * amt_f)
        end

        return PresetTimeCallback(timespos, affect!; initialize=initialize!)
    end

    # ---- infusion (rate is a STATE) ----
    rate_ref = _resolve_state_ref(odeprob, rate_state; cmt_map=cmt_map)

    ends = times .+ dur2

    n0         = count(==(0.0), times)
    starts_pos = filter(>(0.0), times)
    ends_pos   = filter(>(0.0), ends)

    start_affect!(integrator) = _u_add!(integrator, rate_ref, rate2)
    end_affect!(integrator)   = _u_add!(integrator, rate_ref, -rate2)

    function initialize_start!(c, u, t, integrator)
        n0 > 0 && _u_add!(integrator, rate_ref, n0 * rate2)
    end

    cb_start = PresetTimeCallback(starts_pos, start_affect!; initialize=initialize_start!)
    cb_end   = PresetTimeCallback(ends_pos,   end_affect!)

    return CallbackSet(cb_start, cb_end)
end


LOGIT_EPS = 1e-6

logit(p; eps=LOGIT_EPS) = begin
    p2 = clamp(p, eps, 1 - eps)
    log(p2 / (1 - p2))
end

invlogit(x) = 1 / (1 + exp(-x))

# solve full trajectory for testing
function simulate(dmax, wOR, arm::AbstractString;
                         prob=prob0, saveat=1.0, clamp_eps=1f-6)

    # defensive clamps
    dmax_ = max(dmax, clamp_eps)
    wOR_  = clamp(wOR, clamp_eps, 1 - clamp_eps)

    # update parameters
    p_new = ComponentArray(prob.p)
    p_new[:dmax] = dmax_
    p_new[:wOR]  = wOR_

    # attach arm callback
    cb = cb_by_arm[arm]
    prob_ = remake(prob; p=p_new, callback=cb)

    # solve at endpoints only
    sol_ = solve(prob_, Tsit5(); saveat=saveat)
    #sol_ = solve(prob_, Rodas5P(); saveat=collect(saveat), abstol=1e-8, reltol=1e-6)
    return sol_
end