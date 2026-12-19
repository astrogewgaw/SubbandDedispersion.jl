"""
    SubbandPlan(fₕ, Δf, nf, δt, dms; nsub, ds = 1, dmₛ = midpoint of dms)
    SubbandPlan(fₕ, Δf, nf, δt, dmₗ, dmₕ, ndms; nsub, ds = 1, dmₛ = midpoint of dms)
    SubbandPlan(spec::DynamicSpectrum, dms; nsub, kw...)
    SubbandPlan(spec::DynamicSpectrum, dmₗ, dmₕ, ndms; nsub, kw...)

Precomputed delay tables for two-stage subband dedispersion of `nf` channels,
sampled every `δt` seconds, at each DM in `dms` (pc cm⁻³), or at `ndms` DMs
evenly spaced from `dmₗ` to `dmₕ`, as in PRESTO's
`prepsubband`.

Channel `c` (`1 ≤ c ≤ nf`) is centred at `fₕ - (c - 1) * Δf / nf` MHz, so `fₕ`
is the centre of the highest channel and `Δf` is the total bandwidth. The
channels are split into `nsub` subbands of `nf ÷ nsub` adjacent channels each;
subband `s` holds channels `(s - 1) * nf ÷ nsub + 1 : s * nf ÷ nsub`, and its
first (highest) channel is its *top* channel.

 1. Every subband is formed by summing its channels, each delayed at the single
    subband DM `dmₛ` relative to the subband's top channel (`chandelays`, in
    samples of `δt`).
 2. The subbands are optionally downsampled, by summing `ds` adjacent samples.
 3. Every DM in `dms` is formed by summing the subbands, each delayed at that
    DM by the delay of its top channel relative to `fₕ` (`subdelays`, in
    samples of `ds * δt`).

All delays are rounded to the nearest sample. Like PRESTO, `dmₛ` defaults to
the midpoint of the DM range: subbanding is exact at `dmₛ`, and smears a pulse
within each subband more the further its DM is from `dmₛ`.
"""
struct SubbandPlan <: AbstractDedispersionPlan
    nf::Int
    nsub::Int
    ds::Int
    dms::Vector{Float64}
    dmₛ::Float64
    chandelays::Vector{Int}     # nf: stage 1, in samples of δt
    subdelays::Matrix{Int}      # nsub × ndm: stage 2, in samples of ds * δt
    maxchan::Int
    maxsub::Int
end

function SubbandPlan(
        fₕ::Real,
        Δf::Real,
        nf::Integer,
        δt::Real,
        dms::AbstractVector{<:Real};
        nsub::Integer,
        ds::Integer = 1,
        dmₛ::Real = isempty(dms) ? 0.0 : (minimum(dms) + maximum(dms)) / 2,
    )
    checkband(fₕ, Δf, nf, δt)
    1 ≤ nsub ≤ nf ||
        throw(ArgumentError("need between 1 and nf = $nf subbands, got nsub = $nsub"))
    nf % nsub == 0 || throw(
        ArgumentError("nf = $nf channels do not split evenly into nsub = $nsub subbands"),
    )
    ds ≥ 1 || throw(ArgumentError("downsampling factor must be positive, got ds = $ds"))
    checkdms(dms)
    dmₛ ≥ 0 || throw(ArgumentError("subband DM must be non-negative, got dmₛ = $dmₛ"))

    dms = collect(Float64, dms)
    k = nf ÷ nsub
    freq(c) = chanfreq(fₕ, Δf, nf, c)
    top(s) = freq((s - 1) * k + 1)
    chandelays = [delay(freq(c), top(cld(c, k)), δt, dmₛ) for c in 1:nf]
    subdelays = [delay(top(s), fₕ, ds * δt, dm) for s in 1:nsub, dm in dms]
    return SubbandPlan(
        nf,
        nsub,
        ds,
        dms,
        dmₛ,
        chandelays,
        subdelays,
        maximum(chandelays),
        maximum(subdelays),
    )
end

"""Number of channels of `plan`."""
nchans(plan::SubbandPlan) = plan.nf

"""Number of DM trials in `plan`."""
ndms(plan::SubbandPlan) = length(plan.dms)

"""DMs (pc cm⁻³) of the trials in `plan`, one per output column."""
dms(plan::SubbandPlan) = plan.dms

"""
    nsamples(plan, nt)

Number of fully dedispersed output samples from `nt` input samples: every
channel contributes to each of them. That is the number of whole downsampled
subband samples, `(nt - plan.maxchan) ÷ plan.ds`, less the largest subband
delay, `plan.maxsub`.
"""
nsamples(plan::SubbandPlan, nt::Integer) = fld(nt - plan.maxchan, plan.ds) - plan.maxsub

maxdelaytext(plan::SubbandPlan, nt) = "$(plan.maxchan) + $(plan.ds) × $(plan.maxsub)"

"""The output of `plan` is downsampled by `ds`, so sampled every `ds * δt`."""
outsampletime(plan::SubbandPlan, δt) = plan.ds * δt

"""`nout` downsampled output samples use up `nout * ds` input samples."""
consumed(plan::SubbandPlan, nout) = nout * plan.ds

function Base.show(io::IO, plan::SubbandPlan)
    return print(
        io,
        "SubbandPlan(",
        plan.nf,
        " channels in ",
        plan.nsub,
        " subbands, ",
        ndms(plan),
        " DMs, dmₛ = ",
        plan.dmₛ,
        ", ds = ",
        plan.ds,
        ")",
    )
end
