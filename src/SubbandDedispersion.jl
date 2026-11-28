"""
Subband dedispersion of radio dynamic spectra into a DM transform, as in
PRESTO's `prepsubband` ([`dedisp`](@ref)): channels are first summed into
subbands at a single subband DM, and the subbands then into each trial DM. Runs
on a tiled, multithreaded engine driven by a precomputed
[`SubbandPlan`](@ref), on whole arrays or block by block
([`SubbandDedisperser`](@ref)).
"""
module SubbandDedispersion

using LinearAlgebra: Adjoint, Transpose

export SubbandPlan, SubbandDedisperser, dedisp, dedisp!, ndms, nsamples, process!, reset!

include("plan.jl")
include("kernels.jl")
include("engine.jl")
include("transpose.jl")
include("stream.jl")

"""
    dedisp(I, fₕ, Δf, δt, dmₗ, dmₕ, ndms, nsub; ds = 1, dmₛ = (dmₗ + dmₕ) / 2)

DM transform of the `nf × nt` dynamic spectrum `I`, over `ndms` DMs evenly
spaced from `dmₗ` to `dmₕ`, via `nsub` subbands formed at the subband DM `dmₛ`
and downsampled by `ds`: an `nsamples × ndms` matrix, with each column the time
series at one DM. `fₕ` is the centre of the highest channel (the first row of
`I`), `Δf` the total bandwidth (both in MHz), and `δt` the sampling time (in
seconds). See [`SubbandPlan`](@ref).
"""
dedisp(I::AbstractMatrix, fₕ, Δf, δt, dmₗ, dmₕ, ndms::Integer, nsub::Integer; kw...) =
    dedisp(I, SubbandPlan(fₕ, Δf, size(I, 1), δt, range(dmₗ, dmₕ, ndms), nsub; kw...))

"""
    dedisp!(DMT, I, fₕ, Δf, δt, dmₗ, dmₕ, nsub; ds = 1, dmₛ = (dmₗ + dmₕ) / 2)

In-place version of the plan-free [`dedisp`](@ref), over `size(DMT, 2)` DMs
from `dmₗ` to `dmₕ`. `DMT` must have `nsamples` rows.
"""
dedisp!(DMT::AbstractMatrix, I::AbstractMatrix, fₕ, Δf, δt, dmₗ, dmₕ, nsub::Integer; kw...) =
    dedisp!(DMT, I, SubbandPlan(fₕ, Δf, size(I, 1), δt, range(dmₗ, dmₕ, size(DMT, 2)), nsub; kw...))

end
