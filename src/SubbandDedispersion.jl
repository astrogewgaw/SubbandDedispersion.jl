"""
Subband dedispersion of radio dynamic spectra into a DM transform, as in
PRESTO's `prepsubband` ([`subdd`](@ref)): channels are first summed into
subbands at a single subband DM, and the subbands then into each trial DM. Runs
on a tiled, multithreaded engine driven by a precomputed
[`SubbandPlan`](@ref), on whole arrays or block by block
([`Dedisperser`](@ref)).

[`subdd`](@ref) takes either a plain `nf × nt` matrix with its frequencies and
sampling time, or a TimeDomainRadioData `DynamicSpectrum`, which carries them and
gives a `DMTransform`.
"""
module SubbandDedispersion

using DedispersionBase:
    KDM as 𝓓,
    AbstractDedispersionPlan,
    Dedisperser,
    @dedispersion_api,
    @planforms,
    acctype,
    chanfreq,
    checkband,
    checkdms,
    dedisperse,
    dedisperse!,
    delay,
    process!,
    reset!,
    tforeach,
    timefirst
using TimeDomainRadioData: DynamicSpectrum

import DedispersionBase: consumed, dedisperse_kernel!, maxdelaytext, outsampletime
import TimeDomainRadioData: dms, nchans, ndms, nsamples

export Dedisperser, SubbandPlan, dedisperse, dedisperse!, dms, ndms, nsamples, process!
export reset!, subdd, subdd!

include("plan.jl")
include("kernels.jl")
include("engine.jl")

@planforms SubbandPlan
@dedispersion_api subdd subdd! SubbandPlan

end
