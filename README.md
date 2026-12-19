<div align="center">
<h1><code>SubbandDedispersion.jl</code></h1>
<h4><i>Subband dedispersion, in Julia.</i></h4>
<br/>

![License][license]
![GitHub Stars][stars]
[![Gitmoji Badge][gitmoji_badge]][gitmoji]
[![CI][ci_badge]][ci]
[![Coverage][coverage_badge]][coverage]
[![Code Style: Blue][blue_badge]][blue]
[![Code Style: Runic][runic_badge]][runic]

<br/>
</div>

<div align="justify">

This package implements the **subband dedispersion algorithm** in pure Julia, as used by `prepsubband` in [**`PRESTO`**][presto]. Direct dedispersion sums every frequency channel separately for every trial DM. Subband dedispersion splits the work into two stages instead:

1. The $N_\nu$ channels are split into $N_s$ subbands of adjacent channels. Each subband is formed by summing its channels, after delaying each one at a single **subband DM** $\mathrm{DM}_s$, relative to the highest channel in that subband.
2. Each trial DM $d$ is formed by summing the $N_s$ subbands, after delaying each one at DM $d$, relative to the top of the band.

This cuts the work per output sample from about $N_\nu N_{\mathrm{DM}}$ additions to $N_\nu + N_s N_{\mathrm{DM}}$. The price is some smearing within each subband for DMs away from $\mathrm{DM}_s$. That is why searches split a wide DM range into several narrower ones, each with its own subband DM, as `DDplan.py` does in PRESTO.

Install it by typing and running:

```bash
] add SubbandDedispersion
```

in the Julia REPL.

## Usage

```julia
using SubbandDedispersion

# I: an nf × nt dynamic spectrum, with the highest frequency channel first.
# fₕ: centre of the highest channel (MHz), Δf: total bandwidth (MHz),
# δt: sampling time (s), nsub: number of subbands (must divide nf).

DMT = subdd(I, fₕ, Δf, δt, dmₗ, dmₕ, ndms; nsub)            # one column per DM
DMT = subdd(I, fₕ, Δf, δt, dmₗ, dmₕ, ndms; nsub, ds = 2)    # downsampled subbands
```

Like `prepsubband`, the subband DM defaults to the midpoint of the DM range. Set it with the `dmₛ` keyword. With `ds > 1`, the subbands are downsampled by summing `ds` adjacent samples before the second stage. Delays follow PRESTO's conventions, with the dispersion constant `KDM = 4.1488064239 × 10³` MHz² pc⁻¹ cm³ s shared by every `*Dedispersion.jl` package, rounded to the nearest sample. (PRESTO's own constant, `1 / 0.000241`, differs by about 4 × 10⁻⁶, so a few rounded delays differ from `prepsubband`'s by one sample.)

Only **fully dedispersed** samples are returned: every frequency channel contributes to each one. The output is an `nsamples × ndms` matrix, so each DM's time series is a contiguous column. Data too short to give even one such sample throws an `ArgumentError`.

Both stages run on a tiled, SIMD-vectorised and multithreaded engine. Start Julia with `-t auto` to use every core. To dedisperse data repeatedly with the same parameters, build the plan once:

```julia
plan = SubbandPlan(fₕ, Δf, nf, δt, dms; nsub, ds = 1, dmₛ = 100.0)
out = subdd(I, plan)                       # nsamples(plan, nt) × ndms(plan)
subdd!(out, I, plan)                       # in place
```

The engine reads each channel's samples contiguously, so an `nf × nt` matrix is transposed once before dedispersion. If your data is already stored time-first (`nt × nf`, as `It`), pass it as a lazy transpose, `transpose(It)` or `It'`, and no copy is made:

```julia
out = subdd(transpose(It), plan)
```

To dedisperse a long observation block by block, as `prepsubband` does, use a `Dedisperser`. It keeps the samples that later outputs still need between blocks. Stacked in order, its outputs are exactly what `subdd` gives on the whole observation:

```julia
sd = Dedisperser(plan, UInt8)              # buffers the input as UInt8
for block ∈ blocks                          # each an nf × nb matrix
    out = process!(sd, block)               # every output sample now ready
end
```

8-bit data is summed exactly into `Int32` outputs. Floating-point data keeps its own precision.

## The shared API

`SubbandDedispersion` is built on [**`DedispersionBase.jl`**](https://github.com/astrogewgaw/DedispersionBase.jl), and has the same API as its sibling packages: only the names, `subdd` and `SubbandPlan`, and the keywords of the plan change. Every form takes either a plain `nf × nt` matrix `I`, with the centre of its highest channel `fₕ` and its total bandwidth `Δf` (both in MHz) and its sampling time `δt` (in seconds), or a TimeDomainRadioData `DynamicSpectrum` `spec`, which carries them, in either channel order. The latter returns `DMTransform`s, with their start time, sampling time and reference frequency set.

```julia
plan = SubbandPlan(fₕ, Δf, nf, δt, dms; nsub, kw...)             # any vector of DMs (pc cm⁻³)
plan = SubbandPlan(fₕ, Δf, nf, δt, dmₗ, dmₕ, ndms; nsub, kw...)  # ndms DMs evenly spaced from dmₗ to dmₕ
plan = SubbandPlan(spec, dms; nsub, kw...)                       # the band and sampling of a DynamicSpectrum

out = subdd(I, plan)                                             # I: nf × nt, highest frequency first
out = subdd(I, fₕ, Δf, δt, dms; nsub, kw...)                     # building the plan on the way
out = subdd(I, fₕ, Δf, δt, dmₗ, dmₕ, ndms; nsub, kw...)
dmt = subdd(spec, plan)                                          # a DMTransform
dmt = subdd(spec, dms; nsub, kw...)
dmt = subdd(spec, dmₗ, dmₕ, ndms; nsub, kw...)
subdd!(out, …)                                                   # in place, for every form above

sd = Dedisperser(plan)                                           # a stream, block by block
out = process!(sd, block)                                        # every output sample now ready
reset!(sd)                                                       # start a new stream
```

`dedisperse` and `dedisperse!` do the same as `subdd` and `subdd!`, for the plan of any of these packages. Delays use the dispersion constant `KDM = 4.1488064239 × 10³` MHz² pc⁻¹ cm³ s.

## Example

Here is the time series of **FRB 010724**, the [**Lorimer burst**](https://doi.org/10.1126/science.1147532), at its DM of 375 pc cm$^{-3}$. It is one of 201 trial DMs, from 275 to 475 pc cm$^{-3}$, that `SubbandDedispersion.jl` formed from 16 subbands:

<br/>

![Plot: Dedispersed time series of FRB 010724 via SubbandDedispersion.jl](./assets/frb010724_subdd.png)

The data are 2 seconds around the burst from beam 7 of the Parkes multibeam receiver, which recorded 96 channels of 3 MHz, from 1230 to 1518 MHz, with 1-bit samples every millisecond. The burst saturated the digitisers in beam 6, the brightest, so beam 7 is used instead. The data come from the [**Parkes archival FRB data**](https://dmc.datacentral.org.au/dataset/parkes-frbs-archival-data) released by Evan Keane, and are included in this package, whose tests also run on them, as a SIGPROC filterbank file [**here**](./test/data/frb010724.fil):

```julia
using SubbandDedispersion

# Skip the SIGPROC header: the data are 2000 samples of 96 8-bit channels.
data = read("test/data/frb010724.fil")
I = reshape(data[end-96*2000+1:end], 96, :)
plan = SubbandPlan(1516.5, 288.0, 96, 1e-3, 275.0:1.0:475.0; nsub = 16)
DMT = subdd(I, plan)                               # one column per DM
ts = DMT[:, findfirst(==(375.0), dms(plan))]
```

The plot can be made again with [**this script**](./scripts/plot/plot_example.jl):

```bash
julia --project=scripts/plot -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts/plot scripts/plot/plot_example.jl
```

</div>

[gitmoji]: https://gitmoji.dev
[presto]: https://github.com/scottransom/presto
[gitmoji_badge]: https://img.shields.io/badge/gitmoji-%20😜%20😍-FFDD67.svg?style=for-the-badge
[stars]: https://img.shields.io/github/stars/astrogewgaw/SubbandDedispersion.jl?style=for-the-badge
[license]: https://img.shields.io/github/license/astrogewgaw/SubbandDedispersion.jl?style=for-the-badge
[ci]: https://github.com/astrogewgaw/SubbandDedispersion.jl/actions/workflows/CI.yml
[ci_badge]: https://img.shields.io/github/actions/workflow/status/astrogewgaw/SubbandDedispersion.jl/CI.yml?branch=main&label=CI&style=for-the-badge
[coverage]: https://codecov.io/gh/astrogewgaw/SubbandDedispersion.jl
[coverage_badge]: https://img.shields.io/codecov/c/github/astrogewgaw/SubbandDedispersion.jl?style=for-the-badge
[blue]: https://github.com/JuliaDiff/BlueStyle
[blue_badge]: https://img.shields.io/badge/code%20style-blue-4495d1.svg?style=for-the-badge
[runic]: https://github.com/fredrikekre/Runic.jl
[runic_badge]: https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black?style=for-the-badge
