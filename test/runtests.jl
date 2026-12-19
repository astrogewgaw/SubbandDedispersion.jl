using Aqua
using Test
using Random
using SubbandDedispersion
using TimeDomainRadioData

const fₕ = 498.4375
const Δf = 200.0
const δt = 1.31072e-3

wide(x::Integer) = Int(x)
wide(x::Real) = Float64(x)

"""Reference: both stages of subband dedispersion, one sample at a time."""
function naive(It, p)
    k = p.nf ÷ p.nsub
    nout = nsamples(p, size(It, 1))
    nds = nout + p.maxsub
    S = [
        sum(wide(It[t + p.chandelays[c], c]) for c in ((s - 1) * k + 1):(s * k)) for
            t in 1:(nds * p.ds), s in 1:p.nsub
    ]
    D = [sum(S[((u - 1) * p.ds + 1):(u * p.ds), s]) for u in 1:nds, s in 1:p.nsub]
    return [
        sum(D[u + p.subdelays[s, d], s] for s in 1:p.nsub) for
            u in 1:nout, d in 1:ndms(p)
    ]
end

"""Reference: direct dedispersion, with every channel delayed relative to `fₕ`."""
function direct(It, dms)
    nt, nf = size(It)
    f = [fₕ - (c - 1) * Δf / nf for c in 1:nf]
    delays = [
        round(Int, SubbandDedispersion.𝓓 * dm * (f[c]^-2 - fₕ^-2) / δt) for
            c in 1:nf, dm in dms
    ]
    return [
        sum(wide(It[t + delays[c, d], c]) for c in 1:nf) for
            t in 1:(nt - maximum(delays)), d in eachindex(dms)
    ]
end

# FRB 010724, the Lorimer burst: 2 s of Parkes data around the burst, at a DM
# of 375 pc cm⁻³. After its SIGPROC header come 2000 spectra of 96 channels of
# 3 MHz, highest first (centred at 1516.5 MHz), one every millisecond.
function lorimer()
    return reshape(
        read(joinpath(@__DIR__, "data", "frb010724.fil"))[(end - 96 * 2000 + 1):end],
        96,
        :,
    )
end

@testset "SubbandDedispersion.jl" begin
    rng = Xoshiro(42)

    @testset "SubbandPlan" begin
        dms = [30.0, 0.0, 12.5, 7.0]
        nf, nsub, ds = 64, 8, 2
        p = SubbandPlan(fₕ, Δf, nf, δt, dms; nsub, ds)
        k = nf ÷ nsub
        f = [fₕ - (c - 1) * Δf / nf for c in 1:nf]
        top = [f[(s - 1) * k + 1] for s in 1:nsub]
        𝓓 = SubbandDedispersion.𝓓
        @test 𝓓 == 4.1488064239e3
        @test p.dmₛ == 15.0
        @test p.chandelays == [
            round(Int, 𝓓 * 15.0 * (f[c]^-2 - top[cld(c, k)]^-2) / δt) for c in 1:nf
        ]
        @test p.subdelays == [
            round(Int, 𝓓 * dm * (top[s]^-2 - fₕ^-2) / (ds * δt)) for
                s in 1:nsub, dm in dms
        ]
        @test all(iszero, p.chandelays[1:k:end])
        @test all(iszero, p.subdelays[1, :])
        @test (p.maxchan, p.maxsub) == (maximum(p.chandelays), maximum(p.subdelays))
        @test nsamples(p, 10_000) == (10_000 - p.maxchan) ÷ ds - p.maxsub
        @test ndms(p) == 4
        @test SubbandPlan(fₕ, Δf, nf, δt, dms; nsub, dmₛ = 3.0).dmₛ == 3.0

        @test_throws ArgumentError SubbandPlan(fₕ, Δf, 64, δt, Float64[]; nsub = 8)
        @test_throws ArgumentError SubbandPlan(fₕ, Δf, 64, δt, [-1.0]; nsub = 8)
        @test_throws ArgumentError SubbandPlan(
            fₕ, Δf, 64, δt, [1.0]; nsub = 8, dmₛ = -1.0
        )
        @test_throws ArgumentError SubbandPlan(fₕ, Δf, 0, δt, [1.0]; nsub = 1)
        @test_throws ArgumentError SubbandPlan(fₕ, Δf, 64, δt, [1.0]; nsub = 0)
        @test_throws ArgumentError SubbandPlan(fₕ, Δf, 64, δt, [1.0]; nsub = 128)
        @test_throws ArgumentError SubbandPlan(fₕ, Δf, 64, δt, [1.0]; nsub = 12)
        @test_throws ArgumentError SubbandPlan(fₕ, Δf, 64, δt, [1.0]; nsub = 8, ds = 0)
        @test_throws ArgumentError SubbandPlan(fₕ, Δf, 64, 0.0, [1.0]; nsub = 8)
        @test_throws ArgumentError SubbandPlan(100.0, 200.0, 64, δt, [1.0]; nsub = 8)
    end

    @testset "matches reference: nf = $nf, nsub = $nsub, ds = $ds, ndm = $ndm" for (
                nf, nsub,
            ) in (
                (1, 1), (5, 5), (16, 1), (16, 4), (36, 9), (128, 16), (300, 30),
            ),
            ds in (1, 3),
            ndm in (1, 7, 100)

        It = rand(rng, UInt8, 5000, nf)
        p = SubbandPlan(fₕ, Δf, nf, δt, 40 .* rand(rng, ndm); nsub, ds)
        out = subdd(transpose(It), p)
        @test eltype(out) == Int32
        @test out == naive(It, p)
    end

    @testset "one channel per subband is direct dedispersion" begin
        It = rand(rng, UInt8, 5000, 64)
        dms = range(0, 60, 31)
        @test subdd(transpose(It), SubbandPlan(fₕ, Δf, 64, δt, dms; nsub = 64)) ==
            direct(It, dms)
    end

    @testset "eltype $T" for T in (Bool, Int8, UInt16, Int16, Float32, Float64)
        It = rand(rng, T, 3001, 48)
        p = SubbandPlan(fₕ, Δf, 48, δt, collect(0.0:0.5:40.0); nsub = 12, ds = 2)
        out = subdd(transpose(It), p)
        @test eltype(out) == SubbandDedispersion.acctype(T)
        @test out ≈ naive(It, p)
    end

    @testset "layouts" begin
        I = rand(rng, UInt8, 64, 5000)
        It = permutedims(I)
        p = SubbandPlan(fₕ, Δf, 64, δt, range(0, 60, 31); nsub = 8)
        ref = naive(It, p)
        @test subdd(I, p) == ref
        @test subdd(view(I, :, :), p) == ref
        @test subdd(transpose(It), p) == ref
        @test subdd(It', p) == ref
        @test subdd(PermutedDimsArray(It, (2, 1)), p) == ref
    end

    @testset "in-place, and the plan-free methods" begin
        I = rand(rng, UInt8, 64, 5000)
        p = SubbandPlan(fₕ, Δf, 64, δt, range(0, 60, 31); nsub = 8, ds = 2, dmₛ = 20.0)
        ref = subdd(I, p)
        @test subdd(I, fₕ, Δf, δt, 0, 60, 31; nsub = 8, ds = 2, dmₛ = 20.0) == ref
        DMT = zeros(Int32, size(ref))
        @test subdd!(DMT, I, p) === DMT
        @test DMT == ref
        fill!(DMT, 0)
        @test subdd!(DMT, I, fₕ, Δf, δt, 0, 60, 31; nsub = 8, ds = 2, dmₛ = 20.0) === DMT
        @test DMT == ref
        @test subdd(I, fₕ, Δf, δt, range(0, 60, 31); nsub = 8, ds = 2, dmₛ = 20.0) == ref
        q = SubbandPlan(fₕ, Δf, 64, δt, 0, 60, 31; nsub = 8, ds = 2, dmₛ = 20.0)
        @test q.subdelays == p.subdelays
        @test dedisperse(I, p) == ref
    end

    @testset "streaming: ds = $ds, blocks of $nb" for ds in (1, 4),
            nb in (1, 97, 1000, 20_000)

        I = rand(rng, Float32, 64, 20_000)
        p = SubbandPlan(fₕ, Δf, 64, δt, range(0, 80, 41); nsub = 8, ds)
        ref = subdd(I, p)
        sd = Dedisperser(p)
        outs = [process!(sd, I[:, t:min(t + nb - 1, end)]) for t in 1:nb:size(I, 2)]
        @test all(o -> size(o, 2) == ndms(p), outs)
        @test reduce(vcat, outs) == ref

        # Lazy transposes of time-first blocks are taken as is.
        reset!(sd)
        It = permutedims(I)
        outs = [
            process!(sd, transpose(It[t:min(t + nb - 1, end), :])) for
                t in 1:nb:size(It, 1)
        ]
        @test reduce(vcat, outs) == ref
    end

    @testset "errors" begin
        p = SubbandPlan(fₕ, Δf, 64, δt, [100.0]; nsub = 8)
        nt = p.maxchan + p.maxsub
        @test_throws ArgumentError subdd(zeros(UInt8, 64, nt), p)
        @test size(subdd(zeros(UInt8, 64, nt + 1), p)) == (1, 1)
        @test_throws DimensionMismatch subdd(zeros(UInt8, 32, 10_000), p)
        @test_throws DimensionMismatch subdd!(
            zeros(Int32, 10, 1), zeros(UInt8, 64, 10_000), p
        )
        @test_throws DimensionMismatch process!(
            Dedisperser(p), zeros(UInt8, 32, 100)
        )
    end

    @testset "recovers a simulated burst at DM $dm, ds = $ds" for dm in (
                100.0, 96.0, 103.5,
            ),
            ds in (1, 4)
        # A narrow DM range about the subband DM, as a DDplan-style search would
        # use, keeps the smearing within each subband below the pulse width.
        nf, nsub, nt, t₀, w = 256, 32, 16384, 5000, 16
        I = rand(rng, UInt8(0):UInt8(20), nf, nt)
        f = [fₕ - (c - 1) * Δf / nf for c in 1:nf]
        for c in 1:nf
            τ = t₀ + round(Int, SubbandDedispersion.𝓓 * dm * (f[c]^-2 - fₕ^-2) / δt)
            I[c, τ:(τ + w - 1)] .+= 0x0a
        end

        dms = range(95, 105, 41)
        DMT = subdd(I, fₕ, Δf, δt, first(dms), last(dms), length(dms); nsub, ds)
        t, d = Tuple(argmax(DMT))
        # A 16-sample boxcar is nearly flat over ±2 DM steps.
        @test abs(dms[d] - dm) ≤ 2step(dms)
        @test t₀ - ds < ds * (t - 1) + 1 ≤ t₀ + w - 1
        @test maximum(DMT) ≥ 0.9 * ds * maximum(direct(permutedims(I), [dm]))
    end

    @testset "FRB 010724, the Lorimer burst" begin
        I = lorimer()
        p = SubbandPlan(1516.5, 288.0, 96, 1.0e-3, 275.0:1.0:475.0; nsub = 16)
        DMT = subdd(I, p)
        t, d = Tuple(argmax(DMT))
        @test abs(dms(p)[d] - 375) ≤ 10
        @test abs(t - 690) ≤ 4
        @test argmax(DMT[:, findfirst(==(375.0), dms(p))]) == 690
    end

    @testset "TimeDomainRadioData" begin
        I = lorimer()
        spec = DynamicSpectrum(
            I;
            fch1 = 1516.5,
            foff = -3.0,
            tsamp = 1.0e-3,
            tstart = 52133.0,
            info = ObservationInfo(source = "FRB 010724"),
        )
        p = SubbandPlan(spec, 0.0:5.0:750.0; nsub = 16, ds = 2)
        q = SubbandPlan(1516.5, 288.0, 96, 1.0e-3, 0.0:5.0:750.0; nsub = 16, ds = 2)
        @test p.subdelays == q.subdelays

        dmt = subdd(spec, p)
        @test dmt isa DMTransform
        @test parent(dmt) == subdd(I, p)
        @test dms(dmt) == dms(p) == collect(0.0:5.0:750.0)
        @test ndms(dmt) == ndms(p) == 151
        @test nsamples(dmt) == nsamples(p, spec) == nsamples(p, 2000)
        @test (sampletime(dmt), starttime(dmt), source(dmt)) ==
            (2.0e-3, 52133.0, "FRB 010724")
        @test reffreq(dmt) == 1516.5
        @test parent(subdd(spec, 0.0, 750.0, 151; nsub = 16, ds = 2, dmₛ = 375.0)) ==
            parent(dmt)
        @test parent(subdd(spec, 0.0:5.0:750.0; nsub = 16, ds = 2)) == parent(dmt)
        @test SubbandPlan(spec, 0.0, 750.0, 151; nsub = 16, ds = 2).subdelays ==
            p.subdelays

        t, d = Tuple(argmax(dmt))
        @test abs(dms(dmt)[d] - 375) ≤ 10
        @test abs(times(dmt)[t] - 0.69) ≤ 0.006

        out = similar(parent(dmt))
        r = subdd!(out, spec, p)
        @test r isa DMTransform && parent(r) === out && r == dmt

        # The same band stored lowest frequency first gives the same result.
        up = DynamicSpectrum(
            reverse(I; dims = 1); fch1 = 1231.5, foff = 3.0, tsamp = 1.0e-3
        )
        @test parent(subdd(up, p)) == parent(dmt)

        # Data stored time-first, behind a lazy transpose.
        tf = DynamicSpectrum(
            transpose(permutedims(I)); fch1 = 1516.5, foff = -3.0, tsamp = 1.0e-3
        )
        @test parent(subdd(tf, p)) == parent(dmt)
    end

    @testset "Aqua" begin
        Aqua.test_all(SubbandDedispersion)
    end
end
