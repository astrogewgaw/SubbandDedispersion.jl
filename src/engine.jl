"""Samples per time tile: the output length of one unit of work."""
const TIME_TILE = 2048

"""
    shiftsum!(Y, X, offs, stride)

The delay-and-sum at the heart of both stages:

    Y[t, g] = Σ_j X[t + offs[j, g], (g - 1) * stride + j]

for `j ∈ 1:size(offs, 1)`. With `stride = nf ÷ nsub` and channel delays this
forms subbands from channels (stage 1), and with `stride = 0` and subband
delays it forms DMs from subbands (stage 2).

Work is split into units of one output column over one time tile, claimed
dynamically by `Threads.nthreads()` tasks. The column varies fastest, so units
running at the same time read overlapping input.
"""
function shiftsum!(Y::AbstractMatrix{A}, X::AbstractMatrix, offs::AbstractMatrix{Int}, stride::Int) where {A}
    nout, ng = size(Y)
    nunits = cld(nout, TIME_TILE) * ng
    ntasks = min(Threads.nthreads(), nunits)
    next = Threads.Atomic{Int}(1)
    if ntasks == 1
        worker!(Y, X, offs, stride, next, nunits)
    else
        @sync for _ ∈ 1:ntasks
            Threads.@spawn worker!(Y, X, offs, stride, next, nunits)
        end
    end
    Y
end

"""
Runs units of work, claimed from the shared counter `next`, with an accumulator
owned by this task alone.
"""
function worker!(Y::AbstractMatrix{A}, X, offs, stride, next, nunits) where {A}
    acc = Vector{A}(undef, TIME_TILE)
    while (u = Threads.atomic_add!(next, 1)) ≤ nunits
        unit!(Y, X, offs, stride, acc, u)
    end
    Y
end

"""Delays and sums output samples `t0 + 1 : t0 + cnt` of one column of `Y`."""
function unit!(Y::AbstractMatrix{A}, X, offs, stride, acc, u) where {A}
    nout, ng = size(Y)
    m = size(offs, 1)
    g = (u - 1) % ng + 1
    t0 = ((u - 1) ÷ ng) * TIME_TILE
    cnt = min(TIME_TILE, nout - t0)
    c0 = (g - 1) * stride

    fill!(view(acc, 1:cnt), zero(A))
    mfull = m - m % GROUP
    @inbounds for j ∈ 1:GROUP:mfull
        cols = ntuple(k -> c0 + j + k - 1, Val(GROUP))
        os = ntuple(k -> t0 + offs[j+k-1, g], Val(GROUP))
        sumk!(acc, X, cols, os, cnt)
    end
    @inbounds for j ∈ (mfull+1):m
        sumk!(acc, X, (c0 + j,), (t0 + offs[j, g],), cnt)
    end
    @inbounds for i ∈ 1:cnt
        Y[t0+i, g] = acc[i]
    end
    Y
end

"""
    dedisp!(out, I, plan::SubbandPlan)

Subband dedispersion of the `nf × nt` dynamic spectrum `I` at every DM in
`plan`, into `out`, of size `nsamples(plan, nt) × ndms(plan)`. With `k = nf ÷
nsub`,

    S[t, s] = Σ_c I[c, t + plan.chandelays[c]]        (c in subband s)
    D[u, s] = S[(u - 1) * ds + 1, s] + … + S[u * ds, s]
    out[u, d] = Σ_s D[u + plan.subdelays[s, d], s]

Only fully dedispersed samples are produced: every channel contributes to each.
Runs on `Threads.nthreads()` tasks.

Each channel's samples are read contiguously, so `I` is transposed first,
unless it is a lazy transpose (`transpose(It)`, `It'` or
`PermutedDimsArray(It, (2, 1))`) of time-first `nt × nf` data, which is used as
is, without a copy.
"""
dedisp!(out::AbstractMatrix, I::AbstractMatrix{<:Real}, plan::SubbandPlan) = _dedisp!(out, timefirst(I), plan)

"""
    dedisp(I, plan::SubbandPlan)

Allocating version of [`dedisp!`](@ref). Returns an
`nsamples(plan, nt) × ndms(plan)` matrix; its eltype is `Int32` for 8-bit
input, `Int64` for other integers and the input's own type for floats.
"""
function dedisp(I::AbstractMatrix{T}, plan::SubbandPlan) where {T<:Real}
    out = Matrix{acctype(T)}(undef, max(0, nsamples(plan, size(I, 2))), ndms(plan))
    dedisp!(out, I, plan)
end

"""
    _dedisp!(out, It, plan)

[`dedisp!`](@ref) on time-first `nt × nf` data `It`.
"""
function _dedisp!(out::AbstractMatrix, It::AbstractMatrix{T}, plan::SubbandPlan) where {T<:Real}
    nt, nf = size(It)
    nf == plan.nf || throw(DimensionMismatch("input has $nf channels, plan has $(plan.nf)"))
    nout = nsamples(plan, nt)
    nout ≥ 1 || throw(ArgumentError(
        "$nt samples are too few to dedisperse fully: the largest delay is " *
        "$(plan.maxchan) + $(plan.ds) × $(plan.maxsub) samples"))
    size(out) == (nout, ndms(plan)) ||
        throw(DimensionMismatch("output has size $(size(out)), expected $((nout, ndms(plan)))"))

    A = acctype(T)
    nds = nout + plan.maxsub
    S = Matrix{A}(undef, nds * plan.ds, plan.nsub)
    shiftsum!(S, It, reshape(plan.chandelays, :, plan.nsub), nf ÷ plan.nsub)
    D = plan.ds == 1 ? S : downsample!(Matrix{A}(undef, nds, plan.nsub), S, plan.ds)
    shiftsum!(out, D, plan.subdelays, 0)
end
