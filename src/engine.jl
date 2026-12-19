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
dynamically by `Threads.nthreads()` tasks, each with an accumulator of its own.
The column varies fastest, so units running at the same time read overlapping
input.
"""
function shiftsum!(
        Y::AbstractMatrix{A}, X::AbstractMatrix, offs::AbstractMatrix{Int}, stride::Int
    ) where {A}
    nout, ng = size(Y)
    nunits = cld(nout, TIME_TILE) * ng
    tforeach(nunits; scratch = _ -> Vector{A}(undef, TIME_TILE)) do u, acc
        return unit!(Y, X, offs, stride, acc, u)
    end
    return Y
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
    @inbounds for j in 1:GROUP:mfull
        cols = ntuple(k -> c0 + j + k - 1, Val(GROUP))
        os = ntuple(k -> t0 + offs[j + k - 1, g], Val(GROUP))
        sumk!(acc, X, cols, os, cnt)
    end
    @inbounds for j in (mfull + 1):m
        sumk!(acc, X, (c0 + j,), (t0 + offs[j, g],), cnt)
    end
    @inbounds for i in 1:cnt
        Y[t0 + i, g] = acc[i]
    end
    return Y
end

"""
    dedisperse_kernel!(out, It, plan::SubbandPlan)

[`subdd!`](@ref) on time-first `nt × nf` data `It`, with `out` already checked.
"""
function dedisperse_kernel!(
        out::AbstractMatrix, It::AbstractMatrix{T}, plan::SubbandPlan
    ) where {T <: Real}
    nf = size(It, 2)
    nout = size(out, 1)
    A = acctype(T)
    nds = nout + plan.maxsub
    S = Matrix{A}(undef, nds * plan.ds, plan.nsub)
    shiftsum!(S, It, reshape(plan.chandelays, :, plan.nsub), nf ÷ plan.nsub)
    D = plan.ds == 1 ? S : downsample!(Matrix{A}(undef, nds, plan.nsub), S, plan.ds)
    return shiftsum!(out, D, plan.subdelays, 0)
end
