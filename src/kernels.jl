"""Input columns summed per pass over the accumulators."""
const GROUP = 8

"""
    sumk!(acc, X, cols::NTuple{K, Int}, offs::NTuple{K, Int}, n)

`acc[s] += X[offs[1] + s, cols[1]] + … + X[offs[K] + s, cols[K]]` for `s ∈ 1:n`.

Summing `K` columns per pass reads and writes `acc` once instead of `K` times.
"""
@inline function sumk!(
        acc::Vector{A},
        X::AbstractMatrix,
        cols::NTuple{K, Int},
        offs::NTuple{K, Int},
        n::Int,
    ) where {A, K}
    @inbounds @simd ivdep for s in 1:n
        # `reduce(+)`, not `sum`: `sum` would widen small integers.
        acc[s] += reduce(+, ntuple(k -> A(X[offs[k] + s, cols[k]]), Val(K)))
    end
    return acc
end

"""
    downsample!(D, S, ds)

`D[u, j] = S[(u - 1) * ds + 1, j] + … + S[u * ds, j]`, on `Threads.nthreads()`
tasks.
"""
function downsample!(D::AbstractMatrix, S::AbstractMatrix, ds::Int)
    Threads.@threads for j in axes(D, 2)
        @inbounds for u in axes(D, 1)
            o = (u - 1) * ds
            x = S[o + 1, j]
            for i in 2:ds
                x += S[o + i, j]
            end
            D[u, j] = x
        end
    end
    return D
end
