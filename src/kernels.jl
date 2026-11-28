"""
    acctype(T)

Type that samples of eltype `T` are summed in, and that the output has: `Int32`
for 8-bit input, `Int64` for other integers and the input's own type for floats.
"""
acctype(::Type{UInt8}) = Int32
acctype(::Type{Int8}) = Int32
acctype(::Type{Bool}) = Int32
acctype(::Type{<:Integer}) = Int64
acctype(::Type{T}) where {T<:AbstractFloat} = T
acctype(::Type{<:Real}) = Float64

"""Input columns summed per pass over the accumulators."""
const GROUP = 8

"""
    sumk!(acc, X, cols::NTuple{K,Int}, offs::NTuple{K,Int}, n)

`acc[s] += X[offs[1] + s, cols[1]] + … + X[offs[K] + s, cols[K]]` for `s ∈ 1:n`.

Summing `K` columns per pass reads and writes `acc` once instead of `K` times.
"""
@inline function sumk!(acc::Vector{A}, X::AbstractMatrix, cols::NTuple{K,Int}, offs::NTuple{K,Int}, n::Int) where {A,K}
    @inbounds @simd ivdep for s ∈ 1:n
        # `reduce(+)`, not `sum`: `sum` would widen small integers.
        acc[s] += reduce(+, ntuple(k -> A(X[offs[k]+s, cols[k]]), Val(K)))
    end
    acc
end

"""
    downsample!(D, S, ds)

`D[u, j] = S[(u - 1) * ds + 1, j] + … + S[u * ds, j]`, on `Threads.nthreads()`
tasks.
"""
function downsample!(D::AbstractMatrix, S::AbstractMatrix, ds::Int)
    Threads.@threads for j ∈ axes(D, 2)
        @inbounds for u ∈ axes(D, 1)
            o = (u - 1) * ds
            x = S[o+1, j]
            for i ∈ 2:ds
                x += S[o+i, j]
            end
            D[u, j] = x
        end
    end
    D
end
