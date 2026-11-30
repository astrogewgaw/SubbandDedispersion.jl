"""
    SubbandDedisperser(plan::SubbandPlan, T = Float32)

Subband dedispersion of a stream of data, block by block, like PRESTO's
`prepsubband` does when it reads a file. Feed it blocks with
[`process!`](@ref); the outputs, stacked in order, are exactly what
[`dedisp`](@ref) gives on the whole stream at once.

The input samples that later outputs still need are kept between blocks, in a
buffer of eltype `T`.
"""
mutable struct SubbandDedisperser{T<:Real}
    plan::SubbandPlan
    buf::Matrix{T}  # time-first: rows 1:n hold the pending samples
    n::Int
end

SubbandDedisperser(plan::SubbandPlan, ::Type{T} = Float32) where {T<:Real} =
    SubbandDedisperser{T}(plan, Matrix{T}(undef, 0, plan.nf), 0)

"""
    process!(sd::SubbandDedisperser, I)

Adds the `nf × nb` block `I` (or a lazy transpose of time-first `nb × nf`
data) to the stream, and returns every output sample that can now be fully
dedispersed: a matrix with one column per DM, and possibly no rows.
"""
function process!(sd::SubbandDedisperser{T}, I::AbstractMatrix{<:Real}) where {T}
    plan = sd.plan
    It = timefirst(I)
    nb, nf = size(It)
    nf == plan.nf || throw(DimensionMismatch("input has $nf channels, plan has $(plan.nf)"))

    n = sd.n + nb
    if n > size(sd.buf, 1)
        buf = Matrix{T}(undef, max(n, 2size(sd.buf, 1)), nf)
        copyto!(view(buf, 1:sd.n, :), view(sd.buf, 1:sd.n, :))
        sd.buf = buf
    end
    copyto!(view(sd.buf, (sd.n+1):n, :), It)
    sd.n = n

    nout = nsamples(plan, n)
    nout ≥ 1 || return Matrix{acctype(T)}(undef, 0, ndms(plan))
    out = Matrix{acctype(T)}(undef, nout, ndms(plan))
    _dedisp!(out, view(sd.buf, 1:n, :), plan)

    # The next output starts `nout` downsampled samples later.
    used = nout * plan.ds
    @inbounds for c ∈ 1:nf, i ∈ 1:(n-used)
        sd.buf[i, c] = sd.buf[used+i, c]
    end
    sd.n = n - used
    out
end

"""
    reset!(sd::SubbandDedisperser)

Drops the pending samples, to start a new stream.
"""
reset!(sd::SubbandDedisperser) = (sd.n = 0; sd)
