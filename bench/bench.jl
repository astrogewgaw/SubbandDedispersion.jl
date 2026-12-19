# Benchmarks of the subband dedispersion engine on random 8-bit data.
#
# Run from the repository root with, for example:
#
#     julia --project=bench -t auto bench/bench.jl

using Pkg
# `[sources]` in bench/Project.toml needs Julia 1.11; before that, it is
# ignored and the registered release would be benchmarked instead.
VERSION < v"1.11" && Pkg.develop(; path = dirname(@__DIR__))
Pkg.instantiate()

using BenchmarkTools
using SubbandDedispersion

const fₕ, Δf, δt = 498.4375, 200.0, 1.31072e-3

const CASES = [
    (nf = 128, nt = 2^18, dms = range(0, 1000, 256), nsub = 16, ds = 1),
    (nf = 1024, nt = 2^16, dms = range(0, 500, 512), nsub = 64, ds = 1),
    (nf = 4096, nt = 2^16, dms = range(90, 110, 512), nsub = 128, ds = 2),
]

println("Threads: ", Threads.nthreads())
for (; nf, nt, dms, nsub, ds) in CASES
    It = rand(UInt8, nt, nf)
    plan = SubbandPlan(fₕ, Δf, nf, δt, dms; nsub, ds)
    out = Matrix{Int32}(undef, nsamples(plan, nt), ndms(plan))
    t = @belapsed subdd!($out, $(transpose(It)), $plan)
    # Channel-samples per DM trial that direct dedispersion would sum.
    rate = nf * nsamples(plan, nt) * ds * ndms(plan) / t
    println(
        plan,
        ", nt = ",
        nt,
        ": ",
        round(1.0e3t; sigdigits = 3),
        " ms (",
        round(rate / 1.0e9; sigdigits = 3),
        " G effective channel-samples/s)",
    )
end
