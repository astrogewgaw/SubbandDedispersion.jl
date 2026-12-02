# Regenerates assets/example.png: the time series of the simulated FRB in
# DirectDedispersion.jl's test data (frb.fil: DM 1000 pc cm⁻³, arrival at 5 s
# at the top of the band), dedispersed with SubbandDedispersion.jl.
#
#   julia --project=scripts/plot -e 'using Pkg; Pkg.instantiate()'
#   julia -t auto --project=scripts/plot scripts/plot/plot_example.jl
#
# frb.fil (2.6 MB) is downloaded to scripts/plot/data/ on the first run.

using CairoMakie
using Downloads: download
using SubbandDedispersion

const ROOT = joinpath(@__DIR__, "..", "..")
const URL = "https://raw.githubusercontent.com/astrogewgaw/DirectDedispersion.jl/main/test/data/frb.fil"
const FILE = joinpath(@__DIR__, "data", "frb.fil")

function fetch()
    if !isfile(FILE)
        mkpath(dirname(FILE))
        @info "Downloading $URL"
        download(URL, FILE)
    end
    FILE
end

# A minimal SIGPROC filterbank reader for 8-bit data: returns the header and
# the data as an `nchans × nsamps` matrix, highest frequency channel first.
function readfil(path)
    open(path) do s
        key() = String(read(s, read(s, Int32)))
        key() == "HEADER_START" || error("$path is not a SIGPROC filterbank file")
        hdr = Dict{String,Any}()
        while (k = key()) != "HEADER_END"
            hdr[k] = if k ∈ ("source_name", "rawdatafile")
                key()
            elseif k ∈ ("tsamp", "foff", "fch1", "tstart", "src_raj", "src_dej", "az_start", "za_start")
                read(s, Float64)
            else
                read(s, Int32)
            end
        end
        hdr["nbits"] == 8 || error("only 8-bit data is supported")
        hdr, reshape(read(s), Int(hdr["nchans"]), :)
    end
end

hdr, I = readfil(fetch())
nf, nt = size(I)
fₕ, δt = hdr["fch1"], hdr["tsamp"]
Δf = nf * abs(hdr["foff"])

# Trial DMs 900 to 1100 with 32 subbands, formed at the subband DM of 1000.
# The sweep across the band at DM 1000 (29.4 s) is longer than the file
# (26.8 s): stream blocks of zeros after it to flush the last samples out.
dms = collect(900.0:1.0:1100.0)
plan = SubbandPlan(fₕ, Δf, nf, δt, dms, 32)
sd = SubbandDedisperser(plan, UInt8)
DMT = vcat(process!(sd, I), process!(sd, zero(I)), process!(sd, zero(I)))[1:nt, :]
ts = DMT[:, findfirst(==(1000.0), dms)]
t = (0:nt-1) .* δt

bg, fg, line = colorant"#231a20", colorant"#8ed18e", colorant"#e9f56b"
set_theme!(Theme(
    backgroundcolor = bg, textcolor = fg, fontsize = 28,
    fonts = (regular = "JetBrains Mono", bold = "JetBrains Mono Bold"),
    Axis = (backgroundcolor = bg, titlecolor = line, titlealign = :left, titlesize = 36,
            xgridcolor = (fg, 0.12), ygridcolor = (fg, 0.12),
            bottomspinecolor = line, topspinecolor = line, leftspinecolor = line, rightspinecolor = line,
            xtickcolor = line, ytickcolor = line, xlabelsize = 34, ylabelsize = 34,
            xlabelfont = :bold, ylabelfont = :bold, xticks = 0:5:25),
))
fig = Figure(size = (1125, 750))
ax = Axis(fig[1, 1]; title = "via SubbandDedispersion.jl", xlabel = "Time (in s)",
          ylabel = "Flux (in arb. units)")
lines!(ax, t, ts; color = line, linewidth = 1.5)
save(joinpath(ROOT, "assets", "example.png"), fig; px_per_unit = 2)
println("Peak of ", maximum(ts), " at t = ", t[argmax(ts)], " s")
