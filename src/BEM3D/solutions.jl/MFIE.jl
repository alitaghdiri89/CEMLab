using LinearAlgebra
using CompScienceMeshes
using BEAST
using PlotlyJS
using Krylov



const c = 2.99792458e8
const μ = 4π * 1e-7
const ε = 8.8541878176e-12

λ = 2.0
ω = 2*π*c/λ
κ = 2*π/λ

Γ = meshsphere(1.0, 0.2)
X = raviartthomas(Γ)
Y = buffachristiansen(Γ)
𝓚 = Maxwell3D.doublelayer(; wavenumber=κ)
K = assemble(𝓚, Y, X)
cond(K)
N = assemble(NCross(), Y, X)
cond(K+0.5N)

E = Maxwell3D.planewave(; direction=ẑ, polarization=x̂, wavenumber=κ)
H = -1/(im*μ*ω) * curl(E)
h = assemble((n×H)×n, Y)
##
u, stats = Krylov.gmres(
    K+0.5N, h; history=true, rtol=1e-4, verbose=1, itmax=100
)
##

Φ, Θ = [0.0], range(0,stop=π,length=100);
pts = [point(cos(ϕ)*sin(θ), sin(ϕ)*sin(θ), cos(θ)) for ϕ in Φ for θ in Θ];
ffd = potential(MWFarField3D(wavenumber=κ), pts, u, X);

fcr, geo = facecurrents(u, X);

ys = range(-2,stop=2,length=50);
zs = range(-4,stop=4,length=100);
gridpoints = [point(0,y,z) for y in ys, z in zs];
Esc = potential(MWSingleLayerField3D(wavenumber = κ), gridpoints, u, X);
Ein = E.(gridpoints);

plt = Plot(Layout(Subplots(rows=2, cols=2, specs=[Spec() Spec(rowspan=2); Spec(kind="mesh3d") missing])))
add_trace!(plt, scatter(x=Θ, y=norm.(ffd)), row=1, col=1)
add_trace!(plt, heatmap(x=zs, y=ys, z=norm.(Esc-Ein)', colorscale="Viridis", zmin=0, zmax=2, showscale=false), row=1, col=2)
add_trace!(plt, patch(geo, norm.(fcr), caxis=(0, 2)), row=2, col=1)
