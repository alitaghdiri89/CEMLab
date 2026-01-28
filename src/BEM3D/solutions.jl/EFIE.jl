using LinearAlgebra
using CompScienceMeshes
using BEAST
using PlotlyJS
using Krylov

Γ = meshsphere(1.0, 0.2)
X = raviartthomas(Γ)

κ = 1.0
𝓣 = Maxwell3D.singlelayer(;wavenumber=κ)
E = Maxwell3D.planewave(;direction=ẑ, polarization=x̂, wavenumber=κ)
e = assemble((n×E)×n, X)
T = assemble(𝓣, X, X)
u, stats = Krylov.gmres(T, e; history=true, verbose=1, rtol=1e-4, itmax=100)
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

##
λ = 100
κ = 2*π/λ
neededh = λ/10 

𝓣 = Maxwell3D.singlelayer(;wavenumber=κ)
@time T = assemble(𝓣, X, X);
cond(T)

Y = buffachristiansen(Γ)
@time Tyy = assemble(𝓣, Y, Y);
Nxy = Matrix(assemble(NCross(), X, Y))
iNxy = inv(Nxy)
P = iNxy' * Tyy * iNxy
cond(P*T)

u, stats = Krylov.gmres(P*T, P*e; history=true, verbose=1, rtol=1e-4, itmax=100)