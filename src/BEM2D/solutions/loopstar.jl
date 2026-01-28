using CompScienceMeshes
using BEAST
using LinearAlgebra
using Plots

Γ = meshsphere(1.0, 0.2)
nvertices = length(skeleton(Γ, 0))
nedges = length(skeleton(Γ, 1))
nfaces = length(skeleton(Γ, 2))

@assert nvertices - nedges + nfaces == 2

∂Γ = boundary(Γ)
edges = setminus(skeleton(Γ, 1), ∂Γ)
verts = setminus(skeleton(Γ, 0), skeleton(∂Γ, 0))
edges.sub2sup
edges.sup2sub

##

Σ = Matrix(connectivity(Γ, edges, sign))
Λ = Matrix(connectivity(verts, edges, sign))

##

λ = 10000.0
κ = 2π/λ

SL = Maxwell3D.singlelayer(; wavenumber=κ)
HS = Maxwell3D.hypersingular(; wavenumber=κ)
WS = Maxwell3D.weaklysingular(; wavenumber=κ)

X = raviartthomas(Γ)

T = assemble(SL, X, X)
Tφ = assemble(HS, X, X)
TA = assemble(WS, X, X)

cond(T)

_, σ, _ = svd(T)

Plots.plot(σ, markershape=:circle, yscale=:log10)

##

Q = [(1/sqrt(κ) * Λ) (sqrt(κ) * Σ)]

cond(transpose(Q)*T*Q)


_, σ, _ = svd(transpose(Q)*T*Q)

Plots.plot(σ, markershape=:circle, yscale=:log10)

##

PΣ = Σ * pinv(transpose(Σ)*Σ) * transpose(Σ)
norm(PΣ^2 - PΣ)
norm(PΣ)
PΛ = Λ * pinv(transpose(Λ)*Λ) * transpose(Λ)
norm(PΛ - (I(size(PΣ, 1))- PΣ))

normPTAP = norm(PΛ * TA * PΛ)
normPTφP = norm(PΣ * Tφ * PΣ)

α = 1/sqrt(normPTAP)
β = 1/sqrt(normPTφP)

PTP = α^2 * PΛ*TA*PΛ + α*β * PΛ*TA*PΣ +  α*β * PΣ*TA*PΛ + β^2 * PΣ*T*PΣ

cond(PTP)

_, σ, _ = svd(PTP)

Plots.plot(σ, markershape=:circle, yscale=:log10)