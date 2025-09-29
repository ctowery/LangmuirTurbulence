using Oceananigans
using Oceananigans.Units: minute, minutes, hours
using Oceananigans.BuoyancyFormulations: g_Earth
using Printf
using Random
using FFTW

# julia --project=. --optimize=2 --min-optlevel=2 --threads=auto ./baseline_as_script.jl
ddir = "./opt2/data"
mkpath(ddir)
test_name = "script_spinup2"

stop_time = 4hours
output_Δt = 5minutes

println()
@info "Running baseline test as a script w/ lots of const globals"
println()

grid = RectilinearGrid(; size=(128, 128, 64), extent=(128, 128, 64))

 amplitude = 0.8 # m
wavelength = 60  # m
wavenumber = 2π / wavelength # m⁻¹
 frequency = sqrt(g_Earth * wavenumber) # s⁻¹

# The vertical scale over which the Stokes drift of a monochromatic surface wave
# decays away from the surface is `1/2wavenumber`, or
const vertical_scale = wavelength / 4π

# Stokes drift velocity at the surface
const Uˢ = amplitude^2 * wavenumber * frequency # m s⁻¹
uˢ(z) = Uˢ * exp(z / vertical_scale)
∂z_uˢ(z, t) = 1 / vertical_scale * Uˢ * exp(z / vertical_scale)

const τx = -3.72e-5 # m² s⁻², surface kinematic momentum flux
const u★ = sqrt(abs(τx)) # m/s, friction velocity
u_boundary_conditions = FieldBoundaryConditions(top = FluxBoundaryCondition(τx))

const Jᵇ = 2.307e-8 # m² s⁻³, surface buoyancy flux
const N² = 1.936e-5 # s⁻², initial and bottom buoyancy gradient
const δᵐˡ = 32.0 # m, mixed layer depth
stratification(x, y, z) = z < - δᵐˡ ? z * N² : -δᵐˡ * N²

b_boundary_conditions = FieldBoundaryConditions(top = FluxBoundaryCondition(Jᵇ),
                                                bottom = GradientBoundaryCondition(N²))

coriolis = FPlane(f=1e-4) # s⁻¹

model = NonhydrostaticModel(; grid, 
                            coriolis,
                            advection = WENO(order=5),
                            tracers = :b,
                            buoyancy = BuoyancyTracer(),
                            stokes_drift = UniformStokesDrift(; ∂z_uˢ),
                            boundary_conditions = (u=u_boundary_conditions, b=b_boundary_conditions))

# Initial Conditions
const shape = size(grid)
const c_shape = (shape[1]÷2 + 1, shape[2:3]...)
const Kx = reshape([0:c_shape[1]-1;], (:, 1, 1))
const Ky = reshape([0:c_shape[2]÷2-1; -c_shape[2]÷2:-1], (1, :, 1))
const Kz = reshape([0:c_shape[3]÷2-1; -c_shape[3]÷2:-1], (1, 1, :))
const kmax = minimum(shape.÷2)

function isotropic_smooth_noise(seed=1234)
    # Give all wavenumbers a random uniform magnitude and phase
    # ϕ̂ = r * exp(iθ), where r ∈ [0, 1], θ ∈ [0, 2π]
    rng = Xoshiro(seed)
    ϕ̂ = zeros(ComplexF64, c_shape)
    ϕ̂ .= rand(rng, Float64, c_shape)
    θ = rand(rng, Float64, c_shape)
    @. ϕ̂ *= cispi(2θ) # cispi(x) = cos(πx) + isin(πx) = exp(iπx)

    # Correct those wavenumbers that should be real Hermitian.
    # Using a round-trip FFT isn't efficient, but this is one-time.
    ϕ̂ .= FFTW.rfft(FFTW.irfft(ϕ̂, shape[1]))

    # Zero out whatever mean is left
    ϕ̂[1, 1, 1] = 0 + 0im; 

    # Filter random noise with a well-resolved Gaussian kernel
    @. ϕ̂ *= exp(-0.5 * π^2 * (Kx^2 + Ky^2 + Kz^2) / kmax^2)

    return FFTW.irfft(ϕ̂, shape[1])
end

z_pts = reshape(grid.z.cᵃᵃᶜ[1:grid.Nz], (1, 1, grid.Nz))

u = isotropic_smooth_noise(123)
@. u *= u★ * exp(z_pts / 4)

v = isotropic_smooth_noise(321)
@. v *= u★ * exp(z_pts / 4)

set!(model, u=u, v=v, b=stratification)

function progress(simulation)
    u, v, w = simulation.model.velocities

    # Print a progress message
    msg = @sprintf("i: %04d, t: %s, Δt: %s, umax = (%.1e, %.1e, %.1e) ms⁻¹, wall time: %s\n",
                   iteration(simulation),
                   prettytime(time(simulation)),
                   prettytime(simulation.Δt),
                   maximum(abs, u), maximum(abs, v), maximum(abs, w),
                   prettytime(simulation.run_wall_time))

    @info msg

    return nothing
end

# Take adaptive steps, and go for set time.
simulation = Simulation(model; Δt = 15.0, stop_time)
adaptive_Δt = TimeStepWizard(;
                cfl = 0.95,
                max_change = 2.0,
                min_change = 0.2,
                max_Δt = 0.5output_Δt,
                )
simulation.callbacks[:adaptive_Δt] = Callback(adaptive_Δt, IterationInterval(1))

simulation.callbacks[:progress] = Callback(progress, IterationInterval(50))

simulation.output_writers[:fields] = 
    JLD2Writer(model, 
        merge(model.velocities, model.tracers, model.pressures),
        schedule = TimeInterval(output_Δt), 
        filename = "$ddir/$test_name.jld2",
        overwrite_existing = true,
        with_halos = false,
        array_type = Array{Float64}
    )

run!(simulation)