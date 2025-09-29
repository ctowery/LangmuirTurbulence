using Oceananigans
using Oceananigans.Units: minute, minutes, hours
using Oceananigans.BuoyancyFormulations: g_Earth
using Printf
using Random
using FFTW

# default grid parameters
const ncells = (128, 128, 64)
const Ldomain = (128.0, 128.0, 64.0)

# Physical parameters
const τx = -3.72e-5 # m²/s², surface kinematic momentum flux
const u★ = sqrt(abs(τx)) # m/s, friction velocity
const Jᵇ = 2.307e-8 # m²/s³, surface buoyancy flux
const N² = 1.936e-5 # 1/s², initial and bottom buoyancy gradient

# Stokes drift profile
function ∂z_uˢ(z, t, p)
    ω = 2π / p.λ        # wavenumber 
    f = sqrt(p.g * ω)   # frequency
    δ = p.λ / 4π        # vertical scale
    Uˢ = p.A^2 * ω * f  # surface drift velocity
    return (1 / δ * Uˢ * exp(z / δ))
end

# Zero stokes drift profile
function zero_stokes(z, t, p)
    return zero(z)
end

"""get_model Docstring"""
function get_model(;
    grid = RectilinearGrid(; size=ncells, extent=Ldomain),
    advection = WENO(order=5),
    pressure_solver = nothing,
    gravity = true,
    coriolis = FPlane(f=1e-4),
    stokes_drift = UniformStokesDrift(; ∂z_uˢ, parameters=(A = 0.8, λ = 60, g = g_Earth)),
    wind_shear = τx,
    tracer = :b,
    flux = Jᵇ,
    grad = N²,
    eos = nothing,
)

    # Boundary Conditions
    u_BCs = FieldBoundaryConditions(top = FluxBoundaryCondition(wind_shear))
    tracer_BCs = FieldBoundaryConditions(top = FluxBoundaryCondition(flux),
                                         bottom = GradientBoundaryCondition(grad))
    boundary_conditions = NamedTuple{(:u, tracer)}((u_BCs, tracer_BCs))

    # Buoyancy Formulations
    if !gravity
        buoyancy = nothing
    else
        if tracer == :b
            buoyancy = BuoyancyTracer()
        elseif tracer == :T 
            buoyancy = SeawaterBuoyancy(equation_of_state=eos, constant_salinity = 0.0)
        elseif tracer == :S 
            buoyancy = SeawaterBuoyancy(equation_of_state=eos, constant_temperature = 0.0)
        else
            throw(ArgumentError("tracer must be one of :b, :T, or :S"))
        end
    end

    model = NonhydrostaticModel(; 
        grid, 
        advection,
        buoyancy,
        coriolis,
        stokes_drift, 
        boundary_conditions,
        tracers = tracer,
        pressure_solver,
    )

    return model
end

# Initial Conditions
function isotropic_smooth_noise(grid; seed=1234)
    shape = size(grid)
    c_shape = (shape[1]÷2 + 1, shape[2:3]...)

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
    Kx = reshape([0:c_shape[1]-1;], (:, 1, 1))
    Ky = reshape([0:c_shape[2]÷2-1; -c_shape[2]÷2:-1], (1, :, 1))
    Kz = reshape([0:c_shape[3]÷2-1; -c_shape[3]÷2:-1], (1, 1, :))
    kmax = minimum(shape.÷2)
    @. ϕ̂ *= exp(-0.5 * π^2 * (Kx^2 + Ky^2 + Kz^2) / kmax^2)

    return FFTW.irfft(ϕ̂, shape[1])
end

function set_random_array_IC!(model; U = u★, grad = N², δᵐˡ = 32.0)
    grid = model.grid
    z_pts = reshape(grid.z.cᵃᵃᶜ[1:grid.Nz], (1, 1, grid.Nz))

    u = isotropic_smooth_noise(grid; seed=123)
    @. u *= U * exp(z_pts / 4)

    v = isotropic_smooth_noise(grid; seed=321)
    @. v *= U * exp(z_pts / 4)

    tracer = keys(model.tracers)[1]
    stratification(x, y, z) = z < - δᵐˡ ? z * grad : -δᵐˡ * grad

    ICs = NamedTuple{(:u, :v, tracer)}((u, v, stratification))
    set!(model; ICs...)
end

function set_IC_from_file!(model, path; b_norm = 1.0)
    u = FieldTimeSeries(path, "u")[:, :, :, end]
    v = FieldTimeSeries(path, "v")[:, :, :, end]
    w = FieldTimeSeries(path, "w")[:, :, :, end]
    b = FieldTimeSeries(path, "b")[:, :, :, end]

    tracer = keys(model.tracers)[1] # rename "b" to what model expects
    set!(model; NamedTuple{(:u, :v, :w, tracer)}((u, v, w, b*b_norm))...)
end

# Simulation Callbacks
function progress(simulation)
    u, v, w = simulation.model.velocities

    ## Print a progress message
    msg = @sprintf("i: %04d, t: %s, Δt: %s, umax = (%.1e, %.1e, %.1e) ms⁻¹, wall time: %s\n",
                   iteration(simulation),
                   prettytime(time(simulation)),
                   prettytime(simulation.Δt),
                   maximum(abs, u), maximum(abs, v), maximum(abs, w),
                   prettytime(simulation.run_wall_time))

    @info msg

    return nothing
end

# Run a simulation
function run_test(
    test_name, model;
    fixed_step = false,
    fixed_Δt = 1.0,
    stop_iteration = 10,
    stop_time = 4hours,
    output_Δt = 5minutes,
)

    println()
    @info "Running test: $test_name"
    println()
    
    # Take small uniform time steps and go for a set number of iterations.
    if fixed_step
        simulation = Simulation(model; Δt = fixed_Δt, stop_iteration)
        progress_interval = IterationInterval(1)
        writer_interval = IterationInterval(1)

    # Take adaptive steps, and go for set time.
    else
        simulation = Simulation(model; Δt = 15.0, stop_time)
        adaptive_Δt = TimeStepWizard(;
                        cfl = 0.95,
                        max_change = 2.0,
                        min_change = 0.2,
                        max_Δt = 0.5output_Δt,
                        )
        simulation.callbacks[:adaptive_Δt] = Callback(adaptive_Δt, IterationInterval(1))
        progress_interval = IterationInterval(50)
        writer_interval = TimeInterval(output_Δt)

    end

    simulation.callbacks[:progress] = Callback(progress, progress_interval)
    
    output_fields = merge(model.velocities, model.tracers, model.pressures)
    if isnothing(output_fields.pHY′)
        tracer = keys(model.tracers)[1]
        output_fields = output_fields[(:u, :v, :w, tracer, :pNHS)]
    end

    simulation.output_writers[:fields] = 
        JLD2Writer(model, output_fields;
            schedule = writer_interval, 
            filename = "$test_name.jld2",
            overwrite_existing = true,
            with_halos = false,
            array_type = Array{Float64}
        )

    run!(simulation)
end

nothing

# OLD STUFF FROM PREVIOUS TESTS
const (Δx, Δy, Δz) = ncells ./ Ldomain
const rand_vector = 2.0 .* rand(Xoshiro(1234), sum(ncells)+1) .- 1.0
bands(x, y, z) = rand_vector[1 + round(Int, x/Δx + y/Δy - z/Δz)]

function set_random_func_IC!(model; U = 0.1 * u★, grad = N², δᵐˡ = 32.0)
    uᵢ(x, y, z) = U * bands(x, y, z) * exp(z / 4)
    wᵢ(x, y, z) = U * bands(x, y, z) * exp(z / 4)

    stratification(z) = z < - δᵐˡ ? z * grad : -δᵐˡ * grad
    bᵢ(x, y, z) = stratification(z) + 0.1 * grad * δᵐˡ * bands(x, y, z) * exp(z / 4)

    tracer = keys(model.tracers)[1]
    initial_conditions = NamedTuple{(:u, :v, :w, tracer)}((uᵢ, 0.0, wᵢ, bᵢ))
    set!(model; initial_conditions...)
end

function perturb_field!(model, var::Symbol)
    fields = merge(model.velocities, model.tracers)
    fld = fields[var]
    set!(fld, fld*(1+eps()))
end

nothing