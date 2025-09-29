import Oceananigans.Solvers: FFTBasedPoissonSolver, FourierTridiagonalPoissonSolver,
                             ConjugateGradientPoissonSolver, DiagonallyDominantPreconditioner
using Oceananigans.BuoyancyFormulations: g_Earth
using Oceananigans
using FFTW

## ----------------------------------------------------------------------------------
include("verification_test.jl")
include("plotting.jl")

## ----------------------------------------------------------------------------------
# Run test cases
# julia --project=. --optimize=2 --min-optlevel=2 --threads=auto ./run_tests.jl

ddir = "./opt2/data"
mdir = "./opt2/figures"
mkpath(ddir)
mkpath(mdir)

cd(ddir)

model = get_model()
grid = model.grid

set_random_array_IC!(model)
run_test("baseline_spinup", model)

model = get_model()
set_IC_from_file!(model, "baseline_spinup.jld2")
run_test("baseline_10iter", model; fixed_step = true)

model = get_model()
set_IC_from_file!(model, "baseline_spinup.jld2")
run_test("baseline2_10iter", model; fixed_step = true)

model = get_model(; advection=WENO(Float64, Float64; order=5))
set_IC_from_file!(model, "baseline_spinup.jld2")
run_test("weno564_10iter", model; fixed_step = true)

# model = get_model(; advection=WENO(order=9))
# set_IC_from_file!(model, "baseline_spinup.jld2")
# run_test("weno932_10iter", model; fixed_step = true)

model = get_model(; pressure_solver = FFTBasedPoissonSolver(grid, FFTW.ESTIMATE))
set_IC_from_file!(model, "baseline_spinup.jld2")
run_test("dct_estimate_10iter", model; fixed_step = true)

model = get_model(; pressure_solver = FourierTridiagonalPoissonSolver(grid, FFTW.ESTIMATE))
set_IC_from_file!(model, "baseline_spinup.jld2")
run_test("trid_estimate_10iter", model; fixed_step = true)

pressure_solver = ConjugateGradientPoissonSolver(grid;
     preconditioner = DiagonallyDominantPreconditioner(),
     reltol = 10_000eps(),
     abstol = 10eps(),
)

model = get_model(; pressure_solver)
set_IC_from_file!(model, "baseline_spinup.jld2")
run_test("cg_ddp_10iter", model; fixed_step = true)

model = get_model(; coriolis=nothing)
set_IC_from_file!(model, "baseline_spinup.jld2")
run_test("nocoriolis_10iter", model; fixed_step = true)

model = get_model(; coriolis=FPlane(f=0.0))
set_IC_from_file!(model, "baseline_spinup.jld2")
run_test("zerocor_10iter", model; fixed_step = true)

 amplitude = 0.8 # m
wavelength = 60  # m
wavenumber = 2π / wavelength # m⁻¹
 frequency = sqrt(g_Earth * wavenumber) # s⁻¹
const vertical_scale = wavelength / 4π
const Uˢ = amplitude^2 * wavenumber * frequency # m s⁻¹
script_stokes(z, t) = 1 / vertical_scale * Uˢ * exp(z / vertical_scale)

model = get_model(; stokes_drift=UniformStokesDrift(∂z_uˢ=script_stokes))
set_IC_from_file!(model, "baseline_spinup.jld2")
run_test("scriptstokes_10iter", model; fixed_step = true)

eos = LinearEquationOfState()
T2b = g_Earth * eos.thermal_expansion # m/(s² K), conversion factor between T and b 
b2T = 1.0 / T2b
S2b =  - g_Earth * eos.haline_contraction # m/(s² "S"), conversion factor between S and b 
b2S = 1.0 / S2b

model = get_model(; 
    tracer = :T,
    flux = Jᵇ * b2T,
    grad = N² * b2T,
    eos,
)
set_IC_from_file!(model, "baseline_spinup.jld2"; b_norm = b2T)
run_test("linearT_10iter", model; fixed_step = true)

model = get_model(; 
    tracer = :S,
    flux = Jᵇ * b2S,
    grad = N² * b2S,
    eos,
)
set_IC_from_file!(model, "baseline_spinup.jld2"; b_norm = b2S)
run_test("linearS_10iter", model; fixed_step = true)

g⁻¹ = 1.0 / g_Earth
eos = LinearEquationOfState(thermal_expansion = g⁻¹, haline_contraction = -g⁻¹)

model = get_model(; 
    tracer = :T,
    eos,
)
set_IC_from_file!(model, "baseline_spinup.jld2")
run_test("unityT_10iter", model; fixed_step = true)

model = get_model(; 
    tracer = :S,
    eos,
)
set_IC_from_file!(model, "baseline_spinup.jld2")
run_test("unityS_10iter", model; fixed_step = true)

model = get_model(;
    tracer = :b,
    flux = 0.0,
    grad = 0.0,
)
set_IC_from_file!(model, "baseline_spinup.jld2"; b_norm = 0.0)
run_test("zerob_10iter", model; fixed_step = true)

model = get_model(;
    gravity = false,
    tracer = :b,
    flux = 0.0,
    grad = 0.0,
)
set_IC_from_file!(model, "baseline_spinup.jld2"; b_norm = 0.0)
run_test("nobuoy_10iter", model; fixed_step = true)

cd("../..")

## ----------------------------------------------------------------------------------
# Plot comparisons

# case1 = load_case("$ddir/script_spinup", :b)
# case2 = load_case("$ddir/script_spinup2", :b)
# title = "Script Reproducibility Verification"
# plot_error(case1, case2, title, "$mdir/Fig1__script_reproduce_4hr.png"; fixed_step=false)

# case1 = load_case("$ddir/baseline_spinup", :b)
# case2 = load_case("$ddir/script_spinup", :b)
# title = "Script vs Function Reproducibility Test"
# plot_error(case1, case2, title, "$mdir/Fig2__script_vs_func_4hr.png"; fixed_step=false)

case1 = load_case("$ddir/baseline_10iter", :b)
case2 = load_case("$ddir/baseline2_10iter", :b)
title = "Baseline Reproducibility Verification"
plot_error(case1, case2, title, "$mdir/Fig3__func_reproduce_10iter.png"; fixed_step=true)

test_case = "weno564_10iter"
case1 = load_case("$ddir/baseline_10iter", :b)
case2 = load_case("$ddir/$test_case", :b)
title = "WENO(64, 32; 5) vs WENO(64, 64; 5)"
plot_error(case1, case2, title, "$mdir/Fig4__$test_case.png"; fixed_step=true)

# test_case = "weno932_10iter"
# case1 = load_case("$ddir/baseline_10iter", :b)
# case2 = load_case("$ddir/$test_case", :b)
# title = "WENO(64, 32; 5) vs WENO(64, 32; 9)"
# plot_error(case1, case2, title, "$mdir/Fig5__$test_case.png"; fixed_step=true)

test_case = "dct_estimate_10iter"
case1 = load_case("$ddir/baseline_10iter", :b)
case2 = load_case("$ddir/$test_case", :b)
title = "DCT(PATIENT) vs DCT(ESTIMATE)"
plot_error(case1, case2, title, "$mdir/Fig6__$test_case.png"; fixed_step=true)

test_case = "trid_estimate_10iter"
case1 = load_case("$ddir/baseline_10iter", :b)
case2 = load_case("$ddir/$test_case", :b)
title = "DCT(PATIENT) vs Tridiag(ESTIMATE)"
plot_error(case1, case2, title, "$mdir/Fig7__$test_case.png"; fixed_step=true)

test_case = "cg_ddp_10iter"
case1 = load_case("$ddir/baseline_10iter", :b)
case2 = load_case("$ddir/$test_case", :b)
title = "DCT(PATIENT) vs ConjGrad(DiagDomPre)"
plot_error(case1, case2, title, "$mdir/Fig8__$test_case.png"; fixed_step=true)

case1 = load_case("$ddir/nocoriolis_10iter", :b)
case2 = load_case("$ddir/zerocor_10iter", :b)
title = "Nothing vs FPlane(f=0.0) Coriolis Force"
plot_error(case1, case2, title, "$mdir/Fig9__no_coriolis_10iter.png"; fixed_step=true)

test_case = "scriptstokes_10iter"
case1 = load_case("$ddir/baseline_10iter", :b)
case2 = load_case("$ddir/$test_case", :b)
title = "Encapsulated vs global-scope Stokes Drift"
plot_error(case1, case2, title, "$mdir/Fig10__$test_case.png"; fixed_step=true)

eos = LinearEquationOfState()
T2b = g_Earth * eos.thermal_expansion # m/(s² K), conversion factor between T and b 
b2T = 1.0 / T2b
S2b =  - g_Earth * eos.haline_contraction # m/(s² "S"), conversion factor between S and b 
b2S = 1.0 / S2b

case1 = load_case("$ddir/linearT_10iter", :T; norm = T2b)
case2 = load_case("$ddir/linearS_10iter", :S; norm = S2b)
title = "LinearEOS, T vs S, default α and β"
plot_error(case1, case2, title, "$mdir/Fig11__linear_T_vs_S_10iter.png"; fixed_step=true)

case1 = load_case("$ddir/unityT_10iter", :T; norm = 1.0)
case2 = load_case("$ddir/unityS_10iter", :S; norm = 1.0)
title = "LinearEOS, T vs S, α = 1/g, β = -1/g"
plot_error(case1, case2, title, "$mdir/Fig12__unity_T_vs_S_10iter.png"; fixed_step=true)

case1 = load_case("$ddir/baseline_10iter", :b)
case2 = load_case("$ddir/linearT_10iter", :T; norm = T2b)
title = "BuoyancyTracer vs Temperature, default α and β"
plot_error(case1, case2, title, "$mdir/Fig13__linearT_10iter.png"; fixed_step=true)

case1 = load_case("$ddir/baseline_10iter", :b)
case2 = load_case("$ddir/linearS_10iter", :S; norm = S2b)
title = "BuoyancyTracer vs Salinity, default α and β"
plot_error(case1, case2, title, "$mdir/Fig14__linearS_10iter.png"; fixed_step=true)

case1 = load_case("$ddir/baseline_10iter", :b)
case2 = load_case("$ddir/unityT_10iter", :T; norm = 1.0)
title = "BuoyancyTracer vs Temperature, α = 1/g, β = -1/g"
plot_error(case1, case2, title, "$mdir/Fig15__unityT_10iter.png"; fixed_step=true)

case1 = load_case("$ddir/baseline_10iter", :b)
case2 = load_case("$ddir/unityS_10iter", :S; norm = 1.0)
title = "BuoyancyTracer vs Salinity, α = 1/g, β = -1/g"
plot_error(case1, case2, title, "$mdir/Fig16__unityS_10iter.png"; fixed_step=true)

case2 = load_case("$ddir/nobuoy_10iter", :b)
case1 = load_case("$ddir/zerob_10iter", :b)
title = "Nothing vs BuoyancyTracer, Jᵇ = N² = 0.0"
plot_error(case1, case2, title, "$mdir/Fig17__no_buoyancy_10iter.png"; fixed_step=true)

nothing