# Handover: LFRic on GPUs

Written 2026-12-25 for whoever continues on the GPU node. `README.md` in this
directory explains the tests and how the code works; this file says where the
work stands and what to do next. Delete it before offering any of this upstream.

The goal is a complete atmosphere model on GPUs soon, and after that finding
out how to give the work back to the Met Office.

## Where the code is

| repository | branch | what it has |
|---|---|---|
| `JorgeG94/lfric_core` | `feat/gpu-work-array-layout` | everything; start here |
| `JorgeG94/lfric_apps` | `feat/gpu-optimisation-scripts` | `optimisation/gpu` for `gungho_model` and `solver` |

There are no pull requests. In lfric_core these branches are stages of the same
line of work, all contained in the one above: `feat/do-concurrent-gpu-backend`,
`feat/gpu-kernels-with-helpers`, `feat/gungho-gpu-test`. Leave
`fix/diffusion-kernel-automatic-arrays` unmerged: it takes the work array out of
a kernel by hand, and the original kernel is the test for `work_arrays.py`. Its
times, 2.7 ms (C96) and 9.5 ms (C192), are the ones to aim for.

The work started from lfric_core 2516ccb and lfric_apps 1bcef220. PSyclone is
3.3.1, unmodified.

## Working rules

- Branch names describe the change (`feat/...`, `fix/...`) and are never
  generated ones.
- Write nothing to the Met Office, STFC, YAXT or NVIDIA without asking Jorge.
- Do not raise a tolerance to get a pass: 1e-12 for `simple_diffusion`, 1e-9
  for GungHo. README.md has the measurement behind the second.
- Keep the source of the kernels as it is; PSyclone changes its own copies.

## What works

Tested on two V100s with nvfortran 26.9, at afbab90:

- `data`, `model`, `speed` and `gungho` pass. `halo` last ran at an earlier
  commit, and `model` on two ranks uses the same exchange.
- `simple_diffusion` with explicit copies (`dc`) takes 10.5 ms per step on C192
  with one V100, against 29.6 ms on 18 CPU cores. No field is copied during a
  step.
- GungHo, the whole dynamical core, gives the right answers with managed memory
  (`dc_managed`), but one V100 takes three times as long as 18 CPU cores (6.8 s
  against 2.3 s per step on C96).

## Why GungHo is slow

Nobody has profiled it yet. What points at managed memory:

- `simple_diffusion` on C192 takes 155 ms with `dc_managed` and 13 ms with `dc`,
  from the same kernels.
- With managed memory `device_is_mapped` is false, so `halo_comms_mod` exchanges
  halos on the CPU, and the pages of each field move there and back.
- The hand-written loops listed below also run on the CPU.
- C96 takes 3.9 times as long as C48, with 4 times the columns. So the time goes
  into work or data that grows with the mesh, not into launching 3197 loops.

Profile one C96 step first (`nsys profile --stats=true
--cuda-um-gpu-page-faults=true --cuda-um-cpu-page-faults=true`), to see how much
is data movement and which kernels dominate.

## Next steps, in order

### 1. Explicit copies for GungHo

This is the step most likely to make GungHo fast. Everything that PSyclone
generates makes its copies already. Hand-written loops do not. Only three files
of lfric_apps, in `science/gungho/source`, have such loops:

| file | routines |
|---|---|
| `psy/psykal_lite_transport_mod.F90` | all 7: panel edge remapping, extended mesh, `invoke_deep_*`, halo masks |
| `psy/psykal_lite_mod.F90` | the 2 Helmholtz operators; restriction, prolongation, nudging and convolution between meshes |
| `orography/assign_orography_field_mod.F90` | `assign_orography_field`, 2 loops that set the coordinates |

First make the answers right: call `update_host()` on the proxy of each field
that a loop reads or writes, before the loop, and `update_device()` on each one
that it changes, after it. See, in lfric_core,
`components/science/source/psy/sci_psykal_light_mod.f90`. For the `local_stencil` of an operator, call
`device_to_host(device_array(...))` and `host_to_device(device_array(...))`.

Then move the loops that run in every step to the GPU, or each one costs two
copies of its fields: panel edge remapping and `invoke_deep_*`. The Helmholtz operator is only
recomputed at intervals of `reference_reset_time`; in the baroclinic wave example
that is `invoke_helmholtz_operator_kernel_type`.

`dc_emulated` finds missing copies with gfortran and no GPU, and the answers are
then identical to the CPU's, not just close:

    CHECK_ON_CPU=1 MODEL_RANKS=1 GUNGHO_SIZES="" GUNGHO_VARIANTS=dc_emulated \
        run_gpu_tests.sh gungho

I tried this at afbab90. It builds, gets through the whole set-up, and crashes
in the first time step, in `ffsl_flux_z_ppm_code`, on an index out of range.
That is what a missing copy looks like, and none of the three files has been
changed yet. When it passes, run `GUNGHO_VARIANTS="dc dc_managed"` on the GPU.

Two things to watch:

- `dc_managed` cannot show a missing copy, so it passing says nothing here.
- A pointer passed to a `target, contiguous` dummy argument is copied by
  nvfortran, which makes `c_loc` wrong (fixed in `device_array`, 8fc2639).

### 2. Kernels that stay on the CPU

109 of 316 kernels do. Most of them only run during set-up, so moving them saves
little time per step. Of the 51 kernels that the baroclinic wave runs in each
step, one is left: `dg_convert_hdiv_native_code`, which needs `to_stretch`. So
start with that one, and not with `to_rotate`. The first reason that the build
gives for each:

| kernels | reason |
|---|---|
| 32 | `get_to_rotate` reads `to_rotate` in `sci_chi_transform_mod` |
| 20 | `chi2xyz` or `chi2llr` reads `chi2xyz_rot_mat` in the same module |
| 2 | `get_to_stretch` reads `to_stretch` in the same module |
| 13 | reads `finite_element_config_mod` |
| 8 | `matmul` with a matrix that PSyclone does not know to be an array |
| 5 | vertical semi-Lagrangian kernels that log a warning (`alert_unit`) |
| 29 | others, up to three each: more configuration modules, routines whose source is not found, saved variables |

Other configurations will use more of these in each step. The variables of
`sci_chi_transform_mod` are set once, at the start. `kernel_callees.py` could
turn such variables into arguments of its copies, with the PSy-layer passing
their values. That covers 54 kernels at once. `!$acc declare` in the module is
less work, but only helps nvfortran. Neither has been tried.

### 3. Work arrays that kernels pass on

Storing neighbouring columns next to each other made C192 22% faster. An array
that a kernel passes to another routine still has the old order, because the
routine expects a column in one piece. In GungHo that is 181 of 1048 uses, many
of them in the FFSL transport kernels. Look at them if the profile says so. The
build log says "keeps its levels together" for each.

### 4. Physics

The dynamical core is only part of the atmosphere. JULES, Socrates, UKCA, CASIM
and the UM physics have not been touched and have no GPU version here. In an
earlier trial that only generated code, 32 of 94 kernels of the physics
interface could be marked for the GPU, but no main scheme and none of the 16 of
JULES. Take one scheme at a time, and ask the Met Office, STFC and the Bureau
of Meteorology first what they are porting (through Jorge).

## Known problems

- GungHo's example stops in its first step on 2 or 3 ranks with
  `panel_edge_treatment='remapping'`, on the CPU too and with the unmodified
  lfric_core. 1 and 6 ranks work. The cause is not known and it has not been
  reported. The test uses `none` on 2 to 5 ranks, so its 2-GPU times cannot be
  compared with the others.
- The script does not compare the answers of the C48 and C96 runs of GungHo.
- YAXT 0.12.2.2 sends wrong data with `irecv_isend_ddt_packed` unless
  `yaxt_send_displacement.patch` is applied. The script does this. Never use
  that method with another build of YAXT. Not reported.
- Two nvfortran bugs have small reproducers here. They are issues 487 and 488 in
  `JorgeG94/roundabout`, and have not been sent to NVIDIA.
- `simple_diffusion`'s own example gives NaN. The test changes its coordinate
  settings to those of the rose-stem test.
- A change to a file in `infrastructure/build/psyclone` does not rebuild the
  generated code. The test script starts afresh each time; `make` by hand does
  not.
