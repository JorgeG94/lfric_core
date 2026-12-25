# Handover: LFRic on GPUs

Written 2026-12-25 for whoever continues on the GPU node. `README.md` in this
directory explains the tests and how the code works; this file says where the
work stands and what to do next. Delete it before offering any of this upstream.

The goal is a complete atmosphere model on GPUs soon, and after that finding
out how to give the work back to the Met Office.

## Where the code is

| repository | branch | what it has |
|---|---|---|
| `JorgeG94/lfric_core` | `feat/gungho-explicit-copies` | everything; start here |
| `JorgeG94/lfric_apps` | `feat/gungho-explicit-copies` | everything; the two belong together |

There are no pull requests. In lfric_core these branches are stages of the same
line of work, all contained in the one above: `feat/do-concurrent-gpu-backend`,
`feat/gpu-kernels-with-helpers`, `feat/gungho-gpu-test`,
`feat/gpu-work-array-layout`. In lfric_apps it is
`feat/gpu-optimisation-scripts`. Leave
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

Tested on two V100s with nvfortran 26.9, at afbab90 (the older branches):

- `data`, `model`, `speed` and `gungho` pass. `halo` last ran at an earlier
  commit, and `model` on two ranks uses the same exchange.
- `simple_diffusion` with explicit copies (`dc`) takes 10.5 ms per step on C192
  with one V100, against 29.6 ms on 18 CPU cores. No field is copied during a
  step.
- GungHo, the whole dynamical core, gives the right answers with managed memory
  (`dc_managed`), but one V100 takes three times as long as 18 CPU cores (6.8 s
  against 2.3 s per step on C96).

## What is new, and only tested without a GPU

The V100s went down on 2026-12-25. Everything in this section was written after
that and has only been built with GFortran.

GungHo now makes its copies explicitly. With `dc_emulated`, which gives the "GPU"
its own memory, C16 gives the same bits as with `dc_managed`, where a copy cannot
be missing: 2 steps on 1 and 6 ranks, 10 steps on 2 ranks. Both agree with the
CPU to 4e-11.

A time step on C16 copied 82 MB before and copies 0.05 MB now.

- The hand-written loops of lfric_apps copy the fields that they use.
- The iterative solver cloned its fields with `allocate(..., source=x)`, which
  creates them on the CPU only. So 16 MB per step went to the GPU for values that
  are overwritten at once. It uses `duplicate` now. The answers of the CPU build
  are unchanged.
- Three things still copied fields in every time step (364 copies and 65 MB on
  C16). They run on the GPU now:
  - *Remapping at the edges of the cube's faces*: PSyclone generates the loop in
    a GPU build. PSyclone 3.3 mixes up two of its arguments, see "What is changed
    in kernels" in README.md. The CPU build keeps the hand-written loop.
  - *The two Helmholtz operators*: PSyclone cannot give a kernel the numbers of
    the neighbouring cells, which is why these loops were written by hand. Now a
    field holds them (`get_cell_neighbours` in `solver_constants_mod`), and two
    small kernels (`*_operator_cells_kernel_mod`) read them and call the original
    ones. The CPU build uses these too, and gives the same bits as before.
  - *`dg_convert_hdiv_native_kernel`*, which reads variables of
    `sci_chi_transform_mod`.
- Kernels can use variables of modules (`module_variables.py`). With that, 59
  kernels stay on the CPU, and it was 109.
- `gungho_model` and `solver` generate their namelist modules before they run
  PSyclone. In a fresh build it could not look into them before.

## Next steps, in order

### 1. Run GungHo on the GPU with explicit copies

    APPS=<lfric_apps> CPU_RANKS="6 18" run_gpu_tests.sh data
    APPS=<lfric_apps> CPU_RANKS="6 18" run_gpu_tests.sh model
    APPS=<lfric_apps> CPU_RANKS="6 18" run_gpu_tests.sh gungho

`gungho` builds and compares `dc` and `dc_managed`, prints how much a time step
copies, and times both on C48 and C96. For each kernel that nvfortran refuses,
look first at what is new: extra arguments that hold variables of modules
(`..._copy` in the PSy-layer), and kernels that were on the CPU until now.

The numbers to compare with, from before this, are in README.md: 6804 ms per
step on C96 with managed memory, against 2278 ms on 18 CPU cores.

If the answers differ in `dc` but not in `dc_managed`, a copy is missing.
`dc_emulated` finds those with GFortran:

    CHECK_ON_CPU=1 GUNGHO_SIZES="" GUNGHO_VARIANTS="dc dc_managed" \
        run_gpu_tests.sh gungho

A pointer passed to a `target, contiguous` dummy argument is copied by
nvfortran, which makes `c_loc` wrong (fixed in `device_array`, 8fc2639).

Then profile one C96 step (`nsys profile --stats=true`). Managed memory was the
suspect for the slow runs: `simple_diffusion` on C192 takes 155 ms with it and
10.5 ms without. But nobody has profiled GungHo, so the kernels may be slow too.

### 2. Kernels that stay on the CPU

None of the 59 runs in a time step of the baroclinic wave. Most of them only run
during set-up. Other configurations use some in each step. The reasons:

| kernels | reason |
|---|---|
| 22 | `matmul` or `dot_product` of an expression, for example of another `matmul` or a `transpose` |
| 16 | log a message, or call a routine that does (`alert_unit`) |
| 5 | allocate arrays |
| 16 | others, up to three each |

The first group needs its operands copied to local arrays, as
`_simplify_operands` in `gpu_offload.py` does for the simplest cases.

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
- PSyclone 3.3 passes the depth of a stencil and of a halo loop in the wrong
  order if a kernel has both. `_correct_depths` in `gpu_offload.py` corrects it.
  Not reported.
- `simple_diffusion`'s own example gives NaN. The test changes its coordinate
  settings to those of the rose-stem test.
- A change to a file in `infrastructure/build/psyclone` does not rebuild the
  generated code. The test script starts afresh each time; `make` by hand does
  not.
