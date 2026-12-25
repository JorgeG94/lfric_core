# First GPU tests

`run_gpu_tests.sh` builds and runs its tests on an NVIDIA GPU node.

    cd <somewhere with a few GB of space>
    <lfric_core>/infrastructure/gpu-test/run_gpu_tests.sh data
    <lfric_core>/infrastructure/gpu-test/run_gpu_tests.sh halo
    <lfric_core>/infrastructure/gpu-test/run_gpu_tests.sh model

Everything is built under `./gpu-test-work`, with one log file per step. The
settings (GPU type, MPI wrappers, number of ranks) are listed at the top of the
script. The script does not install anything.

## `data`: copies between the CPU and the GPU

A small program that checks `device_data_mod`, the module that keeps copies of
LFRic's arrays on the GPU, and the memory that `kernel_work_mod` gives to
kernels (see "Work arrays of kernels"). It needs one GPU and `nvfortran`, and
takes seconds, so run it first. The two copies of each array are given
different values, so a copy that does not happen, or that should not have, is
noticed.

## `halo`: exchange a field from GPU memory

Two MPI ranks exchange the halo of one field in three ways: through the CPU,
straight from GPU memory, and from GPU memory with a start and a finish, as
LFRic does. YAXT, the library LFRic uses for its halos, does the packing. The
CPU copy of the field is filled with a wrong value first, so an exchange that
silently uses it fails. Every value is checked, and the three ways are timed on
three field sizes.

The test copies data to the GPU explicitly and does not use managed or unified
memory.

It needs:

- a node with two GPUs, and one rank per GPU
- NVHPC (tested with 26.9)
- a GPU-aware MPI, with wrappers for `nvfortran` and `nvc`
- autoconf, automake, libtool and patch, to build YAXT 0.12.2.2, which is downloaded
  (set `YAXT_SRC` if the node has no internet access)

Three changes are made to how YAXT is built:

- nvfortran 26.5 and 26.9 cannot compile programs that use YAXT's module in its
  default form, so YAXT is configured with `acx_cv_fc_abstract_interface=no`.
  `nvfortran_reexport.f90` is a small reproducer.
- `yaxt_send_displacement.patch` corrects the data that YAXT sends. When the
  points of a message are contiguous, the exchange method that packs on the GPU
  (`irecv_isend_ddt_packed`) sends the start of the field instead. This happens
  on the CPU as well, and it crashed `simple_diffusion` on two ranks. **LFRic
  must not be run with that method and an unpatched YAXT.** The `halo` test does
  not have such messages, so it did not show this.
- `yaxt_parallel_pack.patch` makes YAXT share the packing of a message between
  GPU threads. `YAXT_PATCH=0` builds YAXT without this one, for comparison.

Between two V100s, with the patch, an exchange from GPU memory took about 0.1 ms
at all three sizes. Without it, it took between 1.5 and 26.5 ms.

The CPU path copies the whole field to the CPU and back, not only the points
that are exchanged, so its time grows with the field and not with the halo.

`halo_gpu_test.F90` does not use the LFRic library, so this test needs neither
PSyclone nor NetCDF.

## `model`: `do concurrent` against the CPU

`simple_diffusion` is built for the CPU and with `do concurrent` for the GPU.
Both are run for 300 time steps, on one rank and then on two with a GPU each
(`MODEL_RANKS`), and the final checksums must agree to a relative difference of
1e-12. On two ranks the halos are exchanged straight from GPU memory, and then
once more through the CPU (`LFRIC_GPU_HALO=cpu`).

The GPU has its own memory in the `dc` build, and all copies are explicit. For
each run the script prints

- how many arrays LFRic created on the GPU and copied each way in the whole run;
- what the NVIDIA runtime launched and copied in one time step. This is the
  difference between a run of 20 steps and one of 10, divided by 10, so set-up
  is not included. LFRic asks for no copies during a time step. Large copies
  here are ones that the compiler added by itself.

In addition to the above it needs PSyclone 3.3.1, rose-picker, Jinja2
and a NetCDF-Fortran built with `nvfortran`. The Python tools can go in an
environment of their own, which has no compilers to get in the way:

    conda create -p ./lfric-tools -c conda-forge python=3.12 pip rose-picker
    ./lfric-tools/bin/pip install psyclone==3.3.1
    export PATH=$PWD/lfric-tools/bin:$PATH

rose-picker is not on PyPI. Without conda, install it from its repository:

    python3 -m venv ./lfric-tools
    ./lfric-tools/bin/pip install psyclone==3.3.1 jinja2 \
        git+https://github.com/MetOffice/rose_picker@2026.11.1

`MODEL_VARIANTS="dc acc"` also builds and runs the model with OpenACC, which
uses the same PSyclone script, and compares it with the CPU in the same way.
That tells a problem with `do concurrent` from one with the GPU in general.

YAXT is built with OpenACC, so the CPU build of the model links the OpenACC
runtime as well. The model code in that build is compiled without offload.

nvfortran 26.9 builds a wrong table of type-bound procedures for
`local_mesh_collection_type`: the two bindings after its generic pointed at
procedures of `global_mesh_collection_type`, so the model crashed at start-up
when a temporary of the type was finalised. The generic now comes after the
last specific binding, which avoids it. `nvfortran_binding_table.f90` is a
small reproducer; 26.5 is not affected.

Two V100s, nvfortran 26.9 (`GPU_ARCH=cc70`), 300 time steps, all in agreement
with the CPU to 1.2e-14 (one rank) and 3.6e-15 (two ranks):

| ranks | CPU | `dc` | `dc_managed` | `acc` |
|---|---|---|---|---|
| 1 | 1.89 s | 2.31 s | 2.66 s | 2.63 s |
| 2 | 1.78 s | 2.34 s | 2.70 s | 2.67 s |

In `dc`, no field was copied during a time step. What the compiler copied by
itself was array descriptors, scalars and the results of reductions, at most 176
bytes each. The times include set-up, and the C24 mesh is too small for the GPU
to pay off or for the way halos are exchanged to matter.

## `speed`: time steps on larger meshes

    CPU_RANKS="1 24" MODEL_VARIANTS="dc dc_managed" \
        <lfric_core>/infrastructure/gpu-test/run_gpu_tests.sh speed

`simple_diffusion` is built with full optimisation (`PROFILE=production`) and
run on cubed-sphere meshes that the script generates. The time of a step is taken
from the log, without set-up and without the first ten steps. It includes the
minimum and maximum of two fields, which the model logs every step. The GPU runs
are compared with a CPU run on the same number of ranks, if there is one.

For a fair comparison, include in `CPU_RANKS` a number of ranks that fills the
node's CPUs. It must be 1, 2, 3 or a multiple of 6.

Milliseconds per step with 70 levels, V100s, nvfortran 26.9 and one rank per CPU
core. All GPU runs agree with the CPU to 2.3e-14. The first two GPU columns are
from afbab90 and 6b7e2fe, which store work arrays in a different order (see
"Work arrays of kernels"). The others are from 6b7e2fe.

| mesh | CPU, 1 rank | CPU, 18 ranks | `dc`, 1 GPU | `dc`, old order | `dc`, 2 GPUs, old order | `dc_managed`, 1 GPU |
|---|---|---|---|---|---|---|
| C24 | 1.73 | 0.24 | | 0.54 | 0.51 | 3.67 |
| C96 | 38.4 | 7.28 | 2.96 | 3.35 | 1.46 | 40.3 |
| C192 | 278 | 29.6 | 10.5 | 13.3 | 6.99 | 155 |

With 70 levels on one GPU, LFRic's arrays need about 1.5 GB of GPU memory for
C96, 6 GB for C192 and 24 GB for C384 (55,296, 221,184 and 884,736 columns). One
rank needs about twice that much memory on the CPU.

## `gungho`: the dynamical core

    APPS=<lfric_apps> \
        <lfric_core>/infrastructure/gpu-test/run_gpu_tests.sh gungho

GungHo is built from a copy of lfric_apps, for the CPU and for the GPU. Both run
the baroclinic wave of `gungho_model`'s example (C16, 30 levels) for 10 time
steps, on one rank and then on two (`MODEL_RANKS`), and the checksums of
density, potential temperature and wind are compared.

The checksums may differ by 1e-9 (`GUNGHO_TOLERANCE`), and not by 1e-12 as in
the `model` test. GungHo solves for the pressure in 32-bit numbers and stops
iterating early, so rounding shows much more. Relative differences between CPU
runs, C16, one rank, GFortran, without and with fused multiply-add
(`fast-debug` against `production` with `-mfma`):

| time steps | density | potential temperature | wind |
|---|---|---|---|
| 2 | 3.0e-12 | 4.2e-12 | 9.9e-11 |
| 10 | 2.1e-12 | 6.1e-12 | 3.2e-10 |

The GPU version compiled by GFortran differs from the CPU version by up to
4e-11, because `matmul` is replaced by loops. Without a GPU, `dc_emulated` and
`dc_managed` run the same code, one with separate memory and one without, and
their answers are identical. A difference between them means a missing copy.

On 2 to 5 ranks the test sets `panel_edge_treatment` to `none`. With the
`remapping` of the example, GungHo stops in its first time step on 2 or 3 ranks
("The Watkins algorithm failed"). It does so on the CPU as well, and without any
of the changes for GPUs. 1 and 6 ranks are fine. Do not compare times of such a
run with those of others.

The build needs PyYAML as well as the tools listed for `model`. It fetches a
description of settings from the public JULES repository
on GitHub, so it needs internet access.

The script then prints how many loops one time step launches on the GPU. Then
it builds GungHo with full optimisation (`PROFILE=production`) and times it on
C48 and C96 (`GUNGHO_SIZES`), on the CPU (`CPU_RANKS`) and on the GPU. The time
step gets shorter as the mesh gets finer. The first three steps are left out of
the times.

Both the version with explicit copies (`dc`) and the one with managed memory
(`dc_managed`) are built. `dc` has not run on a GPU yet. In a check without one,
a time step copies no field. Some small tables, 0.05 MB in all on C16, are
allocated in every step and so are copied every time.

59 of about 315 kernels stay on the CPU. None of them runs in a time step of
this example. The build logs (`model-gungho-*.log`) list them ("CPU kernel").

Before explicit copies, at afbab90 on V100s with nvfortran 26.9, the C16 answers agree with the CPU to
1.8e-11 (one rank) and 6.8e-11 (two ranks), and a time step launches 3197 loops
on the GPU. Milliseconds per step, 30 levels:

| mesh | CPU, 6 ranks | CPU, 18 ranks | `dc_managed`, 1 GPU | `dc_managed`, 2 GPUs (not comparable) |
|---|---|---|---|---|
| C48 | 1104 | 526 | 1744 | 1019 |
| C96 | 4353 | 2278 | 6804 | 2683 |

`HANDOVER.md` says what to do about this.

XIOS is not needed. With `NO_XIOS=1` the `lfric-xios` component is built with
the modules in `components/lfric-xios/stand-in` in place of the library. Such a
program runs with `use_xios_io=.false.` and stops if it is asked to read or
write through XIOS. No module files of a real XIOS may be in a directory that
`FFLAGS` names.

## Using `do concurrent` in an application

Set `LFRIC_OFFLOAD_DIRECTIVES` to `dc` and use the `gpu` optimisation script:

    make build PSYCLONE_TRANSFORMATION=gpu LFRIC_OFFLOAD_DIRECTIVES=dc

Other values:

- `dc_managed`, `dc_uniform`: the same with managed or unified memory, and
  without the explicit copies.
- `dc_emulated`: for GFortran. Other memory on the CPU stands in for the GPU's,
  so a missing copy gives a wrong answer without a GPU.

`acc` (OpenACC) and `omp` (OpenMP offload) use the same script. The application
needs an `optimisation/gpu/psykal/global.py`; see the one in
`applications/simple_diffusion`. The work is done in
`infrastructure/build/psyclone/gpu_offload.py` and the modules it imports.

Limits at present:

- `acc` and `omp` still use managed memory.
- Fields that are read or written outside the PSy-layer need a call before or
  after. This is done for lfric_core and for GungHo in lfric_apps, not for the
  physics.
- With `acc` and `omp`, sums over a field (inner products, for example) are done
  on the CPU. With `do concurrent` they run on the GPU.
- `acc` and `omp` do not move work arrays (see below).
- With `acc` and `omp`, a kernel stays on the CPU, where it uses OpenMP threads,
  if it or a routine that it calls uses variables of a module. With any backend
  it does if PSyclone cannot analyse it. The build log gives the reason ("CPU
  kernel").
- PSyclone looks up the variables in the generated namelist modules, so an
  application's makefile has to generate those before it runs PSyclone, as the
  one of `gungho_model` does.

## How the data gets to the GPU

`infrastructure/source/utilities/device_data_mod.F90` explains this in full.
There is one rule: once an array has been copied to the GPU, the GPU copy is the
right one, and until then the CPU copy is. There are no flags to keep up to date.

- PSyclone puts `device_use` before every loop on the GPU, for each array in it.
  The first call copies the array and later ones do nothing. Loops that stay on
  the CPU copy their fields back first, and return what they changed.
- Fields are created on the GPU when they are initialised, and removed when they
  are finalised.
- Code outside the PSy-layer calls `update_host` on a field's proxy before it
  uses the data, and `update_device` after changing it.
- The halo exchange gives YAXT the GPU address of the field. This needs a
  GPU-aware MPI, and `XT_CONFIG_DEFAULT_EXCHANGE_METHOD=irecv_isend_ddt_packed`
  to pack the messages on the GPU.

## What is changed in kernels

The source of the kernels stays as it is. PSyclone changes the copies that it
puts in the PSy-layer:

- The routines that a kernel calls are copied too, and marked for the GPU
  (`kernel_callees.py`).
- A pointer that chooses between two arrays becomes a `merge` of the two,
  because "do concurrent" does not allow it (`kernel_pointers.py`).
- `matmul` and `dot_product` become loops.
- Work arrays become arguments, as the next section explains.
- With `do concurrent`, so do variables of modules, such as the settings of a
  namelist (`module_variables.py`). The PSy-layer copies the variable just
  before the loop and passes the copy. The variable has to be public, and a
  number, a logical or an array of fixed size.

One correction is not about GPUs. If a kernel has a stencil whose depth is a
variable and also a loop into the halo, PSyclone 3.3 passes these two depths in
one order and declares them in the other. Both are integers, so the compiler
does not notice. `gpu_offload.py` puts them in the right order, and stops with
an error for other versions of PSyclone, until somebody has checked them.
GungHo's `panel_edge_remap_kernel_type` is such a kernel. The CPU build uses
the hand-written loop instead (`loops_on_gpu` in `device_data_mod`).

## Work arrays of kernels

Many kernels have a local array with one value per level. The number of levels
is known only at run time, so on a GPU nvfortran makes every column allocate
such an array while the loop runs. That is slow, and the heap it uses (8 MB) is
too small: `simple_diffusion` stopped with "DEVICE FORTRAN AUTO ALLOCATION
FAILED" on C96 with 70 levels.

`infrastructure/build/psyclone/work_arrays.py` moves these arrays out of the
loop without a change to the kernels' source. PSyclone gives the kernel a copy
in which they are arguments, and does the same for the routines that it calls.
Each column gets its own part of memory that
`infrastructure/source/utilities/kernel_work_mod.F90` allocates once. Loops
that would need too much memory work on one batch of columns after another. The
limit is 512 MB for each rank; set `LFRIC_GPU_WORK_MB` to change it.

Within that memory, the values of all columns at one level are next to each
other. GPU threads that work on neighbouring columns can then fetch them
together. When each column had its part in one piece, `simple_diffusion` took
3.27 ms per step on C96 and 13.3 ms on C192 (one V100, 70 levels). Now it takes
2.96 and 10.5 ms, against 2.7 and 9.5 ms with a kernel that needs no array.
An array that a kernel passes on to another routine still has each
column in one piece; the build log says "keeps its levels together". To compare,
build with `LFRIC_GPU_WORK_LAYOUT=levels`, which does this for all arrays.

The build log lists the arrays that were moved ("Moved out of") and those that
were not ("Work array", with the reason).

## Without a GPU

`CHECK_ON_CPU=1` runs the tests with GNU compilers. The `data` and `model` tests
then use other CPU memory in place of the GPU's (`dc_emulated`). That finds
missing copies, but says nothing about GPUs or `nvfortran`.
