# First GPU tests

`run_gpu_tests.sh` builds and runs two tests on an NVIDIA GPU node.

    cd <somewhere with a few GB of space>
    <lfric_core>/infrastructure/gpu-test/run_gpu_tests.sh halo
    <lfric_core>/infrastructure/gpu-test/run_gpu_tests.sh model

Everything is built under `./gpu-test-work`, with one log file per step. The
settings (GPU type, MPI wrappers, number of ranks) are listed at the top of the
script. The script does not install anything.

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

Two changes are made to how YAXT is built:

- nvfortran 26.5 and 26.9 cannot compile programs that use YAXT's module in its
  default form, so YAXT is configured with `acx_cv_fc_abstract_interface=no`.
  `nvfortran_reexport.f90` is a small reproducer.
- `yaxt_parallel_pack.patch` makes YAXT share the packing of a message between
  GPU threads. `YAXT_PATCH=0` builds YAXT without it, for comparison.

Between two V100s, with the patch, an exchange from GPU memory took about 0.1 ms
at all three sizes. Without it, it took between 1.5 and 26.5 ms.

The CPU path copies the whole field to the CPU and back, not only the points
that are exchanged, so its time grows with the field and not with the halo.

`halo_gpu_test.F90` does not use the LFRic library, so this test needs neither
PSyclone nor NetCDF.

## `model`: `do concurrent` against the CPU

`simple_diffusion` is built twice, for the CPU and with `do concurrent` for the
GPU. Both are run on one rank, and the final checksums must agree to a relative
difference of 1e-12. The script also checks that loops were launched on the GPU.

In addition to the above it needs one GPU, PSyclone 3.3.1, rose-picker, Jinja2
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

On one V100, with nvfortran 26.9 (`GPU_ARCH=cc70`), the `dc` and `acc` builds
both launched 1213 loops on the GPU and matched the CPU to a relative
difference of 1.2e-14. The runs took 1.9 s (CPU), 2.7 s (`dc`) and 2.6 s
(`acc`); the C24 mesh is too small for the GPU to pay off.

## Using `do concurrent` in an application

Set `LFRIC_OFFLOAD_DIRECTIVES` to `dc` and use the `gpu` optimisation script:

    make build PSYCLONE_TRANSFORMATION=gpu LFRIC_OFFLOAD_DIRECTIVES=dc

`acc` (OpenACC) and `omp` (OpenMP offload) use the same script. The application
needs an `optimisation/gpu/psykal/global.py`; see the one in
`applications/simple_diffusion`. The work is done in
`infrastructure/build/psyclone/gpu_offload.py` and `do_concurrent.py`.

Limits at present:

- `dc` uses managed memory, like `acc` and `omp`. Explicit data transfers are
  still to be written.
- LFRic's own halo exchange still goes through the CPU.
- A kernel that calls other routines, or that PSyclone cannot analyse, stays on
  the CPU, where it uses OpenMP threads.

## Without a GPU

`CHECK_ON_CPU=1` runs both tests with GNU compilers. That checks the script and
the generated code, but nothing about GPUs.
