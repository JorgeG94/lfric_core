#!/usr/bin/env bash
##############################################################################
# (c) Crown copyright 2026 Met Office. All rights reserved.
# The file LICENCE, distributed with this code, contains details of the terms
# under which the code may be used.
##############################################################################
# Builds and runs LFRic's first GPU tests. See README.md in this directory.
#
#   run_gpu_tests.sh halo    exchange one field between GPUs with YAXT
#   run_gpu_tests.sh model   run simple_diffusion with "do concurrent" on the
#                            GPU and compare it with the CPU
#   run_gpu_tests.sh all     both
#
# Settings, as environment variables:
#   WORK         where to build                 (default: ./gpu-test-work)
#   GPU_ARCH     nvfortran GPU target, e.g. cc80 (default: the node's own GPU)
#   MPICC, MPIFC MPI compiler wrappers          (default: mpicc, mpif90)
#   MPIRUN       how to start MPI programs      (default: mpirun)
#   RANKS        ranks for the halo test        (default: 2)
#   YAXT_SRC     unpacked YAXT source           (default: downloaded)
#   YAXT_DIR     an installed YAXT to use instead of building one
#   YAXT_PATCH   set to 0 to build YAXT as shipped, with its slow GPU packing
#   JOBS         parallel build jobs            (default: 8)
#   MODEL_VARIANTS GPU builds of the model test   (default: dc; "dc acc" also
#                runs OpenACC, which uses the same PSyclone script)
#   CHECK_ON_CPU set to 1 to try the script with GNU compilers and no GPU
##############################################################################
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CORE=$(cd "$HERE/../.." && pwd)
mkdir -p "${WORK:-gpu-test-work}"
WORK=$(cd "${WORK:-gpu-test-work}" && pwd)
MPICC=${MPICC:-mpicc}
MPIFC=${MPIFC:-mpif90}
MPIRUN=${MPIRUN:-mpirun}
RANKS=${RANKS:-2}
JOBS=${JOBS:-8}
CHECK_ON_CPU=${CHECK_ON_CPU:-0}
YAXT_PATCH=${YAXT_PATCH:-1}
MODEL_VARIANTS=${MODEL_VARIANTS:-dc}

YAXT_VERSION=0.12.2.2
YAXT_URL=https://github.com/pism/yaxt-mirror/archive/v$YAXT_VERSION.tar.gz
YAXT_SHA256=79cbd6f085d0694b5c29e0a22219caff516e5f7db3dd813eabe08c830dc1cdec

die() { echo "ERROR: $*" >&2; exit 1; }
need() { command -v "$1" > /dev/null || die "'$1' is not on PATH. $2"; }

# Runs a command with its output in a log file.
logged() {
  local log=$1; shift
  echo "  $(basename "$log")"
  "$@" > "$log" 2>&1 || { tail -n 30 "$log" >&2; die "see $log"; }
}

if [ "$CHECK_ON_CPU" = 1 ]; then
  ACC=() ; TEST_FLAGS=()
else
  "$MPIFC" --version 2>&1 | grep -qi nvfortran || die "$MPIFC is not nvfortran"
  "$MPICC" --version 2>&1 | grep -qi "nvc " || die "$MPICC is not nvc"
  # Explicit copies only: nothing reaches the GPU unless the code sends it.
  ACC=(-acc=gpu "-gpu=${GPU_ARCH:+$GPU_ARCH,}mem:separate")
  TEST_FLAGS=("${ACC[@]}" -cuda)
fi

##############################################################################
build_yaxt() {
  if [ -n "${YAXT_DIR:-}" ]; then return; fi
  local kind=yaxt
  [ "$YAXT_PATCH" = 1 ] || kind=yaxt-as-shipped
  YAXT_DIR=$WORK/$kind
  if [ -e "$YAXT_DIR/done-2" ]; then return; fi
  echo "Building YAXT in $WORK/$kind-build"
  need autoreconf "Load autoconf, automake and libtool."
  if [ -z "${YAXT_SRC:-}" ]; then
    YAXT_SRC=$WORK/yaxt-mirror-$YAXT_VERSION
    if [ ! -d "$YAXT_SRC" ]; then
      [ -e "$WORK/yaxt.tar.gz" ] ||
        curl -fsSL -o "$WORK/yaxt.tar.gz" "$YAXT_URL" ||
        die "cannot download YAXT. Fetch $YAXT_URL elsewhere, as $WORK/yaxt.tar.gz"
      echo "$YAXT_SHA256  $WORK/yaxt.tar.gz" | sha256sum -c --quiet - ||
        die "$WORK/yaxt.tar.gz is not the expected file"
      tar -xzf "$WORK/yaxt.tar.gz" -C "$WORK"
    fi
  fi
  # Work on a copy, so that the source given is not changed.
  local src=$WORK/$kind-src
  rm -rf "$YAXT_DIR" "$src"; cp -r "$YAXT_SRC" "$src"
  if [ "$YAXT_PATCH" = 1 ]; then
    need patch "Install it, or set YAXT_PATCH=0."
    logged "$WORK/$kind-patch.log" \
      patch --batch --forward -d "$src" -p1 -i "$HERE/yaxt_parallel_pack.patch"
  fi
  [ -e "$src/configure" ] ||
    (cd "$src" && logged "$WORK/$kind-autoreconf.log" autoreconf -i)

  local cppflags=${CPPFLAGS:-}
  if [ "$CHECK_ON_CPU" != 1 ]; then
    # YAXT includes its GPU support only if it can find cuda.h.
    local cuda_h
    cuda_h=$(find -L ${CUDA_HOME:+"$CUDA_HOME"} \
                  "$(dirname "$(command -v nvfortran)")/../.." \
                  -path '*include/cuda.h' -print -quit 2> /dev/null || true)
    [ -n "$cuda_h" ] || die "cannot find cuda.h. Set CUDA_HOME."
    cppflags="$cppflags -I$(dirname "$cuda_h")"
    # nvfortran 26.9 cannot compile code that uses the module "yaxt" when that
    # module re-exports an abstract interface (see nvfortran_reexport.f90).
    # This makes YAXT write those interfaces out in full.
    export acx_cv_fc_abstract_interface=no
  fi

  rm -rf "$WORK/$kind-build"; mkdir -p "$WORK/$kind-build"
  # LFRic numbers points with 64-bit integers, hence --with-idxtype=long.
  (cd "$WORK/$kind-build" &&
     logged "$WORK/$kind-configure.log" "$src/configure" \
       --prefix="$YAXT_DIR" --with-idxtype=long \
       --disable-shared --enable-static --without-regard-for-quality \
       CC="$MPICC" FC="$MPIFC" CPPFLAGS="$cppflags" \
       CFLAGS="-O2 ${ACC[*]}" FCFLAGS="-O2 ${ACC[*]}" LDFLAGS="${ACC[*]}" &&
     logged "$WORK/$kind-make.log" make -j "$JOBS" &&
     logged "$WORK/$kind-install.log" make install)
  if [ "$CHECK_ON_CPU" != 1 ]; then
    grep -q "define HAVE_CUDA 1" "$WORK/$kind-build/include/config.h" ||
      die "YAXT was built without CUDA support. See $WORK/$kind-configure.log"
  fi
  touch "$YAXT_DIR/done-2"
}

##############################################################################
halo_test() {
  build_yaxt
  echo "Building the halo test"
  logged "$WORK/halo-build.log" "$MPIFC" -O2 "${TEST_FLAGS[@]}" \
    -I"$YAXT_DIR/include" -o "$WORK/halo_gpu_test" "$HERE/halo_gpu_test.F90" \
    -L"$YAXT_DIR/lib" -Wl,-rpath,"$YAXT_DIR/lib" -lyaxt -lyaxt_c
  # The exchange method of YAXT that can pack and unpack on a GPU.
  export XT_CONFIG_DEFAULT_EXCHANGE_METHOD=irecv_isend_ddt_packed
  local size
  for size in "32 32" "128 128" "512 512"; do
    echo "--------------------------------------------------------------------"
    # shellcheck disable=SC2086
    $MPIRUN -n "$RANKS" "$WORK/halo_gpu_test" $size 70 100 ||
      die "the halo test failed. A crash in the 'from GPU memory' step usually
       means that MPI is not GPU-aware (with Open MPI, look for
       mpi_built_with_cuda_support in the output of 'ompi_info --all')"
  done
}

##############################################################################
build_model() {
  local name=$1 script=$2 offload=$3 extra_ldflags=${4:-}
  # The directives setting changes flags as well as source, so start afresh.
  rm -rf "$WORK/model-$name" "$WORK/model-$name-bin"
  (cd "$CORE/applications/simple_diffusion" &&
     export NO_XIOS=1 PROFILE=fast-debug FC=$MPIFC LDMPI=$MPIFC \
            FPP="${FPP:-cpp -traditional-cpp}" CXX="${CXX:-g++}" \
            WORKING_DIR="$WORK/model-$name" BIN_DIR="$WORK/model-$name-bin" \
            PSYCLONE_TRANSFORMATION=$script LFRIC_OFFLOAD_DIRECTIVES=$offload \
            FFLAGS="-I$YAXT_DIR/include $(nf-config --fflags) ${GPU_ARCH:+-gpu=$GPU_ARCH}" \
            LDFLAGS="-L$YAXT_DIR/lib -Wl,-rpath,$YAXT_DIR/lib $(nf-config --flibs) ${GPU_ARCH:+-gpu=$GPU_ARCH} $extra_ldflags" &&
     logged "$WORK/model-$name.log" make -j "$JOBS" build)
}

run_model() {
  local name=$1 dir=$WORK/model-$1-run
  rm -rf "$dir"; mkdir -p "$dir"
  cp "$CORE"/applications/simple_diffusion/example/{configuration.nml,mesh_C24.nc} "$dir"
  # Without XIOS there is no output. The coordinate settings are those of the
  # rose-stem test: with the ones in the example the answer becomes NaN.
  sed -i -e "s/use_xios_io *=.*/use_xios_io = .false./" \
         -e "s/write_diag *=.*/write_diag = .false./" \
         -e "s/coord_space=.*/coord_space='Wchi'/" \
         -e "s/coord_system=.*/coord_system='xyz'/" "$dir/configuration.nml"
  # One thread, so that the random initial field is the same in every run.
  # NVCOMPILER_ACC_NOTIFY=1 logs every loop that is launched on the GPU.
  local t0 t1
  t0=$(date +%s.%N)
  (cd "$dir" &&
     export OMP_NUM_THREADS=1 NVCOMPILER_ACC_NOTIFY=1 &&
     logged "$WORK/model-$name-run.log" $MPIRUN -n 1 \
       "$WORK/model-$name-bin/simple_diffusion" configuration.nml)
  t1=$(date +%s.%N)
  printf '  %s run: %.2f s\n' "$name" "$(echo "$t1 - $t0" | bc)"
}

model_test() {
  build_yaxt
  need psyclone "Install PSyclone 3.3.1."
  need rose_picker "Install rose-picker."
  need nf-config "Load NetCDF-Fortran built with the same compiler."
  local v launches
  echo "Building simple_diffusion for the CPU, then for the GPU: $MODEL_VARIANTS"
  # YAXT is built with OpenACC, so the CPU build links its runtime too. The
  # model code itself is still compiled without any offload.
  build_model cpu nci-gadi "" "${ACC[0]:-}"
  for v in $MODEL_VARIANTS; do build_model "$v" gpu "$v"; done
  echo "Running"
  run_model cpu
  for v in $MODEL_VARIANTS; do run_model "$v"; done
  for v in $MODEL_VARIANTS; do
    echo "--------------------------------------------------------------------"
    echo "$v against the CPU"
    if [ "$CHECK_ON_CPU" != 1 ]; then
      launches=$(grep -c "launch CUDA kernel" "$WORK/model-$v-run.log" || true)
      echo "Loops launched on the GPU: $launches"
      [ "$launches" -gt 0 ] || die "nothing ran on the GPU"
    fi
    python3 -I "$HERE/compare_checksums.py" \
      "$WORK"/model-{cpu,$v}-run/simple_diffusion-checksums.txt
  done
}

##############################################################################
case "${1:-}" in
  halo)  halo_test ;;
  model) model_test ;;
  all)   halo_test; model_test ;;
  *)     sed -n '8,25p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
