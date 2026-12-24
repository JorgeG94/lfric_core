#!/usr/bin/env bash
##############################################################################
# (c) Crown copyright 2026 Met Office. All rights reserved.
# The file LICENCE, distributed with this code, contains details of the terms
# under which the code may be used.
##############################################################################
# Builds and runs LFRic's first GPU tests. See README.md in this directory.
#
#   run_gpu_tests.sh data    copy arrays between the CPU and one GPU
#   run_gpu_tests.sh halo    exchange one field between GPUs with YAXT
#   run_gpu_tests.sh model   run simple_diffusion with "do concurrent" on the
#                            GPU and compare it with the CPU
#   run_gpu_tests.sh all     the three above
#   run_gpu_tests.sh speed   time the model's time steps on larger meshes, on
#                            the CPU and on the GPU
#
# Settings, as environment variables:
#   WORK         where to build                 (default: ./gpu-test-work)
#   GPU_ARCH     nvfortran GPU target, e.g. cc80 (default: the node's own GPU)
#   MPICC, MPIFC MPI compiler wrappers          (default: mpicc, mpif90)
#   MPIRUN       how to start MPI programs      (default: mpirun)
#   RANKS        ranks for the halo test        (default: 2)
#   YAXT_SRC     unpacked YAXT source           (default: downloaded)
#   YAXT_DIR     an installed YAXT to use instead of building one
#   YAXT_PATCH   set to 0 to build YAXT with its original, slow GPU packing
#   JOBS         parallel build jobs            (default: 8)
#   MODEL_VARIANTS GPU builds of the model test   (default: dc; "dc acc" also
#                runs OpenACC, which uses the same PSyclone script)
#   MODEL_RANKS  numbers of ranks for the model  (default: "1 2"). There must be
#                a GPU for each rank.
#   SPEED_SIZES  cells along a cube edge, for speed (default: "24 96 192")
#   SPEED_LEVELS number of levels, for speed     (default: 70)
#   SPEED_STEPS  number of time steps, for speed (default: 100)
#   CPU_RANKS    ranks of the CPU runs, for speed (default: "1 6"). Each must be
#                1, 2, 3 or a multiple of 6. Include one that fills the CPUs.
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
MODEL_RANKS=${MODEL_RANKS:-1 2}
SPEED_SIZES=${SPEED_SIZES:-24 96 192}
SPEED_LEVELS=${SPEED_LEVELS:-70}
SPEED_STEPS=${SPEED_STEPS:-100}
CPU_RANKS=${CPU_RANKS:-1 6}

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
  ACC=() ; TEST_FLAGS=(-std=f2023) ; DATA_MACRO=LFRIC_DEVICE_EMULATED
else
  "$MPIFC" --version 2>&1 | grep -qi nvfortran || die "$MPIFC is not nvfortran"
  "$MPICC" --version 2>&1 | grep -qi "nvc " || die "$MPICC is not nvc"
  # Explicit copies only: nothing reaches the GPU unless the code sends it.
  ACC=(-acc=gpu "-gpu=${GPU_ARCH:+$GPU_ARCH,}mem:separate")
  TEST_FLAGS=("${ACC[@]}" -cuda) ; DATA_MACRO=LFRIC_DEVICE_SEPARATE
fi

##############################################################################
build_yaxt() {
  if [ -n "${YAXT_DIR:-}" ]; then return; fi
  local kind=yaxt
  [ "$YAXT_PATCH" = 1 ] || kind=yaxt-slow-pack
  YAXT_DIR=$WORK/$kind
  if [ -e "$YAXT_DIR/done-3" ]; then return; fi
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
  need patch "Install it."
  # Without this, messages that are packed on the GPU can hold the wrong data.
  logged "$WORK/$kind-patch-send.log" \
    patch --batch --forward -d "$src" -p1 -i "$HERE/yaxt_send_displacement.patch"
  if [ "$YAXT_PATCH" = 1 ]; then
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
  touch "$YAXT_DIR/done-3"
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
  local name=$1 script=$2 offload=$3 extra_ldflags=${4:-} profile=${5:-fast-debug}
  # The directives setting changes flags as well as source, so start afresh.
  rm -rf "$WORK/model-$name" "$WORK/model-$name-bin"
  (cd "$CORE/applications/simple_diffusion" &&
     export NO_XIOS=1 PROFILE=$profile FC=$MPIFC LDMPI=$MPIFC \
            FPP="${FPP:-cpp -traditional-cpp}" CXX="${CXX:-g++}" \
            WORKING_DIR="$WORK/model-$name" BIN_DIR="$WORK/model-$name-bin" \
            PSYCLONE_TRANSFORMATION=$script LFRIC_OFFLOAD_DIRECTIVES=$offload \
            FFLAGS="-I$YAXT_DIR/include $(nf-config --fflags) ${GPU_ARCH:+-gpu=$GPU_ARCH}" \
            LDFLAGS="-L$YAXT_DIR/lib -Wl,-rpath,$YAXT_DIR/lib $(nf-config --flibs) ${GPU_ARCH:+-gpu=$GPU_ARCH} $extra_ldflags" &&
     logged "$WORK/model-$name.log" make -j "$JOBS" build)
}

# Gives each rank a GPU of its own, before MPI or the program can pick one.
write_gpu_wrapper() {
  cat > "$WORK/one-gpu-per-rank.sh" << 'EOF'
#!/usr/bin/env bash
rank=${OMPI_COMM_WORLD_LOCAL_RANK:-${MPI_LOCALRANKID:-${SLURM_LOCALID:-0}}}
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
  export CUDA_VISIBLE_DEVICES=${gpus[$((rank % ${#gpus[@]}))]}
else
  export CUDA_VISIBLE_DEVICES=$rank
fi
exec "$@"
EOF
  chmod +x "$WORK/one-gpu-per-rank.sh"
}

# run_model <build> <ranks> <steps> <name of this run> [NAME=value ...]
run_model() {
  local build=$1 ranks=$2 steps=$3 run=$4 dir=$WORK/run-$4
  shift 4
  rm -rf "$dir"; mkdir -p "$dir"
  cp "$CORE"/applications/simple_diffusion/example/{configuration.nml,mesh_C24.nc} "$dir"
  # Without XIOS there is no output. The coordinate settings are those of the
  # rose-stem test: with the ones in the example the answer becomes NaN.
  sed -i -e "s/use_xios_io *=.*/use_xios_io = .false./" \
         -e "s/write_diag *=.*/write_diag = .false./" \
         -e "s/timestep_end *=.*/timestep_end = '$steps'/" \
         -e "s/coord_space=.*/coord_space='Wchi'/" \
         -e "s/coord_system=.*/coord_system='xyz'/" "$dir/configuration.nml"
  # One thread, so that the random initial field is the same in every run.
  local t0 t1
  t0=$(date +%s.%N)
  (cd "$dir" &&
     export OMP_NUM_THREADS=1 "$@" &&
     logged "$WORK/run-$run.log" $MPIRUN -n "$ranks" \
       "$WORK/one-gpu-per-rank.sh" \
       "$WORK/model-$build-bin/simple_diffusion" configuration.nml)
  t1=$(date +%s.%N)
  printf '    %.2f s\n' "$(echo "$t1 - $t0" | bc)"
}

# What the NVIDIA runtime launched and copied in a run: loops, uploads and
# their bytes, downloads and their bytes.
gpu_events() {
  awk '
    function bytes(  value) {
      value = $0
      if (!sub(/.*bytes=/, "", value)) return 0
      sub(/[^0-9].*/, "", value)
      return value + 0
    }
    /launch CUDA kernel/   { loops++ }
    /upload CUDA data/     { up++;   up_bytes   += bytes() }
    /download CUDA data/   { down++; down_bytes += bytes() }
    END { print loops+0, up+0, up_bytes+0, down+0, down_bytes+0 }' "$1"
}

# Two short runs of different length tell what one more time step costs.
report_step() {
  local build=$1 ranks=$2 run=$1-$2-step; shift 2
  run_model "$build" "$ranks" 10 "$run-10" NVCOMPILER_ACC_NOTIFY=3 "$@"
  run_model "$build" "$ranks" 20 "$run-20" NVCOMPILER_ACC_NOTIFY=3 "$@"
  local short long
  short=$(gpu_events "$WORK/run-$run-10.log")
  long=$(gpu_events "$WORK/run-$run-20.log")
  [ "${short%% *}" -gt 0 ] || die "nothing ran on the GPU"
  echo "$short $long" | awk '{
    printf "    each time step, all ranks together:\n"
    printf "      loops launched on the GPU %8.1f\n", ($6 - $1) / 10
    printf "      copies to the GPU         %8.1f, %.0f bytes\n", \
           ($7 - $2) / 10, ($8 - $3) / 10
    printf "      copies back to the CPU    %8.1f, %.0f bytes\n", \
           ($9 - $4) / 10, ($10 - $5) / 10 }'
}

# The totals that device_data_mod logs. Lines of several ranks may be mixed.
report_totals() {
  sed -n -E 's/.*INFO : ((Arrays|Copies) .*)/    \1/p' "$WORK/run-$1.log" |
    awk '!seen[$1 $2 $3 $4 $5]++'
}

compare_with_cpu() {
  python3 -I "$HERE/compare_checksums.py" \
    "$WORK/run-${3:-cpu}-$1/simple_diffusion-checksums.txt" \
    "$WORK/run-$2/simple_diffusion-checksums.txt"
}

model_test() {
  build_yaxt
  need psyclone "Install PSyclone 3.3.1."
  need rose_picker "Install rose-picker."
  need nf-config "Load NetCDF-Fortran built with the same compiler."
  write_gpu_wrapper
  # The exchange method of YAXT that can pack and unpack on a GPU.
  export XT_CONFIG_DEFAULT_EXCHANGE_METHOD=irecv_isend_ddt_packed
  local v offload ranks failed=0
  echo "Building simple_diffusion for the CPU, then for the GPU: $MODEL_VARIANTS"
  # YAXT is built with OpenACC, so the CPU build links its runtime too. The
  # model code itself is still compiled without any offload.
  build_model cpu nci-gadi "" "${ACC[0]:-}"
  for v in $MODEL_VARIANTS; do
    offload=$v
    [ "$CHECK_ON_CPU$v" != 1dc ] || offload=dc_emulated
    build_model "$v" gpu "$offload"
  done
  for ranks in $MODEL_RANKS; do
    echo "===================================================================="
    echo "$ranks rank(s), 300 time steps"
    echo "cpu"
    run_model cpu "$ranks" 300 "cpu-$ranks"
    for v in $MODEL_VARIANTS; do
      echo "$v"
      run_model "$v" "$ranks" 300 "$v-$ranks"
      report_totals "$v-$ranks"
      compare_with_cpu "$ranks" "$v-$ranks" || failed=1
      [ "$CHECK_ON_CPU" = 1 ] || report_step "$v" "$ranks"
    done
    if [ "$ranks" -gt 1 ] && [[ " $MODEL_VARIANTS " == *" dc "* ]]; then
      echo "dc, with halos through the CPU"
      run_model dc "$ranks" 300 "dc-$ranks-cpu-halo" LFRIC_GPU_HALO=cpu
      report_totals "dc-$ranks-cpu-halo"
      compare_with_cpu "$ranks" "dc-$ranks-cpu-halo" || failed=1
    fi
  done
  [ "$failed" = 0 ] || die "at least one run differs from the CPU"
}

##############################################################################
# speed_run <build> <ranks> <size> <name> [NAME=value ...]
speed_run() {
  local build=$1 ranks=$2 size=$3 run=speed-$3-$4 what=$4
  shift 4
  local dir=$WORK/run-$run
  rm -rf "$dir"; mkdir -p "$dir"
  ln -s "$WORK/meshes/mesh_C$size.nc" "$dir"
  # The planet shrinks as the mesh grows, so that the length of a cell, and with
  # it the longest stable time step, stays the same.
  sed -e "s/use_xios_io *=.*/use_xios_io = .false./" \
      -e "s/write_diag *=.*/write_diag = .false./" \
      -e "s/timestep_end *=.*/timestep_end = '$SPEED_STEPS'/" \
      -e "s/coord_space=.*/coord_space='Wchi'/" \
      -e "s/coord_system=.*/coord_system='xyz'/" \
      -e "s/number_of_layers=.*/number_of_layers=$SPEED_LEVELS,/" \
      -e "s/C24/C$size/" \
      -e "s/scaling_factor=.*/scaling_factor=$(echo "scale=6; 3000 / $size" | bc),/" \
      "$CORE/applications/simple_diffusion/example/configuration.nml" \
      > "$dir/configuration.nml"
  if ! (cd "$dir" && ulimit -s unlimited 2> /dev/null
        export OMP_NUM_THREADS=1 "$@"
        $MPIRUN -n "$ranks" "$WORK/one-gpu-per-rank.sh" \
          "$WORK/model-$build-bin/simple_diffusion" configuration.nml \
          > "$WORK/run-$run.log" 2>&1); then
    printf '%-18s failed, see %s\n' "$what" "$WORK/run-$run.log"
    failed=1
    return
  fi
  local log=$WORK/run-$run.log
  if [ "$ranks" -gt 1 ]; then
    # Each rank has a log file of its own. The first is PET0, PET00 and so on.
    local logs=("$dir"/PET0*.Log)
    log=${logs[0]}
  fi
  printf '%-18s ' "$what"
  python3 -I "$HERE/step_time.py" "$log"
}

speed_test() {
  build_yaxt
  need psyclone "Install PSyclone 3.3.1."
  need rose_picker "Install rose-picker."
  need nf-config "Load NetCDF-Fortran built with the same compiler."
  write_gpu_wrapper
  export XT_CONFIG_DEFAULT_EXCHANGE_METHOD=irecv_isend_ddt_packed
  local v offload ranks size failed=0
  echo "Building the mesh generator, and simple_diffusion with full optimisation"
  logged "$WORK/mesh-tools.log" env NO_XIOS=1 PROFILE=production FC="$MPIFC" \
    LDMPI="$MPIFC" FPP="${FPP:-cpp -traditional-cpp}" CXX="${CXX:-g++}" \
    WORKING_DIR="$WORK/mesh-tools" BIN_DIR="$WORK/mesh-tools-bin" \
    LFRIC_OFFLOAD_DIRECTIVES=none \
    FFLAGS="-I$YAXT_DIR/include $(nf-config --fflags)" \
    LDFLAGS="-L$YAXT_DIR/lib -Wl,-rpath,$YAXT_DIR/lib $(nf-config --flibs) ${ACC[0]:-}" \
    make -C "$CORE/mesh_tools" -j "$JOBS" build
  build_model cpu-fast nci-gadi "" "${ACC[0]:-}" production
  for v in $MODEL_VARIANTS; do
    offload=$v
    # Without a GPU this only checks the script, so leave the emulation out.
    [ "$CHECK_ON_CPU$v" != 1dc ] || offload=dc_managed
    build_model "$v-fast" gpu "$offload" "" production
  done
  mkdir -p "$WORK/meshes"
  for size in $SPEED_SIZES; do
    if [ ! -e "$WORK/meshes/mesh_C$size.nc" ]; then
      cat > "$WORK/meshes/C$size.nml" << EOF
&mesh
  mesh_file_prefix = 'mesh_C$size'
  geometry = 'spherical'
  topology = 'periodic'
  n_meshes = 1
  mesh_names = 'C$size'
  partition_mesh = .false.
  coord_sys = 'll'
  rotate_mesh = .false.
/
&cubedsphere_mesh
  edge_cells = $size
  equatorial_latitude = 0.0
  smooth_passes = 0
/
EOF
      (cd "$WORK/meshes" && logged "$WORK/mesh-C$size.log" $MPIRUN -n 1 \
         "$WORK/mesh-tools-bin/cubedsphere_mesh_generator" "C$size.nml")
    fi
    echo "===================================================================="
    echo "C$size: $((6 * size * size)) columns of $SPEED_LEVELS levels," \
         "$SPEED_STEPS time steps"
    for ranks in $CPU_RANKS; do
      speed_run cpu-fast "$ranks" "$size" "cpu-$ranks"
    done
    for ranks in $MODEL_RANKS; do
      for v in $MODEL_VARIANTS; do
        speed_run "$v-fast" "$ranks" "$size" "$v-$ranks"
        sed -n -E 's/.*INFO : (Arrays used .*)/  \1/p' \
          "$WORK/run-speed-$size-$v-$ranks.log" | head -n 1
        # The initial field depends on the number of ranks.
        if [ -e "$WORK/run-speed-$size-cpu-$ranks" ]; then
          compare_with_cpu "$ranks" "speed-$size-$v-$ranks" "speed-$size-cpu" ||
            failed=1
        fi
      done
      if [ "$ranks" -gt 1 ] && [[ " $MODEL_VARIANTS " == *" dc "* ]]; then
        speed_run dc-fast "$ranks" "$size" "dc-$ranks-cpu-halo" LFRIC_GPU_HALO=cpu
      fi
    done
  done
  [ "$failed" = 0 ] || die "at least one run failed or differs from the CPU"
}

##############################################################################
data_test() {
  echo "Building the data test"
  local source="$CORE/infrastructure/source/utilities"
  # The modules need only these three things from LFRic's log_mod.
  mkdir -p "$WORK/data"
  cat > "$WORK/data/log_mod.f90" << 'EOF'
module log_mod
  use, intrinsic :: iso_fortran_env, only: int32
  implicit none
  integer(int32), parameter :: LOG_LEVEL_ERROR = 200, LOG_LEVEL_INFO = 100
  character(1024) :: log_scratch_space
contains
  subroutine log_event(message, level)
    character(*),   intent(in) :: message
    integer(int32), intent(in) :: level
    write(*, '(A)') trim(message)
    if (level >= LOG_LEVEL_ERROR) error stop
  end subroutine log_event
end module log_mod
EOF
  local stdpar=()
  [ "$CHECK_ON_CPU" = 1 ] || stdpar=(-stdpar=gpu)
  (cd "$WORK/data" &&
     logged "$WORK/data-build.log" "$MPIFC" -O2 "${stdpar[@]}" \
       "${TEST_FLAGS[@]}" -D$DATA_MACRO -o data_test log_mod.f90 \
       -DRDEF_PRECISION=64 -DR_SOLVER_PRECISION=32 -DR_TRAN_PRECISION=64 \
      -DR_BL_PRECISION=64 "$source/constants_mod.F90" \
      "$source/device_data_mod.F90" "$source/kernel_work_mod.F90" \
       "$HERE/device_data_test.F90")
  # Little memory for work arrays, so that a loop has to be split.
  LFRIC_GPU_WORK_MB=1 "$WORK/data/data_test"
}

##############################################################################
case "${1:-}" in
  data)  data_test ;;
  halo)  halo_test ;;
  model) model_test ;;
  speed) speed_test ;;
  all)   data_test; halo_test; model_test ;;
  *)     sed -n '8,38p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
