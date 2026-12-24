!-----------------------------------------------------------------------------
! (c) Crown copyright 2026 Met Office. All rights reserved.
! The file LICENCE, distributed with this code, contains details of the terms
! under which the code may be used.
!-----------------------------------------------------------------------------
!> @brief Exchanges one field with YAXT straight from GPU memory, then checks
!>        and times that against going through the CPU.
!>
!> The field is laid out as an LFRic field is: one rank-1 array, owned columns
!> first and halo columns last, levels contiguous in each column. The YAXT
!> calls are the ones halo_comms_mod makes. The domain is doubly periodic with
!> a halo one cell deep, including corners.
!>
!> Arrays are copied to the GPU explicitly. Build with -gpu=mem:separate, so
!> that data that never reached the GPU gives a wrong answer and not a silent
!> copy. Built without OpenACC, both paths run on the CPU, which checks the
!> logic but nothing about GPUs.
!>
!> Usage: halo_gpu_test [columns_x columns_y levels exchanges]
!>        with the number of columns given per rank.
program halo_gpu_test

  use, intrinsic :: iso_c_binding,   only: c_ptr, c_loc
  use, intrinsic :: iso_fortran_env, only: int32, int64, real64, output_unit
  use mpi
  use yaxt, only: xt_initialize, xt_finalize, xt_idxlist, xt_idxvec_new,   &
                  xt_idxlist_delete, xt_xmap, xt_xmap_dist_dir_new,        &
                  xt_xmap_delete, xt_redist, xt_redist_p2p_off_new,        &
                  xt_redist_delete, xt_redist_s_exchange, xt_request,      &
                  xt_redist_a_exchange, xt_request_wait
#ifdef _OPENACC
  use openacc, only: acc_get_num_devices, acc_set_device_num, &
                     acc_device_nvidia
#endif

  implicit none

  integer(int32), parameter :: warm_up = 5
  character(*),   parameter :: path_name(3) = [ 'through the CPU       ', &
                                                'from GPU memory       ', &
                                                'from GPU, asynchronous' ]

  real(real64),   allocatable, target :: field(:)
  integer(int64), allocatable         :: gid(:)
  integer(int32), allocatable         :: offsets(:)
  type(xt_idxlist) :: owned_list, halo_list
  type(xt_xmap)    :: xmap
  type(xt_redist)  :: redist

  integer(int32) :: nx, ny, nlev, nexch
  integer(int32) :: rank, nranks, ierr, px, py, ndev
  integer(int32) :: nowned, ntotal, nhalo, i, path
  integer(int64) :: bad, all_bad
  real(real64)   :: seconds(3)
  logical        :: failed

  call mpi_init(ierr)
  call mpi_comm_rank(mpi_comm_world, rank, ierr)
  call mpi_comm_size(mpi_comm_world, nranks, ierr)
  call choose_gpu(ndev)

  nx    = argument(1, 128)
  ny    = argument(2, 128)
  nlev  = argument(3, 70)
  nexch = argument(4, 200)
  if (min(nx, ny, nlev, nexch) < 1) call stop_all('arguments must be positive')

  ! As square a grid of ranks as possible
  px = int(sqrt(real(nranks)), int32)
  do while (mod(nranks, px) /= 0)
    px = px - 1
  end do
  py = nranks / px

  nowned = nx * ny * nlev
  ntotal = (nx + 2) * (ny + 2) * nlev
  nhalo  = ntotal - nowned
  allocate( field(ntotal), gid(ntotal) )
  call number_points()

  call xt_initialize(mpi_comm_world)
  owned_list = xt_idxvec_new(gid(1:nowned), nowned)
  halo_list  = xt_idxvec_new(gid(nowned+1:ntotal), nhalo)
  xmap       = xt_xmap_dist_dir_new(owned_list, halo_list, mpi_comm_world)
  allocate( offsets(ntotal) )
  offsets(:) = [ (i - 1, i = 1, ntotal) ]
  redist = xt_redist_p2p_off_new( xmap, offsets(1:nowned), &
                                  offsets(nowned+1:ntotal), &
                                  mpi_double_precision )
  call xt_xmap_delete(xmap)
  call xt_idxlist_delete(halo_list)
  call xt_idxlist_delete(owned_list)

  if (rank == 0) then
    write(output_unit, '(A,I0,A,I0,A,I0)') &
      'Ranks: ', nranks, ' as ', px, ' x ', py
    write(output_unit, '(A,I0)') 'GPUs visible to rank 0: ', ndev
    write(output_unit, '(3(A,I0),A,F0.3,A)') 'Each rank: ', nx, ' x ', ny,  &
      ' columns, ', nlev, ' levels, halo of ', 8.0e-6_real64 * nhalo, ' MB'
  end if

  !$acc enter data copyin(gid) create(field)
  failed = .false.
  do path = 1, 3
    call run_path(path, seconds(path), bad)
    call mpi_allreduce( bad, all_bad, 1, mpi_integer8, mpi_sum, &
                        mpi_comm_world, ierr )
    if (all_bad > 0) failed = .true.
    if (rank == 0) then
      write(output_unit, '(A,A,F10.4,A,I0,A)') path_name(path), ' : ', &
        1000.0_real64 * seconds(path), ' ms per exchange, ', all_bad,  &
        ' wrong values'
      flush(output_unit)
    end if
  end do
  !$acc exit data delete(gid, field)

  if (rank == 0) then
    write(output_unit, '(A,F0.2)') 'CPU path time / GPU path time: ', &
                                   seconds(1) / seconds(2)
    if (ndev == 0) then
      write(output_unit, '(A)') 'NO GPU USED: this says nothing about GPUs.'
    end if
    if (failed) then
      write(output_unit, '(A)') 'FAIL'
    else
      write(output_unit, '(A)') 'PASS'
    end if
    flush(output_unit)
  end if

  call xt_redist_delete(redist)
  call xt_finalize()
  call mpi_finalize(ierr)
  if (failed) error stop 1

contains

  !> Repeats the exchange by one path, checking every one of them.
  subroutine run_path(path, mean_seconds, bad)
    integer(int32), intent(in)  :: path
    real(real64),   intent(out) :: mean_seconds
    integer(int64), intent(out) :: bad

    integer(int32)   :: n
    real(real64)     :: start, elapsed
    type(c_ptr)      :: address
    type(xt_request) :: request

    bad     = 0
    elapsed = 0.0_real64
    do n = 1, warm_up + nexch
      call fill(field, gid, ntotal, nowned, n)
      ! Make the CPU copy wrong, so that using it by mistake is noticed.
      call spoil_cpu_copy()
      call mpi_barrier(mpi_comm_world, ierr)
      start = mpi_wtime()
      select case (path)
      case (1)
        !$acc update self(field)
        address = c_loc(field)
        call xt_redist_s_exchange(redist, address, address)
        !$acc update device(field)
      case (2)
        !$acc host_data use_device(field)
        address = c_loc(field)
        !$acc end host_data
        call xt_redist_s_exchange(redist, address, address)
      case (3)
        !$acc host_data use_device(field)
        address = c_loc(field)
        !$acc end host_data
        call xt_redist_a_exchange(redist, address, address, request)
        call xt_request_wait(request)
      end select
      if (n > warm_up) elapsed = elapsed + mpi_wtime() - start
      bad = bad + count_wrong(field, gid, ntotal, n)
    end do

    elapsed = elapsed / nexch
    call mpi_allreduce( elapsed, mean_seconds, 1, mpi_double_precision, &
                        mpi_max, mpi_comm_world, ierr )
  end subroutine run_path

  !> On the GPU, sets owned points to a value that depends on their global
  !> number and the step, and halo points to a value that is always wrong.
  subroutine fill(f, id, n, n_owned, step)
    integer(int32), intent(in)    :: n, n_owned, step
    real(real64),   intent(inout) :: f(n)
    integer(int64), intent(in)    :: id(n)
    integer(int32) :: j

    !$acc parallel loop present(f, id)
    do j = 1, n
      if (j <= n_owned) then
        f(j) = real(id(j) + step, real64)
      else
        f(j) = -1.0_real64
      end if
    end do
  end subroutine fill

  !> Only does anything when the CPU and GPU copies are separate.
  subroutine spoil_cpu_copy()
#ifdef _OPENACC
    if (ndev > 0) field(:) = -2.0_real64
#endif
  end subroutine spoil_cpu_copy

  !> On the GPU, counts the points, owned or halo, without the right value.
  function count_wrong(f, id, n, step) result(wrong)
    integer(int32), intent(in) :: n, step
    real(real64),   intent(in) :: f(n)
    integer(int64), intent(in) :: id(n)
    integer(int64) :: wrong
    integer(int32) :: j

    wrong = 0
    !$acc parallel loop present(f, id) reduction(+:wrong)
    do j = 1, n
      if (f(j) /= real(id(j) + step, real64)) wrong = wrong + 1
    end do
  end function count_wrong

  !> Gives every point its global number, owned columns first.
  subroutine number_points()
    integer(int32) :: ix, iy, k, next_owned, next_halo, first
    integer(int64) :: gx, gy

    next_owned = 0
    next_halo  = nowned
    do iy = 0, ny + 1
      do ix = 0, nx + 1
        gx = modulo( int(mod(rank, px), int64) * nx + ix - 1, &
                     int(px, int64) * nx )
        gy = modulo( int(rank / px, int64) * ny + iy - 1, &
                     int(py, int64) * ny )
        if (ix >= 1 .and. ix <= nx .and. iy >= 1 .and. iy <= ny) then
          first      = next_owned
          next_owned = next_owned + nlev
        else
          first     = next_halo
          next_halo = next_halo + nlev
        end if
        do k = 1, nlev
          gid(first + k) = (gy * px * nx + gx) * nlev + k
        end do
      end do
    end do
  end subroutine number_points

  !> Gives each rank on a node its own GPU, or shares them out if there are
  !> fewer GPUs than ranks.
  subroutine choose_gpu(n)
    integer(int32), intent(out) :: n
#ifdef _OPENACC
    integer(int32) :: node_comm, node_rank

    call mpi_comm_split_type( mpi_comm_world, mpi_comm_type_shared, 0, &
                              mpi_info_null, node_comm, ierr )
    call mpi_comm_rank(node_comm, node_rank, ierr)
    call mpi_comm_free(node_comm, ierr)
    n = acc_get_num_devices(acc_device_nvidia)
    if (n < 1) call stop_all('built for a GPU but none is visible')
    call acc_set_device_num(mod(node_rank, n), acc_device_nvidia)
#else
    n = 0
#endif
  end subroutine choose_gpu

  function argument(position, default_value) result(answer)
    integer(int32), intent(in) :: position, default_value
    integer(int32)    :: answer, status
    character(len=32) :: text

    answer = default_value
    if (command_argument_count() < position) return
    call get_command_argument(position, text)
    read(text, *, iostat=status) answer
    if (status /= 0) call stop_all('arguments must be whole numbers')
  end function argument

  subroutine stop_all(message)
    character(*), intent(in) :: message
    write(output_unit, '(A)') 'ERROR: ' // message
    flush(output_unit)
    call mpi_abort(mpi_comm_world, 2, ierr)
  end subroutine stop_all

end program halo_gpu_test
