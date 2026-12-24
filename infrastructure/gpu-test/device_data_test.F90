!-----------------------------------------------------------------------------
! (C) Crown copyright 2026 Met Office. All rights reserved.
! The file LICENCE, distributed with this code, contains details of the terms
! under which the code may be used.
!-----------------------------------------------------------------------------
!> @brief Checks that device_data_mod moves data between the CPU and a GPU.
!> @details The two copies of an array are given different values, so a copy
!>          that does not happen, or that should not have, is noticed.
!>          The work arrays of kernel_work_mod are checked as well. Run it with
!>          LFRIC_GPU_WORK_MB=1, so that the loop that uses them is split.
program device_data_test

  use, intrinsic :: iso_fortran_env, only: int32, real64
  use device_data_mod, only: device_array, device_create, device_use, &
                             device_done, device_release, device_to_host, &
                             host_to_device, device_is_mapped, device_min_max
  use kernel_work_mod, only: work_count, work_batch_size, work_array

  implicit none

  integer(int32), parameter :: nx = 50, ny = 40
  real(real64), allocatable, target :: field(:), op(:,:)
  integer(int32), allocatable, target :: map(:,:)
  real(real64), pointer :: part(:)
  real(real64) :: lowest, highest
  integer(int32) :: i, j, failures

  failures = 0
  allocate(field(nx * ny), op(nx, ny), map(nx, 0:ny))
  do j = 1, ny
    do i = 1, nx
      map(i, j) = i + (j - 1) * nx
      op(i, j) = real(map(i, j), real64)
    end do
  end do
  map(:, 0) = 0
  field(:) = 0.0_real64

  call check( 'nothing is mapped at first', &
              .not. device_is_mapped(device_array(field)) )
  call device_create(device_array(field))
  call check( 'an array is mapped once created', &
              device_is_mapped(device_array(field)) )
  part => field(11:20)
  call check( 'so is a part of it', device_is_mapped(device_array(part)) )

  call loop()
  call check( 'a GPU loop leaves the CPU copy alone', &
              all(field == 0.0_real64) )
  call device_min_max(field, lowest, highest)
  call check( 'minimum and maximum of the GPU copy', &
              lowest == 2.0_real64 .and. highest == 2.0_real64 * nx * ny )
  call device_to_host(device_array(field))
  call check( 'the result of a GPU loop reaches the CPU', &
              all(field == [(2.0_real64 * i, i = 1, nx * ny)]) )

  op(:,:) = op(:,:) + 1.0_real64
  call loop()
  call device_to_host(device_array(field))
  call check( 'the GPU does not see a change on the CPU', &
              all(field == [(2.0_real64 * i, i = 1, nx * ny)]) )
  call host_to_device(device_array(op))
  call loop()
  call device_to_host(device_array(field))
  call check( 'until it is copied', &
              all(field == [(2.0_real64 * (i + 1), i = 1, nx * ny)]) )

  call device_release(device_array(field))
  call check( 'an array is not mapped once released', &
              .not. device_is_mapped(device_array(field)) )

  call work_loop()

  if (failures > 0) error stop 'device_data_test: FAIL'
  write(*, '(A)') 'device_data_test: PASS'

contains

  !> The same form as the loops that PSyclone writes.
  subroutine loop()
    real(real64),   pointer :: x(:), y(:,:)
    integer(int32), pointer :: m(:,:)
    integer(int32) :: cell, last
    x => field
    y => op
    m => map(:, 1:)
    last = ny
    call device_use(device_array(x))
    call device_use(device_array(y))
    call device_use(device_array(m))
    do concurrent (cell = 1:last)
      call kernel(nx, nx * ny, x, y(:, cell), m(:, cell))
    end do
    call device_done()
  end subroutine loop

  pure subroutine kernel(n, nfield, x, y, m)
    !$acc routine seq
    integer(int32), intent(in)    :: n, nfield
    real(real64),   intent(inout) :: x(nfield)
    real(real64),   intent(in)    :: y(n)
    integer(int32), intent(in)    :: m(n)
    integer(int32) :: k
    do k = 1, n
      x(m(k)) = 2.0_real64 * y(k)
    end do
  end subroutine kernel

  !> A loop with two work arrays in each cell, in the form that PSyclone writes.
  subroutine work_loop()
    integer(int32), parameter :: ncells = 5000, nlayers = 70
    real(real64), allocatable, target :: field(:,:)
    real(real64),   pointer             :: x(:,:)
    real(real64),   pointer, contiguous :: a(:,:)
    integer(int32), pointer, contiguous :: b(:,:)
    integer(int32) :: cell, first, batch, k
    allocate(field(nlayers, ncells))
    field(:,:) = 0.0_real64
    x => field
    call work_count(a, nlayers)
    call work_count(b, nlayers + 1)
    batch = work_batch_size(ncells)
    call work_array(a, nlayers, batch)
    call work_array(b, nlayers + 1, batch)
    call check( 'a long loop is split into batches', &
                batch > 1 .and. batch < ncells )
    call device_use(device_array(x))
    call device_use(device_array(a))
    call device_use(device_array(b))
    do first = 1, ncells, batch
      do concurrent (cell = first:min(first + batch - 1, ncells))
        call work_kernel(nlayers, cell, x(:, cell), a(:, cell - first + 1), &
                         b(:, cell - first + 1))
      end do
    end do
    call device_done()
    call device_to_host(device_array(x))
    call check( 'each cell has its own work arrays', &
                all([((field(k, cell) == real(cell * nlayers + 2 * k + 1, &
                                              real64), &
                       k = 1, nlayers), cell = 1, ncells)]) )
    call device_release(device_array(x))
  end subroutine work_loop

  !> Fills its work arrays in one loop and uses them in another.
  pure subroutine work_kernel(n, cell, x, a, b)
    !$acc routine seq
    integer(int32), intent(in)    :: n, cell
    real(real64),   intent(inout) :: x(n)
    real(real64),   intent(inout) :: a(n)
    integer(int32), intent(inout) :: b(0:n)
    integer(int32) :: k
    do k = 0, n
      b(k) = cell * n + k
    end do
    do k = 1, n
      a(k) = real(k + 1, real64)
    end do
    do k = 1, n
      x(k) = a(k) + real(b(k), real64)
    end do
  end subroutine work_kernel

  subroutine check(what, passed)
    character(*), intent(in) :: what
    logical,      intent(in) :: passed
    write(*, '(A,A)') merge('  ok    ', '  WRONG ', passed), what
    if (.not. passed) failures = failures + 1
  end subroutine check

end program device_data_test
