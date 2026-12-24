!-----------------------------------------------------------------------------
! (C) Crown copyright 2026 Met Office. All rights reserved.
! The file LICENCE, distributed with this code, contains details of the terms
! under which the code may be used.
!-----------------------------------------------------------------------------
!> @brief Provides memory for the work arrays of kernels that run on a GPU.
!>
!> @details A local array of a kernel whose size is known only at run time would
!> be allocated by every column, on the GPU, while the loop runs. PSyclone turns
!> such arrays into arguments (see work_arrays.py) and gets the memory for them
!> here, before the loop:
!>
!> - call work_count for each array, with the number of elements for one cell;
!> - call work_batch_size, which says how many cells to work on at a time and
!>   makes sure there is enough memory for them;
!> - call work_array for each array, in the same order. Its two extents are the
!>   elements for one cell and the cells of a batch. On a GPU it is best to
!>   have the cells first, because threads which work on neighbouring cells use
!>   neighbouring memory.
!>
!> The memory is kept for the next loop. It grows when a loop needs more, up to
!> a limit in MB that the environment variable LFRIC_GPU_WORK_MB can change.
!> Only a loop in which a single cell needs more goes beyond the limit.
!>
!> The arrays have no defined values before a kernel sets them, like the local
!> arrays they replace.
!>
!> Not thread safe: call it outside OpenMP parallel regions.
module kernel_work_mod

  use, intrinsic :: iso_c_binding,   only: c_f_pointer, c_loc
  use, intrinsic :: iso_fortran_env, only: int32, int64, real32, real64

  use constants_mod,   only: i_def, l_def
  use device_data_mod, only: device_array, device_create, device_release
  use log_mod,         only: log_event, log_scratch_space, LOG_LEVEL_ERROR

  implicit none

  private
  public :: work_count, work_batch_size, work_array

  !> Adds an array to those that the next loop needs.
  interface work_count
    module procedure :: count_real32, count_real64, &
                        count_int32, count_logical
  end interface work_count

  !> Points to memory for an array in every cell of a batch.
  interface work_array
    module procedure :: array_real32, array_real64, &
                        array_int32, array_logical
  end interface work_array

  !> The memory, in units of 8 bytes. It is a pointer so that parts of it can
  !> be the target of other pointers.
  real(real64), pointer :: memory(:) => null()

  !> Each array starts at a multiple of this many units (128 bytes).
  integer(int64), parameter :: alignment = 16_int64

  integer(int64) :: limit_mb   = 512_int64  !< Most memory to use, in MB
  logical        :: first_call = .true.
  integer(int64) :: per_cell   = 0_int64    !< Bytes that one cell needs
  integer(int64) :: n_arrays   = 0_int64    !< Number of arrays counted
  integer(int64) :: next       = 1_int64    !< First free unit of the memory

contains

  subroutine count_bytes(elements, element_size)
    implicit none
    integer(i_def), intent(in) :: elements
    integer(int64), intent(in) :: element_size
    per_cell = per_cell + element_size * int(max(elements, 0_i_def), int64)
    n_arrays = n_arrays + 1_int64
  end subroutine count_bytes

  !> @brief Chooses the number of cells to work on at a time.
  !> @param[in] ncells  The most cells that the loop can have
  !> @return            The number of cells in a batch, which is at least one
  function work_batch_size(ncells) result(batch)

    implicit none

    integer(i_def), intent(in) :: ncells
    integer(i_def) :: batch

    integer(int64) :: limit, needed
    integer        :: status
    character(20)  :: setting

    if (first_call) then
      call get_environment_variable('LFRIC_GPU_WORK_MB', setting, status=status)
      if (status == 0) then
        read(setting, *, iostat=status) limit_mb
        if (status /= 0 .or. limit_mb < 1_int64) then
          write( log_scratch_space, '(3A)' ) &
            'LFRIC_GPU_WORK_MB must be a whole number of MB, not "', &
            trim(setting), '"'
          call log_event( log_scratch_space, LOG_LEVEL_ERROR )
        end if
      end if
      first_call = .false.
    end if

    limit = limit_mb * 1000000_int64
    batch = int(min(int(max(ncells, 1_i_def), int64), &
                    max(limit / max(per_cell, 1_int64), 1_int64)), i_def)

    ! Every array may leave a gap in front of the next one.
    needed = (per_cell * int(batch, int64)) / 8_int64 + &
             n_arrays * (alignment + 1_int64)
    if (associated(memory)) then
      if (size(memory, kind=int64) < needed) then
        call device_release(device_array(memory))
        deallocate(memory)
      end if
    end if
    if (.not. associated(memory)) then
      allocate(memory(needed))
      call device_create(device_array(memory))
    end if

    per_cell = 0_int64
    n_arrays = 0_int64
    next     = 1_int64

  end function work_batch_size

  !> Takes some of the memory.
  !> @return The first unit of it
  function take(extent1, extent2, element_size) result(first)
    implicit none
    integer(i_def), intent(in) :: extent1, extent2
    integer(int64), intent(in) :: element_size
    integer(int64) :: first, units
    first = next
    units = (int(max(extent1, 0_i_def), int64) * &
             int(max(extent2, 0_i_def), int64) * element_size + &
             7_int64) / 8_int64
    next = first + ((units + alignment - 1_int64) / alignment) * alignment
    if (first + units - 1_int64 > size(memory, kind=int64)) then
      call log_event( 'Kernel work arrays were not counted correctly', &
                      LOG_LEVEL_ERROR )
    end if
  end function take

  subroutine count_real32(array, elements)
    implicit none
    real(real32), pointer, contiguous, intent(inout) :: array(:, :)
    integer(i_def), intent(in) :: elements
    nullify(array)
    call count_bytes(elements, 4_int64)
  end subroutine count_real32

  subroutine count_real64(array, elements)
    implicit none
    real(real64), pointer, contiguous, intent(inout) :: array(:, :)
    integer(i_def), intent(in) :: elements
    nullify(array)
    call count_bytes(elements, 8_int64)
  end subroutine count_real64

  subroutine count_int32(array, elements)
    implicit none
    integer(int32), pointer, contiguous, intent(inout) :: array(:, :)
    integer(i_def), intent(in) :: elements
    nullify(array)
    call count_bytes(elements, 4_int64)
  end subroutine count_int32

  subroutine count_logical(array, elements)
    implicit none
    logical(l_def), pointer, contiguous, intent(inout) :: array(:, :)
    integer(i_def), intent(in) :: elements
    nullify(array)
    call count_bytes(elements, storage_size(.true._l_def, int64) / 8_int64)
  end subroutine count_logical

  subroutine array_real32(array, extent1, extent2)
    implicit none
    real(real32), pointer, contiguous, intent(inout) :: array(:, :)
    integer(i_def), intent(in) :: extent1, extent2
    integer(int64) :: first
    first = take(extent1, extent2, 4_int64)
    call c_f_pointer(c_loc(memory(first)), array, &
                     [max(extent1, 0_i_def), max(extent2, 0_i_def)])
  end subroutine array_real32

  subroutine array_real64(array, extent1, extent2)
    implicit none
    real(real64), pointer, contiguous, intent(inout) :: array(:, :)
    integer(i_def), intent(in) :: extent1, extent2
    integer(int64) :: first
    first = take(extent1, extent2, 8_int64)
    call c_f_pointer(c_loc(memory(first)), array, &
                     [max(extent1, 0_i_def), max(extent2, 0_i_def)])
  end subroutine array_real64

  subroutine array_int32(array, extent1, extent2)
    implicit none
    integer(int32), pointer, contiguous, intent(inout) :: array(:, :)
    integer(i_def), intent(in) :: extent1, extent2
    integer(int64) :: first
    first = take(extent1, extent2, 4_int64)
    call c_f_pointer(c_loc(memory(first)), array, &
                     [max(extent1, 0_i_def), max(extent2, 0_i_def)])
  end subroutine array_int32

  subroutine array_logical(array, extent1, extent2)
    implicit none
    logical(l_def), pointer, contiguous, intent(inout) :: array(:, :)
    integer(i_def), intent(in) :: extent1, extent2
    integer(int64) :: first
    first = take(extent1, extent2, &
                 storage_size(.true._l_def, int64) / 8_int64)
    call c_f_pointer(c_loc(memory(first)), array, &
                     [max(extent1, 0_i_def), max(extent2, 0_i_def)])
  end subroutine array_logical

end module kernel_work_mod
