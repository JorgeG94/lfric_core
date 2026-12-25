!-----------------------------------------------------------------------------
! (C) Crown copyright 2026 Met Office. All rights reserved.
! The file LICENCE, distributed with this code, contains details of the terms
! under which the code may be used.
!-----------------------------------------------------------------------------
!> @brief Keeps copies of arrays in the memory of a GPU.
!>
!> @details One rule says which copy of an array to believe: once an array is
!> mapped, the GPU copy is the right one. Until then, the CPU copy is. There
!> are no flags to keep up to date.
!>
!> - A loop on the GPU calls device_use for each of its arrays and device_done
!>   when it has finished. An array that is not mapped yet is copied to the GPU
!>   and stays there.
!> - Code on the CPU calls device_to_host before it touches an array that may
!>   be mapped, and host_to_device after it changes one. Both do nothing if the
!>   array is not mapped.
!> - Whoever deallocates an array calls device_release first.
!>
!> Arrays are handed over as device_array(x), for x of any supported type and
!> rank. It must be contiguous. Lookup tables, such as dofmaps, are never
!> written on the GPU, so their CPU copy is always right as well.
!>
!> The module has three forms, chosen when it is compiled:
!>
!> - LFRIC_DEVICE_SEPARATE: the GPU has its own memory, used through OpenACC.
!> - LFRIC_DEVICE_EMULATED: a second array in CPU memory stands in for the GPU.
!>   Loops marked with device_use see only that array, so a missing copy gives
!>   a wrong answer or a NaN on a machine without a GPU. For testing.
!> - Neither: every procedure does nothing. This is right for the CPU, and for
!>   GPUs with managed or unified memory.
!>
!> Not thread safe: call it outside OpenMP parallel regions.
module device_data_mod

  use, intrinsic :: iso_c_binding,   only: c_ptr, c_null_ptr, c_loc, &
                                           c_f_pointer, c_intptr_t,    &
                                           c_associated, c_int, c_size_t
  use, intrinsic :: iso_fortran_env, only: int8, int32, int64, real32, real64
  use log_mod, only: log_event, log_scratch_space, LOG_LEVEL_ERROR, &
                     LOG_LEVEL_INFO

  implicit none

  private
  public :: device_array, device_array_type
  public :: device_create, device_use, device_done, device_release
  public :: device_to_host, host_to_device
  public :: device_is_mapped, device_address, host_address
  public :: device_min_max
  public :: device_halo_through_host, device_data_report

  !> Whether PSyclone was told to write loops for a GPU when this was built,
  !> with any kind of directives and memory. An algorithm can use it to choose
  !> between two versions of the same work.
#ifdef LFRIC_GPU_LOOPS
  logical, parameter, public :: loops_on_gpu = .true.
#else
  logical, parameter, public :: loops_on_gpu = .false.
#endif

  !> Where an array is on the CPU, and its size in bytes.
  type :: device_array_type
    private
    type(c_ptr)    :: address = c_null_ptr
    integer(int64) :: nbytes = 0_int64
  end type device_array_type

  !> Describes an array for the other procedures in this module.
  interface device_array
    module procedure :: array_real32_1, array_real32_2, &
                        array_real32_3, array_real32_4
    module procedure :: array_real64_1, array_real64_2, &
                        array_real64_3, array_real64_4
    module procedure :: array_int32_1, array_int32_2, &
                        array_int32_3, array_int32_4
  end interface device_array

  !> Finds the lowest and highest values of an array that is on the GPU, without
  !> copying it to the CPU.
  interface device_min_max
    module procedure :: device_min_max_real32, device_min_max_real64
  end interface device_min_max

#if defined(LFRIC_DEVICE_SEPARATE) || defined(LFRIC_DEVICE_EMULATED)
  ! Totals for device_data_report: number of copies, and bytes.
  integer(int64) :: n_mapped     = 0_int64, bytes_mapped    = 0_int64
  integer(int64) :: n_to_device  = 0_int64, bytes_to_device = 0_int64
  integer(int64) :: n_to_host    = 0_int64, bytes_to_host   = 0_int64
  integer(int64) :: n_created    = 0_int64
  integer(int64) :: bytes_now    = 0_int64, bytes_peak      = 0_int64
  integer(int64) :: n_stale      = 0_int64
#endif

#ifdef LFRIC_DEVICE_EMULATED
  !> An array and the memory that stands in for its GPU copy.
  type :: entry_type
    integer(c_intptr_t)          :: first = 0_c_intptr_t
    type(device_array_type)      :: host
    integer(int8), pointer       :: device(:) => null()
    logical                      :: in_use = .false.
  end type entry_type

  type(entry_type), allocatable :: entries(:)
  integer(int32) :: n_entries = 0

  ! A byte pattern that is a NaN when read as real and nonsense as an integer.
  integer(int8), parameter :: garbage = -1_int8
#endif

#ifdef LFRIC_DEVICE_SEPARATE
  ! The C version of the OpenACC library takes an address and a size, so one
  ! interface is enough for arrays of all types and ranks.
  interface
    function acc_is_present(address, nbytes) result(answer) &
        bind(c, name='acc_is_present')
      import :: c_ptr, c_size_t, c_int
      implicit none
      type(c_ptr),       value :: address
      integer(c_size_t), value :: nbytes
      integer(c_int)           :: answer
    end function acc_is_present
    function acc_deviceptr(address) result(device) &
        bind(c, name='acc_deviceptr')
      import :: c_ptr
      implicit none
      type(c_ptr), value :: address
      type(c_ptr)        :: device
    end function acc_deviceptr
    function acc_copyin(address, nbytes) result(device) &
        bind(c, name='acc_copyin')
      import :: c_ptr, c_size_t
      implicit none
      type(c_ptr),       value :: address
      integer(c_size_t), value :: nbytes
      type(c_ptr)              :: device
    end function acc_copyin
    function acc_create(address, nbytes) result(device) &
        bind(c, name='acc_create')
      import :: c_ptr, c_size_t
      implicit none
      type(c_ptr),       value :: address
      integer(c_size_t), value :: nbytes
      type(c_ptr)              :: device
    end function acc_create
    subroutine acc_delete_finalize(address, nbytes) &
        bind(c, name='acc_delete_finalize')
      import :: c_ptr, c_size_t
      implicit none
      type(c_ptr),       value :: address
      integer(c_size_t), value :: nbytes
    end subroutine acc_delete_finalize
    subroutine acc_update_self(address, nbytes) &
        bind(c, name='acc_update_self')
      import :: c_ptr, c_size_t
      implicit none
      type(c_ptr),       value :: address
      integer(c_size_t), value :: nbytes
    end subroutine acc_update_self
    subroutine acc_update_device(address, nbytes) &
        bind(c, name='acc_update_device')
      import :: c_ptr, c_size_t
      implicit none
      type(c_ptr),       value :: address
      integer(c_size_t), value :: nbytes
    end subroutine acc_update_device
  end interface
#endif

contains

  !============================================================================
  ! What the rest of LFRic calls
  !============================================================================

  !> @brief Makes room on the GPU for an array that has just been allocated.
  !> @details The GPU copy has no values yet. Use device_use instead if the
  !>          CPU copy already holds something.
  !> @param[in] array  The array, from device_array
  subroutine device_create(array)
    implicit none
    type(device_array_type), intent(in) :: array
#if defined(LFRIC_DEVICE_SEPARATE) || defined(LFRIC_DEVICE_EMULATED)
    if (array%nbytes == 0_int64) return
    ! Anything mapped at this address belongs to memory that has been freed.
    if (device_is_mapped(array)) then
      n_stale = n_stale + 1_int64
      call unmap(array)
      call count_bytes(-array%nbytes)
    end if
    call map(array, .false.)
    n_created = n_created + 1_int64
    call count_bytes(array%nbytes)
#endif
  end subroutine device_create

  !> @brief Makes an array available to the GPU loop that follows.
  !> @param[in] array  The array, from device_array
  subroutine device_use(array)
    implicit none
    type(device_array_type), intent(in) :: array
#if defined(LFRIC_DEVICE_SEPARATE) || defined(LFRIC_DEVICE_EMULATED)
    if (array%nbytes == 0_int64) return
    if (.not. device_is_mapped(array)) then
      call map(array, .true.)
      n_mapped     = n_mapped + 1_int64
      bytes_mapped = bytes_mapped + array%nbytes
      call count_bytes(array%nbytes)
    end if
#endif
#ifdef LFRIC_DEVICE_EMULATED
    call show_device_copy(array)
#endif
  end subroutine device_use

  !> @brief Marks the end of the GPU loop that the calls to device_use were for.
  subroutine device_done()
    implicit none
#ifdef LFRIC_DEVICE_EMULATED
    call show_host_copies()
#endif
  end subroutine device_done

  !> @brief Removes an array from the GPU, without copying it back.
  !> @param[in] array  The array, from device_array
  subroutine device_release(array)
    implicit none
    type(device_array_type), intent(in) :: array
#if defined(LFRIC_DEVICE_SEPARATE) || defined(LFRIC_DEVICE_EMULATED)
    if (array%nbytes == 0_int64) return
    if (device_is_mapped(array)) then
      call unmap(array)
      call count_bytes(-array%nbytes)
    end if
#endif
  end subroutine device_release

  !> @brief Copies an array to the CPU, for code there that is about to use it.
  !> @param[in] array  The array, from device_array
  subroutine device_to_host(array)
    implicit none
    type(device_array_type), intent(in) :: array
#if defined(LFRIC_DEVICE_SEPARATE) || defined(LFRIC_DEVICE_EMULATED)
    if (array%nbytes == 0_int64) return
    if (.not. device_is_mapped(array)) return
    call copy(array, .true.)
    n_to_host     = n_to_host + 1_int64
    bytes_to_host = bytes_to_host + array%nbytes
#endif
  end subroutine device_to_host

  !> @brief Copies an array to the GPU, after code on the CPU has changed it.
  !> @param[in] array  The array, from device_array
  subroutine host_to_device(array)
    implicit none
    type(device_array_type), intent(in) :: array
#if defined(LFRIC_DEVICE_SEPARATE) || defined(LFRIC_DEVICE_EMULATED)
    if (array%nbytes == 0_int64) return
    if (.not. device_is_mapped(array)) return
    call copy(array, .false.)
    n_to_device     = n_to_device + 1_int64
    bytes_to_device = bytes_to_device + array%nbytes
#endif
  end subroutine host_to_device

  !> @brief Says whether an array has a copy on the GPU.
  !> @param[in] array  The array, from device_array
  function device_is_mapped(array) result(answer)
    implicit none
    type(device_array_type), intent(in) :: array
    logical :: answer
    answer = .false.
    if (array%nbytes == 0_int64) return
#if defined(LFRIC_DEVICE_SEPARATE)
    answer = acc_is_present(array%address, size_of(array)) /= 0_c_int
#elif defined(LFRIC_DEVICE_EMULATED)
    answer = find(array) > 0
#endif
  end function device_is_mapped

  subroutine device_min_max_real32(a, lowest, highest)
    implicit none
    real(real32), target, intent(in)  :: a(:)
    real(real32),         intent(out) :: lowest, highest
    type(device_array_type) :: array
    real(real32), pointer, contiguous :: same(:)
    array = device_array(a)
    if (array%nbytes == 0_int64) then
      lowest  = huge(lowest)
      highest = -huge(highest)
      return
    end if
    call device_use(array)
    call c_f_pointer(array%address, same, [size(a)])
    call min_max_real32(same, size(a), lowest, highest)
    call device_done()
  end subroutine device_min_max_real32

  subroutine min_max_real32(a, n, lowest, highest)
    implicit none
    integer(int32), intent(in)  :: n
    real(real32),   intent(in)  :: a(n)
    real(real32),   intent(out) :: lowest, highest
    integer(int32) :: i
    lowest  = huge(lowest)
    highest = -huge(highest)
    !$acc parallel loop present(a) reduction(min:lowest) reduction(max:highest)
    do i = 1, n
      lowest  = min(lowest, a(i))
      highest = max(highest, a(i))
    end do
  end subroutine min_max_real32

  subroutine device_min_max_real64(a, lowest, highest)
    implicit none
    real(real64), target, intent(in)  :: a(:)
    real(real64),         intent(out) :: lowest, highest
    type(device_array_type) :: array
    real(real64), pointer, contiguous :: same(:)
    array = device_array(a)
    if (array%nbytes == 0_int64) then
      lowest  = huge(lowest)
      highest = -huge(highest)
      return
    end if
    call device_use(array)
    call c_f_pointer(array%address, same, [size(a)])
    call min_max_real64(same, size(a), lowest, highest)
    call device_done()
  end subroutine device_min_max_real64

  subroutine min_max_real64(a, n, lowest, highest)
    implicit none
    integer(int32), intent(in)  :: n
    real(real64),   intent(in)  :: a(n)
    real(real64),   intent(out) :: lowest, highest
    integer(int32) :: i
    lowest  = huge(lowest)
    highest = -huge(highest)
    !$acc parallel loop present(a) reduction(min:lowest) reduction(max:highest)
    do i = 1, n
      lowest  = min(lowest, a(i))
      highest = max(highest, a(i))
    end do
  end subroutine min_max_real64

  !> @brief Gives the address of the GPU copy of an array, for GPU-aware MPI.
  !> @param[in] array  A mapped array, from device_array
  function device_address(array) result(address)
    implicit none
    type(device_array_type), intent(in) :: array
    type(c_ptr) :: address
#if defined(LFRIC_DEVICE_SEPARATE)
    address = acc_deviceptr(array%address)
#elif defined(LFRIC_DEVICE_EMULATED)
    address = c_loc(entries(find(array))%device)
#else
    address = array%address
#endif
  end function device_address

#if defined(LFRIC_DEVICE_SEPARATE) || defined(LFRIC_DEVICE_EMULATED)
  !> Keeps track of how much GPU memory the arrays use.
  subroutine count_bytes(change)
    implicit none
    integer(int64), intent(in) :: change
    bytes_now  = bytes_now + change
    bytes_peak = max(bytes_peak, bytes_now)
  end subroutine count_bytes
#endif

  !> @brief Gives the address of an array on the CPU.
  !> @param[in] array  The array, from device_array
  function host_address(array) result(address)
    implicit none
    type(device_array_type), intent(in) :: array
    type(c_ptr) :: address
    address = array%address
  end function host_address

  !> @brief Says whether halos of GPU arrays must be exchanged through the CPU.
  !> @details They are if the environment variable LFRIC_GPU_HALO is "cpu".
  !>          This is slow, but works without GPU-aware MPI.
  function device_halo_through_host() result(answer)
    implicit none
    logical       :: answer
    logical, save :: first_call = .true.
    logical, save :: through_host = .false.
    character(3)  :: setting
    if (first_call) then
      call get_environment_variable('LFRIC_GPU_HALO', setting)
      through_host = (setting == 'cpu')
      first_call = .false.
    end if
    answer = through_host
  end function device_halo_through_host

  !> @brief Logs how much was copied between the CPU and the GPU.
  subroutine device_data_report()
    implicit none
#if defined(LFRIC_DEVICE_SEPARATE) || defined(LFRIC_DEVICE_EMULATED)
    call line('Arrays created on the GPU      ', n_created)
    call line('Arrays copied to the GPU once  ', n_mapped, bytes_mapped)
    call line('Copies to the GPU after that   ', n_to_device, bytes_to_device)
    call line('Copies back to the CPU         ', n_to_host, bytes_to_host)
    call line('Arrays freed but left on GPU   ', n_stale)
    write( log_scratch_space, '(A,F0.3,A)' ) &
      'Arrays used at most this much GPU memory: ', &
      real(bytes_peak, real64) / 1.0e6_real64, ' MB'
    call log_event( log_scratch_space, LOG_LEVEL_INFO )

  contains

    subroutine line(label, number, nbytes)
      implicit none
      character(*),             intent(in) :: label
      integer(int64),           intent(in) :: number
      integer(int64), optional, intent(in) :: nbytes
      if (present(nbytes)) then
        write( log_scratch_space, '(A,A,I0,A,F0.3,A)' ) label, ': ', number, &
          ', ', real(nbytes, real64) / 1.0e6_real64, ' MB'
      else
        write( log_scratch_space, '(A,A,I0)' ) label, ': ', number
      end if
      call log_event( log_scratch_space, LOG_LEVEL_INFO )
    end subroutine line
#endif
  end subroutine device_data_report

#ifdef LFRIC_DEVICE_SEPARATE
  !============================================================================
  ! A GPU with its own memory
  !============================================================================

  function size_of(array) result(answer)
    implicit none
    type(device_array_type), intent(in) :: array
    integer(c_size_t) :: answer
    answer = int(array%nbytes, c_size_t)
  end function size_of

  subroutine map(array, with_values)
    implicit none
    type(device_array_type), intent(in) :: array
    logical,                 intent(in) :: with_values
    type(c_ptr) :: device
    if (with_values) then
      device = acc_copyin(array%address, size_of(array))
    else
      device = acc_create(array%address, size_of(array))
    end if
    if (.not. c_associated(device)) then
      call log_event( 'Could not make room for an array on the GPU', &
                      LOG_LEVEL_ERROR )
    end if
  end subroutine map

  subroutine unmap(array)
    implicit none
    type(device_array_type), intent(in) :: array
    call acc_delete_finalize(array%address, size_of(array))
  end subroutine unmap

  subroutine copy(array, to_host)
    implicit none
    type(device_array_type), intent(in) :: array
    logical,                 intent(in) :: to_host
    if (to_host) then
      call acc_update_self(array%address, size_of(array))
    else
      call acc_update_device(array%address, size_of(array))
    end if
  end subroutine copy
#endif

#ifdef LFRIC_DEVICE_EMULATED
  !============================================================================
  ! A second array in CPU memory in place of the GPU
  !============================================================================

  !> Returns the entry that contains an array, or 0. Stops if they only overlap,
  !> as a GPU would.
  function find(array) result(answer)
    implicit none
    type(device_array_type), intent(in) :: array
    integer(int32)      :: answer, i
    integer(c_intptr_t) :: first, last, entry_last
    answer = 0
    first = transfer(array%address, first)
    last  = first + array%nbytes - 1
    do i = 1, n_entries
      entry_last = entries(i)%first + entries(i)%host%nbytes - 1
      if (last < entries(i)%first .or. first > entry_last) cycle
      if (first < entries(i)%first .or. last > entry_last) then
        write( log_scratch_space, '(A)' ) &
          'An array is only partly on the GPU. Memory may have been freed '// &
          'without a call to device_release.'
        call log_event( log_scratch_space, LOG_LEVEL_ERROR )
      end if
      answer = i
      return
    end do
  end function find

  subroutine map(array, with_values)
    implicit none
    type(device_array_type), intent(in) :: array
    logical,                 intent(in) :: with_values
    type(entry_type), allocatable :: larger(:)
    if (.not. allocated(entries)) allocate(entries(64))
    if (n_entries == size(entries)) then
      allocate(larger(2 * n_entries))
      larger(1:n_entries) = entries(1:n_entries)
      call move_alloc(larger, entries)
    end if
    n_entries = n_entries + 1
    entries(n_entries)%first = transfer(array%address, 0_c_intptr_t)
    entries(n_entries)%host = array
    entries(n_entries)%in_use = .false.
    allocate(entries(n_entries)%device(array%nbytes))
    entries(n_entries)%device(:) = garbage
    if (with_values) call copy(array, .false.)
  end subroutine map

  subroutine unmap(array)
    implicit none
    type(device_array_type), intent(in) :: array
    integer(int32) :: i
    i = find(array)
    if (entries(i)%in_use) then
      call log_event( 'An array in use on the GPU was released', &
                      LOG_LEVEL_ERROR )
    end if
    deallocate(entries(i)%device)
    entries(i) = entries(n_entries)
    n_entries = n_entries - 1
  end subroutine unmap

  !> Copies all of the entry that contains the array.
  subroutine copy(array, to_host)
    implicit none
    type(device_array_type), intent(in) :: array
    logical,                 intent(in) :: to_host
    integer(int8), pointer :: host(:)
    integer(int32) :: i
    i = find(array)
    if (entries(i)%in_use) then
      call log_event( 'An array was copied while in use on the GPU', &
                      LOG_LEVEL_ERROR )
    end if
    call c_f_pointer(entries(i)%host%address, host, [entries(i)%host%nbytes])
    if (to_host) then
      host(:) = entries(i)%device(:)
    else
      entries(i)%device(:) = host(:)
    end if
  end subroutine copy

  !> Swaps the two copies, so that ordinary code works on the GPU's.
  subroutine swap(i)
    implicit none
    integer(int32), intent(in) :: i
    integer(int8), pointer :: host(:)
    integer(int8)  :: byte
    integer(int64) :: j
    call c_f_pointer(entries(i)%host%address, host, [entries(i)%host%nbytes])
    do j = 1_int64, entries(i)%host%nbytes
      byte                 = host(j)
      host(j)              = entries(i)%device(j)
      entries(i)%device(j) = byte
    end do
  end subroutine swap

  subroutine show_device_copy(array)
    implicit none
    type(device_array_type), intent(in) :: array
    integer(int32) :: i
    i = find(array)
    ! A loop may be given the same array under two names.
    if (entries(i)%in_use) return
    call swap(i)
    entries(i)%in_use = .true.
  end subroutine show_device_copy

  subroutine show_host_copies()
    implicit none
    integer(int32) :: i
    do i = 1, n_entries
      if (.not. entries(i)%in_use) cycle
      call swap(i)
      entries(i)%in_use = .false.
    end do
  end subroutine show_host_copies
#endif

  !============================================================================
  ! Versions of device_array
  !============================================================================

  !> The dummy arguments below have no CONTIGUOUS attribute on purpose. With
  !> it, whether c_loc gives the address of the actual argument or of a copy is
  !> up to the compiler when the actual is a pointer, and nvfortran (26.5, 26.9)
  !> always makes a copy, so the copy was mapped and the array itself was not.
  !> Without it the dummy is the actual argument, and contiguity is checked here.
  subroutine not_contiguous()
    implicit none
    call log_event( 'device_array was given an array that is not contiguous', &
                    LOG_LEVEL_ERROR )
  end subroutine not_contiguous

  function array_real32_1(a) result(array)
    implicit none
    real(real32), target, intent(in) :: a(:)
    type(device_array_type) :: array
    if (size(a) == 0) return
    if (.not. is_contiguous(a)) call not_contiguous()
    array%address = c_loc(a(1))
    array%nbytes  = 4_int64 * size(a, kind=int64)
  end function array_real32_1

  function array_real32_2(a) result(array)
    implicit none
    real(real32), target, intent(in) :: a(:, :)
    type(device_array_type) :: array
    if (size(a) == 0) return
    if (.not. is_contiguous(a)) call not_contiguous()
    array%address = c_loc(a(1, 1))
    array%nbytes  = 4_int64 * size(a, kind=int64)
  end function array_real32_2

  function array_real32_3(a) result(array)
    implicit none
    real(real32), target, intent(in) :: a(:, :, :)
    type(device_array_type) :: array
    if (size(a) == 0) return
    if (.not. is_contiguous(a)) call not_contiguous()
    array%address = c_loc(a(1, 1, 1))
    array%nbytes  = 4_int64 * size(a, kind=int64)
  end function array_real32_3

  function array_real32_4(a) result(array)
    implicit none
    real(real32), target, intent(in) :: a(:, :, :, :)
    type(device_array_type) :: array
    if (size(a) == 0) return
    if (.not. is_contiguous(a)) call not_contiguous()
    array%address = c_loc(a(1, 1, 1, 1))
    array%nbytes  = 4_int64 * size(a, kind=int64)
  end function array_real32_4

  function array_real64_1(a) result(array)
    implicit none
    real(real64), target, intent(in) :: a(:)
    type(device_array_type) :: array
    if (size(a) == 0) return
    if (.not. is_contiguous(a)) call not_contiguous()
    array%address = c_loc(a(1))
    array%nbytes  = 8_int64 * size(a, kind=int64)
  end function array_real64_1

  function array_real64_2(a) result(array)
    implicit none
    real(real64), target, intent(in) :: a(:, :)
    type(device_array_type) :: array
    if (size(a) == 0) return
    if (.not. is_contiguous(a)) call not_contiguous()
    array%address = c_loc(a(1, 1))
    array%nbytes  = 8_int64 * size(a, kind=int64)
  end function array_real64_2

  function array_real64_3(a) result(array)
    implicit none
    real(real64), target, intent(in) :: a(:, :, :)
    type(device_array_type) :: array
    if (size(a) == 0) return
    if (.not. is_contiguous(a)) call not_contiguous()
    array%address = c_loc(a(1, 1, 1))
    array%nbytes  = 8_int64 * size(a, kind=int64)
  end function array_real64_3

  function array_real64_4(a) result(array)
    implicit none
    real(real64), target, intent(in) :: a(:, :, :, :)
    type(device_array_type) :: array
    if (size(a) == 0) return
    if (.not. is_contiguous(a)) call not_contiguous()
    array%address = c_loc(a(1, 1, 1, 1))
    array%nbytes  = 8_int64 * size(a, kind=int64)
  end function array_real64_4

  function array_int32_1(a) result(array)
    implicit none
    integer(int32), target, intent(in) :: a(:)
    type(device_array_type) :: array
    if (size(a) == 0) return
    if (.not. is_contiguous(a)) call not_contiguous()
    array%address = c_loc(a(1))
    array%nbytes  = 4_int64 * size(a, kind=int64)
  end function array_int32_1

  function array_int32_2(a) result(array)
    implicit none
    integer(int32), target, intent(in) :: a(:, :)
    type(device_array_type) :: array
    if (size(a) == 0) return
    if (.not. is_contiguous(a)) call not_contiguous()
    array%address = c_loc(a(1, 1))
    array%nbytes  = 4_int64 * size(a, kind=int64)
  end function array_int32_2

  function array_int32_3(a) result(array)
    implicit none
    integer(int32), target, intent(in) :: a(:, :, :)
    type(device_array_type) :: array
    if (size(a) == 0) return
    if (.not. is_contiguous(a)) call not_contiguous()
    array%address = c_loc(a(1, 1, 1))
    array%nbytes  = 4_int64 * size(a, kind=int64)
  end function array_int32_3

  function array_int32_4(a) result(array)
    implicit none
    integer(int32), target, intent(in) :: a(:, :, :, :)
    type(device_array_type) :: array
    if (size(a) == 0) return
    if (.not. is_contiguous(a)) call not_contiguous()
    array%address = c_loc(a(1, 1, 1, 1))
    array%nbytes  = 4_int64 * size(a, kind=int64)
  end function array_int32_4

end module device_data_mod
