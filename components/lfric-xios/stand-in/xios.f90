!-----------------------------------------------------------------------------
! (C) Crown copyright 2026 Met Office. All rights reserved.
! The file LICENCE, distributed with this code, contains details of the terms
! under which the code may be used.
!-----------------------------------------------------------------------------
!> @brief Takes the place of the XIOS library in a build without it.
!>
!> @details An application that uses the lfric-xios component can be built with
!> NO_XIOS=1 where XIOS is not available. It then runs as long as it reads and
!> writes nothing through XIOS, so "use_xios_io" must be .false. in the
!> configuration.
!>
!> The module has the parts of XIOS that LFRic uses. Nothing is defined, so all
!> questions about files, fields and so on are answered with "no". Reading or
!> writing a field stops the program. Dates work, with years of 360 days.
module xios

  use, intrinsic :: iso_fortran_env, only: error_unit, int32, int64, real64
  use mpi, only: MPI_COMM_WORLD

  implicit none

  private

  !> The parent of everything that has attributes.
  type, public :: xios_handle
  end type xios_handle

  type, public, extends(xios_handle) :: xios_axis
  end type xios_axis
  type, public, extends(xios_handle) :: xios_axisgroup
  end type xios_axisgroup
  type, public, extends(xios_handle) :: xios_context
  end type xios_context
  type, public, extends(xios_handle) :: xios_domain
  end type xios_domain
  type, public, extends(xios_handle) :: xios_domaingroup
  end type xios_domaingroup
  type, public, extends(xios_handle) :: xios_extract_axis
  end type xios_extract_axis
  type, public, extends(xios_handle) :: xios_field
  end type xios_field
  type, public, extends(xios_handle) :: xios_fieldgroup
  end type xios_fieldgroup
  type, public, extends(xios_handle) :: xios_file
  end type xios_file
  type, public, extends(xios_handle) :: xios_filegroup
  end type xios_filegroup
  type, public, extends(xios_handle) :: xios_grid
  end type xios_grid
  type, public, extends(xios_handle) :: xios_gridgroup
  end type xios_gridgroup

  type, public :: xios_date
    integer(int32) :: year = 0, month = 1, day = 1
    integer(int32) :: hour = 0, minute = 0, second = 0
  end type xios_date

  type, public :: xios_duration
    real(real64) :: year = 0.0_real64, month = 0.0_real64, day = 0.0_real64
    real(real64) :: hour = 0.0_real64, minute = 0.0_real64
    real(real64) :: second = 0.0_real64, timestep = 0.0_real64
  end type xios_duration

  type(xios_duration), public, parameter :: &
    xios_year  = xios_duration(year  = 1.0_real64), &
    xios_month = xios_duration(month = 1.0_real64), &
    xios_day   = xios_duration(day   = 1.0_real64)

  interface operator(+)
    module procedure :: date_plus_duration, duration_plus_duration
  end interface operator(+)
  interface operator(-)
    module procedure :: date_minus_duration, date_minus_date, &
                        duration_minus_duration
  end interface operator(-)
  interface operator(*)
    module procedure :: real_times_duration, duration_times_real, &
                        integer_times_duration, duration_times_integer
  end interface operator(*)
  interface operator(<)
    module procedure :: date_before_date
  end interface operator(<)
  interface operator(<=)
    module procedure :: date_not_after_date
  end interface operator(<=)
  interface operator(==)
    module procedure :: date_is_date, duration_is_duration
  end interface operator(==)
  public :: operator(+), operator(-), operator(*)
  public :: operator(<), operator(<=), operator(==)

  interface xios_getvar
    module procedure :: getvar_integer, getvar_real, getvar_logical, &
                        getvar_character
  end interface xios_getvar
  interface xios_setvar
    module procedure :: setvar_integer, setvar_real, setvar_logical, &
                        setvar_character
  end interface xios_setvar

  public :: xios_initialize, xios_finalize, xios_context_initialize, &
            xios_context_finalize, xios_close_context_definition, &
            xios_get_current_context, xios_set_current_context, &
            xios_update_calendar, xios_define_calendar, xios_set_timestep, &
            xios_get_timestep, xios_set_start_date, xios_get_start_date, &
            xios_get_time_origin, xios_get_current_date, &
            xios_get_calendar_type, xios_get_year_length_in_seconds, &
            xios_date_convert_to_seconds, xios_date_convert_to_string, &
            xios_get_handle, xios_add_child, xios_set_attr, xios_get_attr, &
            xios_set_axis_attr, xios_get_axis_attr, xios_set_domain_attr, &
            xios_get_domain_attr, xios_set_scalar_attr, xios_set_file_attr, &
            xios_get_file_attr, xios_is_defined_file_attr, &
            xios_set_field_attr, xios_get_field_attr, &
            xios_is_defined_field_attr, xios_set_fieldgroup_attr, &
            xios_get_fieldgroup_attr, xios_is_defined_fieldgroup_attr, &
            xios_is_valid_axis, xios_is_valid_domain, &
            xios_is_valid_extract_axis, xios_is_valid_field, &
            xios_is_valid_fieldgroup, xios_is_valid_file, &
            xios_is_valid_grid, xios_is_valid_scalar, xios_field_is_active, &
            xios_getvar, xios_setvar, xios_recv_field, xios_send_field

  type(xios_date)     :: time_origin, start_date
  type(xios_duration) :: timestep
  integer(int32)      :: step = 0

contains

  !> Stops the program.
  subroutine refuse(what)
    implicit none
    character(*), intent(in) :: what
    write(error_unit, '(3A)') 'Cannot ', what, &
      ': this program was built without XIOS. Set use_xios_io to .false.'
    error stop 1
  end subroutine refuse

  !---------------------------------------------------------------------------
  ! Start and finish
  !---------------------------------------------------------------------------

  subroutine xios_initialize(client_id, local_comm, return_comm)
    implicit none
    character(*),             intent(in)  :: client_id
    integer(int32), optional, intent(in)  :: local_comm
    integer(int32), optional, intent(out) :: return_comm
    if (present(return_comm)) then
      return_comm = MPI_COMM_WORLD
      if (present(local_comm)) return_comm = local_comm
    end if
  end subroutine xios_initialize

  subroutine xios_finalize()
  end subroutine xios_finalize

  subroutine xios_context_initialize(context_id, comm)
    implicit none
    character(*),   intent(in) :: context_id
    integer(int32), intent(in) :: comm
    call refuse('open context "' // context_id // '"')
  end subroutine xios_context_initialize

  subroutine xios_context_finalize()
  end subroutine xios_context_finalize

  subroutine xios_close_context_definition()
  end subroutine xios_close_context_definition

  subroutine xios_get_current_context(context)
    implicit none
    type(xios_context), intent(out) :: context
  end subroutine xios_get_current_context

  subroutine xios_set_current_context(context)
    implicit none
    type(xios_context), intent(in) :: context
  end subroutine xios_set_current_context

  !---------------------------------------------------------------------------
  ! Time
  !---------------------------------------------------------------------------

  subroutine xios_update_calendar(new_step)
    implicit none
    integer(int32), intent(in) :: new_step
    step = new_step
  end subroutine xios_update_calendar

  subroutine xios_define_calendar(type, timestep, start_date, time_origin)
    implicit none
    character(*),                  intent(in) :: type
    type(xios_duration), optional, intent(in) :: timestep
    type(xios_date),     optional, intent(in) :: start_date, time_origin
    if (present(timestep))    call xios_set_timestep(timestep)
    if (present(start_date))  call xios_set_start_date(start_date)
    if (present(time_origin)) call set_time_origin(time_origin)
  end subroutine xios_define_calendar

  subroutine set_time_origin(date)
    implicit none
    type(xios_date), intent(in) :: date
    time_origin = date
  end subroutine set_time_origin

  subroutine xios_set_timestep(duration)
    implicit none
    type(xios_duration), intent(in) :: duration
    timestep = duration
  end subroutine xios_set_timestep

  subroutine xios_get_timestep(duration)
    implicit none
    type(xios_duration), intent(out) :: duration
    duration = timestep
  end subroutine xios_get_timestep

  subroutine xios_set_start_date(date)
    implicit none
    type(xios_date), intent(in) :: date
    start_date = date
  end subroutine xios_set_start_date

  subroutine xios_get_start_date(date)
    implicit none
    type(xios_date), intent(out) :: date
    date = start_date
  end subroutine xios_get_start_date

  subroutine xios_get_time_origin(date)
    implicit none
    type(xios_date), intent(out) :: date
    date = time_origin
  end subroutine xios_get_time_origin

  subroutine xios_get_current_date(date)
    implicit none
    type(xios_date), intent(out) :: date
    date = start_date + step * timestep
  end subroutine xios_get_current_date

  subroutine xios_get_calendar_type(calendar_type)
    implicit none
    character(*), intent(out) :: calendar_type
    calendar_type = 'D360'
  end subroutine xios_get_calendar_type

  function xios_get_year_length_in_seconds(year) result(seconds)
    implicit none
    integer(int32), intent(in) :: year
    integer(int32) :: seconds
    seconds = 360 * 86400
  end function xios_get_year_length_in_seconds

  !> Seconds since the start of year 0.
  elemental function seconds_of_date(date) result(seconds)
    implicit none
    type(xios_date), intent(in) :: date
    integer(int64) :: seconds
    seconds = ((date%year * 12_int64 + date%month - 1) * 30_int64 + &
               date%day - 1) * 86400_int64 + &
              date%hour * 3600_int64 + date%minute * 60_int64 + date%second
  end function seconds_of_date

  elemental function seconds_of_duration(duration) result(seconds)
    implicit none
    type(xios_duration), intent(in) :: duration
    integer(int64) :: seconds
    seconds = nint(((duration%year * 12.0_real64 + duration%month) * &
                    30.0_real64 + duration%day) * 86400.0_real64 + &
                   duration%hour * 3600.0_real64 + &
                   duration%minute * 60.0_real64 + duration%second, int64)
  end function seconds_of_duration

  elemental function date_of_seconds(seconds) result(date)
    implicit none
    integer(int64), intent(in) :: seconds
    type(xios_date) :: date
    integer(int64) :: days, rest
    rest = modulo(seconds, 86400_int64)
    days = (seconds - rest) / 86400_int64
    date%hour   = int(rest / 3600_int64, int32)
    date%minute = int(mod(rest, 3600_int64) / 60_int64, int32)
    date%second = int(mod(rest, 60_int64), int32)
    rest = modulo(days, 360_int64)
    date%year  = int((days - rest) / 360_int64, int32)
    date%month = int(rest / 30_int64, int32) + 1
    date%day   = int(mod(rest, 30_int64), int32) + 1
  end function date_of_seconds

  elemental function xios_date_convert_to_seconds(date) result(seconds)
    implicit none
    type(xios_date), intent(in) :: date
    integer(int64) :: seconds
    seconds = seconds_of_date(date)
  end function xios_date_convert_to_seconds

  subroutine xios_date_convert_to_string(date, string)
    implicit none
    type(xios_date), intent(in)  :: date
    character(*),    intent(out) :: string
    character(19) :: text
    write(text, '(I4.4, 2("-", I2.2), " ", I2.2, 2(":", I2.2))') &
      date%year, date%month, date%day, date%hour, date%minute, date%second
    string = text
  end subroutine xios_date_convert_to_string

  elemental function date_plus_duration(date, duration) result(later)
    implicit none
    type(xios_date),     intent(in) :: date
    type(xios_duration), intent(in) :: duration
    type(xios_date) :: later
    later = date_of_seconds(seconds_of_date(date) + &
                            seconds_of_duration(duration))
  end function date_plus_duration

  elemental function date_minus_duration(date, duration) result(earlier)
    implicit none
    type(xios_date),     intent(in) :: date
    type(xios_duration), intent(in) :: duration
    type(xios_date) :: earlier
    earlier = date_of_seconds(seconds_of_date(date) - &
                              seconds_of_duration(duration))
  end function date_minus_duration

  elemental function date_minus_date(a, b) result(duration)
    implicit none
    type(xios_date), intent(in) :: a, b
    type(xios_duration) :: duration
    duration%second = real(seconds_of_date(a) - seconds_of_date(b), real64)
  end function date_minus_date

  elemental function duration_plus_duration(a, b) result(c)
    implicit none
    type(xios_duration), intent(in) :: a, b
    type(xios_duration) :: c
    c = xios_duration(a%year + b%year, a%month + b%month, a%day + b%day, &
                      a%hour + b%hour, a%minute + b%minute, &
                      a%second + b%second, a%timestep + b%timestep)
  end function duration_plus_duration

  elemental function duration_minus_duration(a, b) result(c)
    implicit none
    type(xios_duration), intent(in) :: a, b
    type(xios_duration) :: c
    c = a + (-1.0_real64) * b
  end function duration_minus_duration

  elemental function real_times_duration(factor, a) result(c)
    implicit none
    real(real64),        intent(in) :: factor
    type(xios_duration), intent(in) :: a
    type(xios_duration) :: c
    c = xios_duration(factor * a%year, factor * a%month, factor * a%day, &
                      factor * a%hour, factor * a%minute, &
                      factor * a%second, factor * a%timestep)
  end function real_times_duration

  elemental function duration_times_real(a, factor) result(c)
    implicit none
    type(xios_duration), intent(in) :: a
    real(real64),        intent(in) :: factor
    type(xios_duration) :: c
    c = factor * a
  end function duration_times_real

  elemental function integer_times_duration(factor, a) result(c)
    implicit none
    integer(int32),      intent(in) :: factor
    type(xios_duration), intent(in) :: a
    type(xios_duration) :: c
    c = real(factor, real64) * a
  end function integer_times_duration

  elemental function duration_times_integer(a, factor) result(c)
    implicit none
    type(xios_duration), intent(in) :: a
    integer(int32),      intent(in) :: factor
    type(xios_duration) :: c
    c = real(factor, real64) * a
  end function duration_times_integer

  elemental function date_before_date(a, b) result(answer)
    implicit none
    type(xios_date), intent(in) :: a, b
    logical :: answer
    answer = seconds_of_date(a) < seconds_of_date(b)
  end function date_before_date

  elemental function date_not_after_date(a, b) result(answer)
    implicit none
    type(xios_date), intent(in) :: a, b
    logical :: answer
    answer = seconds_of_date(a) <= seconds_of_date(b)
  end function date_not_after_date

  elemental function date_is_date(a, b) result(answer)
    implicit none
    type(xios_date), intent(in) :: a, b
    logical :: answer
    answer = seconds_of_date(a) == seconds_of_date(b)
  end function date_is_date

  elemental function duration_is_duration(a, b) result(answer)
    implicit none
    type(xios_duration), intent(in) :: a, b
    logical :: answer
    answer = seconds_of_duration(a) == seconds_of_duration(b)
  end function duration_is_duration

  !---------------------------------------------------------------------------
  ! Definitions and their attributes
  !---------------------------------------------------------------------------

  subroutine xios_get_handle(id, handle)
    implicit none
    character(*),       intent(in)    :: id
    class(xios_handle), intent(inout) :: handle
  end subroutine xios_get_handle

  subroutine xios_add_child(parent, child, child_id)
    implicit none
    class(xios_handle),     intent(in)    :: parent
    class(xios_handle),     intent(inout) :: child
    character(*), optional, intent(in)    :: child_id
  end subroutine xios_add_child

  subroutine xios_set_attr(handle, name, enabled, mode, type, convention, &
                           convention_str, description, operation, grid_ref, &
                           axis_ref, domain_ref, time_counter, &
                           time_counter_name, output_freq, record_offset, &
                           cyclic, read_access, read_metadata_par, prec, &
                           n_glo, begin, n)
    implicit none
    class(xios_handle),            intent(in) :: handle
    character(*),        optional, intent(in) :: name, mode, type, convention
    character(*),        optional, intent(in) :: convention_str, description
    character(*),        optional, intent(in) :: operation, grid_ref, axis_ref
    character(*),        optional, intent(in) :: domain_ref, time_counter
    character(*),        optional, intent(in) :: time_counter_name
    type(xios_duration), optional, intent(in) :: output_freq
    integer(int32),      optional, intent(in) :: record_offset, prec
    integer(int32),      optional, intent(in) :: n_glo, begin, n
    logical,             optional, intent(in) :: enabled, cyclic, read_access
    logical,             optional, intent(in) :: read_metadata_par
  end subroutine xios_set_attr

  subroutine xios_get_attr(handle, name)
    implicit none
    class(xios_handle),     intent(in)  :: handle
    character(*), optional, intent(out) :: name
    if (present(name)) name = ''
  end subroutine xios_get_attr

  subroutine xios_set_axis_attr(id, n_glo, value)
    implicit none
    character(*),             intent(in) :: id
    integer(int32), optional, intent(in) :: n_glo
    real(real64),   optional, intent(in) :: value(:)
  end subroutine xios_set_axis_attr

  subroutine xios_get_axis_attr(id, n_glo, value)
    implicit none
    character(*),             intent(in)  :: id
    integer(int32), optional, intent(out) :: n_glo
    real(real64),   optional, intent(out) :: value(:)
    if (present(n_glo)) n_glo = 0
    if (present(value)) value = 0.0_real64
  end subroutine xios_get_axis_attr

  subroutine xios_set_scalar_attr(id, value)
    implicit none
    character(*),           intent(in) :: id
    real(real64), optional, intent(in) :: value
  end subroutine xios_set_scalar_attr

  subroutine xios_set_domain_attr(id, name, dim_i_name, type, ni_glo, ibegin, &
                                  ni, nvertex, i_index, lonvalue_1d, &
                                  latvalue_1d, bounds_lon_1d, bounds_lat_1d)
    implicit none
    character(*),             intent(in) :: id
    character(*),   optional, intent(in) :: name, dim_i_name, type
    integer(int32), optional, intent(in) :: ni_glo, ibegin, ni, nvertex
    integer(int32), optional, intent(in) :: i_index(:)
    real(real64),   optional, intent(in) :: lonvalue_1d(:), latvalue_1d(:)
    real(real64),   optional, intent(in) :: bounds_lon_1d(:,:)
    real(real64),   optional, intent(in) :: bounds_lat_1d(:,:)
  end subroutine xios_set_domain_attr

  subroutine xios_get_domain_attr(id, ni)
    implicit none
    character(*),             intent(in)  :: id
    integer(int32), optional, intent(out) :: ni
    if (present(ni)) ni = 0
  end subroutine xios_get_domain_attr

  subroutine xios_set_file_attr(id, enabled, output_freq, time_counter, &
                                time_counter_name)
    implicit none
    character(*),                  intent(in) :: id
    logical,             optional, intent(in) :: enabled
    type(xios_duration), optional, intent(in) :: output_freq
    character(*),        optional, intent(in) :: time_counter
    character(*),        optional, intent(in) :: time_counter_name
  end subroutine xios_set_file_attr

  subroutine xios_get_file_attr(id, name, comment, convention, enabled, &
                                output_freq)
    implicit none
    character(*),                  intent(in)  :: id
    character(*),        optional, intent(out) :: name, comment, convention
    logical,             optional, intent(out) :: enabled
    type(xios_duration), optional, intent(out) :: output_freq
    if (present(name))       name       = ''
    if (present(comment))    comment    = ''
    if (present(convention)) convention = ''
    if (present(enabled))    enabled    = .false.
  end subroutine xios_get_file_attr

  subroutine xios_is_defined_file_attr(id, name, comment, convention, &
                                       enabled, output_freq)
    implicit none
    character(*),      intent(in)  :: id
    logical, optional, intent(out) :: name, comment, convention, enabled
    logical, optional, intent(out) :: output_freq
    if (present(name))        name        = .false.
    if (present(comment))     comment     = .false.
    if (present(convention))  convention  = .false.
    if (present(enabled))     enabled     = .false.
    if (present(output_freq)) output_freq = .false.
  end subroutine xios_is_defined_file_attr

  subroutine xios_set_field_attr(id, enabled, read_access)
    implicit none
    character(*),      intent(in) :: id
    logical, optional, intent(in) :: enabled, read_access
  end subroutine xios_set_field_attr

  subroutine xios_get_field_attr(id, name, axis_ref, domain_ref, grid_ref, &
                                 enabled, prec)
    implicit none
    character(*),             intent(in)  :: id
    character(*),   optional, intent(out) :: name, axis_ref, domain_ref
    character(*),   optional, intent(out) :: grid_ref
    logical,        optional, intent(out) :: enabled
    integer(int32), optional, intent(out) :: prec
    if (present(name))       name       = ''
    if (present(axis_ref))   axis_ref   = ''
    if (present(domain_ref)) domain_ref = ''
    if (present(grid_ref))   grid_ref   = ''
    if (present(enabled))    enabled    = .false.
    if (present(prec))       prec       = 8
  end subroutine xios_get_field_attr

  subroutine xios_is_defined_field_attr(id, axis_ref, domain_ref, grid_ref, &
                                        enabled, prec)
    implicit none
    character(*),      intent(in)  :: id
    logical, optional, intent(out) :: axis_ref, domain_ref, grid_ref
    logical, optional, intent(out) :: enabled, prec
    if (present(axis_ref))   axis_ref   = .false.
    if (present(domain_ref)) domain_ref = .false.
    if (present(grid_ref))   grid_ref   = .false.
    if (present(enabled))    enabled    = .false.
    if (present(prec))       prec       = .false.
  end subroutine xios_is_defined_field_attr

  subroutine xios_set_fieldgroup_attr(id, check_if_active, default_value)
    implicit none
    character(*),           intent(in) :: id
    logical,      optional, intent(in) :: check_if_active
    real(real64), optional, intent(in) :: default_value
  end subroutine xios_set_fieldgroup_attr

  subroutine xios_get_fieldgroup_attr(id, prec)
    implicit none
    character(*),             intent(in)  :: id
    integer(int32), optional, intent(out) :: prec
    if (present(prec)) prec = 8
  end subroutine xios_get_fieldgroup_attr

  subroutine xios_is_defined_fieldgroup_attr(id, prec)
    implicit none
    character(*),      intent(in)  :: id
    logical, optional, intent(out) :: prec
    if (present(prec)) prec = .false.
  end subroutine xios_is_defined_fieldgroup_attr

  !---------------------------------------------------------------------------
  ! Whether something is defined
  !---------------------------------------------------------------------------

  function xios_is_valid_axis(id) result(answer)
    implicit none
    character(*), intent(in) :: id
    logical :: answer
    answer = .false.
  end function xios_is_valid_axis

  function xios_is_valid_domain(id) result(answer)
    implicit none
    character(*), intent(in) :: id
    logical :: answer
    answer = .false.
  end function xios_is_valid_domain

  function xios_is_valid_extract_axis(id) result(answer)
    implicit none
    character(*), intent(in) :: id
    logical :: answer
    answer = .false.
  end function xios_is_valid_extract_axis

  function xios_is_valid_field(id) result(answer)
    implicit none
    character(*), intent(in) :: id
    logical :: answer
    answer = .false.
  end function xios_is_valid_field

  function xios_is_valid_fieldgroup(id) result(answer)
    implicit none
    character(*), intent(in) :: id
    logical :: answer
    answer = .false.
  end function xios_is_valid_fieldgroup

  function xios_is_valid_file(id) result(answer)
    implicit none
    character(*), intent(in) :: id
    logical :: answer
    answer = .false.
  end function xios_is_valid_file

  function xios_is_valid_grid(id) result(answer)
    implicit none
    character(*), intent(in) :: id
    logical :: answer
    answer = .false.
  end function xios_is_valid_grid

  function xios_is_valid_scalar(id) result(answer)
    implicit none
    character(*), intent(in) :: id
    logical :: answer
    answer = .false.
  end function xios_is_valid_scalar

  function xios_field_is_active(id, at_current_timestep) result(answer)
    implicit none
    character(*),      intent(in) :: id
    logical, optional, intent(in) :: at_current_timestep
    logical :: answer
    answer = .false.
  end function xios_field_is_active

  !---------------------------------------------------------------------------
  ! Values
  !---------------------------------------------------------------------------

  function getvar_integer(id, value) result(found)
    implicit none
    character(*),   intent(in)    :: id
    integer(int32), intent(inout) :: value
    logical :: found
    found = .false.
  end function getvar_integer

  function setvar_integer(id, value) result(found)
    implicit none
    character(*),   intent(in) :: id
    integer(int32), intent(in) :: value
    logical :: found
    found = .false.
  end function setvar_integer

  function getvar_real(id, value) result(found)
    implicit none
    character(*), intent(in)    :: id
    real(real64), intent(inout) :: value
    logical :: found
    found = .false.
  end function getvar_real

  function setvar_real(id, value) result(found)
    implicit none
    character(*), intent(in) :: id
    real(real64), intent(in) :: value
    logical :: found
    found = .false.
  end function setvar_real

  function getvar_logical(id, value) result(found)
    implicit none
    character(*), intent(in)    :: id
    logical,      intent(inout) :: value
    logical :: found
    found = .false.
  end function getvar_logical

  function setvar_logical(id, value) result(found)
    implicit none
    character(*), intent(in) :: id
    logical,      intent(in) :: value
    logical :: found
    found = .false.
  end function setvar_logical

  function getvar_character(id, value) result(found)
    implicit none
    character(*), intent(in)    :: id
    character(*), intent(inout) :: value
    logical :: found
    found = .false.
  end function getvar_character

  function setvar_character(id, value) result(found)
    implicit none
    character(*), intent(in) :: id
    character(*), intent(in) :: value
    logical :: found
    found = .false.
  end function setvar_character

  subroutine xios_recv_field(id, data)
    implicit none
    character(*), intent(in)    :: id
    real(real64), intent(inout) :: data(:)
    call refuse('read "' // id // '"')
  end subroutine xios_recv_field

  subroutine xios_send_field(id, data)
    implicit none
    character(*), intent(in) :: id
    real(real64), intent(in) :: data(:,:)
    call refuse('write "' // id // '"')
  end subroutine xios_send_field

end module xios
