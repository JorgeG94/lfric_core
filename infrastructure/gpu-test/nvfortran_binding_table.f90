! (c) Crown copyright 2026 Met Office. All rights reserved.
! The file LICENCE, distributed with this code, contains details of the terms
! under which the code may be used.
!
! Reproducer for nvfortran 26.9 filling a type's binding table with the
! procedures of another type, as it did for local_mesh_collection_type.
!
!   nvfortran nvfortran_binding_table.f90 && ./a.out
!
! b_type has a generic followed by more specific bindings, and its module uses
! a module whose type has bindings with the same names. nvfortran 26.9 points
! the bindings after the generic (check_for, clear) at a_mod's procedures, so
! call b%clear() runs a_mod's get_by_id. 26.5 and gfortran 15 are correct.
! Moving the generic after the last specific binding avoids it.

module a_mod
  implicit none
  private
  type, public :: a_type
  contains
    procedure :: add
    procedure :: n_items
    procedure :: get_names
    procedure :: get_id
    procedure :: add_test
    procedure :: get_by_name
    procedure :: get_by_id
    generic   :: get => get_by_id, get_by_name
    procedure :: check_for
    procedure :: clear
  end type a_type
contains
  subroutine add(self)
    class(a_type), intent(inout) :: self
  end subroutine add
  integer function n_items(self)
    class(a_type), intent(in) :: self
    n_items = 0
  end function n_items
  subroutine get_names(self)
    class(a_type), intent(in) :: self
  end subroutine get_names
  integer function get_id(self)
    class(a_type), intent(in) :: self
    get_id = 0
  end function get_id
  subroutine add_test(self)
    class(a_type), intent(inout) :: self
  end subroutine add_test
  integer function get_by_name(self, name)
    class(a_type), intent(in) :: self
    character(*), intent(in) :: name
    get_by_name = len(name)
  end function get_by_name
  integer function get_by_id(self, id)
    class(a_type), intent(in) :: self
    integer, intent(in) :: id
    print '(a)', 'FAIL: a_mod get_by_id was called'
    stop 1
  end function get_by_id
  logical function check_for(self, name)
    class(a_type), intent(in) :: self
    character(*), intent(in) :: name
    check_for = .false.
  end function check_for
  subroutine clear(self)
    class(a_type), intent(inout) :: self
  end subroutine clear
end module a_mod

module b_mod
  use a_mod, only: a_type
  implicit none
  private
  type, public :: b_type
    integer :: n = 1
  contains
    procedure :: add
    procedure :: n_items
    procedure :: get_names
    procedure :: get_by_name
    procedure :: get_by_id
    generic   :: get => get_by_id, get_by_name
    procedure :: check_for
    procedure :: clear
  end type b_type
contains
  subroutine add(self)
    class(b_type), intent(inout) :: self
  end subroutine add
  integer function n_items(self)
    class(b_type), intent(in) :: self
    n_items = self%n
  end function n_items
  subroutine get_names(self)
    class(b_type), intent(in) :: self
  end subroutine get_names
  integer function get_by_name(self, name)
    class(b_type), intent(in) :: self
    character(*), intent(in) :: name
    get_by_name = len(name)
  end function get_by_name
  integer function get_by_id(self, id)
    class(b_type), intent(in) :: self
    integer, intent(in) :: id
    get_by_id = id
  end function get_by_id
  logical function check_for(self, name)
    class(b_type), intent(in) :: self
    character(*), intent(in) :: name
    check_for = .false.
  end function check_for
  subroutine clear(self)
    class(b_type), intent(inout) :: self
    self%n = 0
  end subroutine clear
end module b_mod

program binding_table
  use b_mod, only: b_type
  implicit none
  class(b_type), allocatable :: b
  allocate(b)
  call b%clear()
  if (b%n_items() /= 0) then
    print '(a)', 'FAIL: b%clear() did not run b_mod clear'
    stop 1
  end if
  print '(a)', 'PASS'
end program binding_table
