! (c) Crown copyright 2026 Met Office. All rights reserved.
! The file LICENCE, distributed with this code, contains details of the terms
! under which the code may be used.
!
! Reproducer for nvfortran 26.9 failing to compile YAXT's Fortran interface.
! An abstract interface that one module takes from another and makes public
! again, as YAXT's module "yaxt" does with xt_xmdd_bucket_gen_init_state.
!
!   nvfortran -c nvfortran_reexport.f90
!
! gfortran 15 accepts it with -std=f2018 -pedantic.

module reexport_inner_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_ptr
  implicit none
  private
  abstract interface
    function init_state(state) bind(c) result(answer)
      import :: c_int, c_ptr
      type(c_ptr), value :: state
      integer(c_int)     :: answer
    end function init_state
  end interface
  public :: init_state, define, other

  interface define
    subroutine define_f(gen, init)
      import :: c_int, init_state
      integer(c_int), intent(inout) :: gen
      procedure(init_state)         :: init
    end subroutine define_f
  end interface define

  integer(c_int), parameter :: other = 1
end module reexport_inner_mod

module reexport_outer_mod
  use reexport_inner_mod, only: init_state, define, other
  implicit none
  private
  public :: init_state, define, other
end module reexport_outer_mod

! Names neither of the interfaces, as in a program that uses YAXT.
subroutine uses_something_else(n)
  use reexport_outer_mod, only: other
  implicit none
  integer, intent(out) :: n
  n = other
end subroutine uses_something_else

! Names the abstract interface, as in YAXT's test_xmap_bucket_tiler_f.f90.
module uses_interface_mod
  use reexport_outer_mod, only: init_state
  implicit none
  procedure(init_state), pointer :: p => null()
end module uses_interface_mod
