! (c) Crown copyright 2026 Met Office. All rights reserved.
! The file LICENCE, distributed with this code, contains details of the terms
! under which the code may be used.
!
! Reproducer for nvfortran 26.5 and 26.9 failing to compile programs that use
! YAXT's Fortran interface. An abstract interface that one module takes from
! another and makes public again is lost, as in YAXT's module "yaxt" with
! xt_xmdd_bucket_gen_init_state.
!
!   nvfortran -c nvfortran_reexport.f90
!
! nvfortran warns in reexport_outer_mod (W-0155, MODULE PROCEDURE not defined:
! init_state) and stops in the program (S-1257, Interface init_state must be
! declared), although the program names neither. Both of these are needed, and
! it compiles if either is removed:
!   - the interface block for "destroy" inside define_f
!   - the second generic interface, set_init
!
! gfortran 15 accepts the file with -std=f2018 -pedantic.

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
  public :: init_state, define, set_init, other

  interface define
    subroutine define_f(gen, init, destroy)
      import :: c_int, c_ptr, init_state
      integer(c_int), intent(inout) :: gen
      procedure(init_state)         :: init
      interface
        subroutine destroy(state) bind(c)
          import :: c_ptr
          type(c_ptr), value :: state
        end subroutine destroy
      end interface
    end subroutine define_f
  end interface define

  interface set_init
    subroutine set_init_f(gen, init)
      import :: c_int, init_state
      integer(c_int), intent(inout) :: gen
      procedure(init_state)         :: init
    end subroutine set_init_f
  end interface set_init

  integer(c_int), parameter :: other = 1
end module reexport_inner_mod

module reexport_outer_mod
  use reexport_inner_mod, only: init_state, define, set_init, other
  implicit none
  private
  public :: init_state, define, set_init, other
end module reexport_outer_mod

program reexport
  use reexport_outer_mod, only: other
  implicit none
  print *, other
end program reexport
