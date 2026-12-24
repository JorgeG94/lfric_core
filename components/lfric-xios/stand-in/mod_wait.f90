!-----------------------------------------------------------------------------
! (C) Crown copyright 2026 Met Office. All rights reserved.
! The file LICENCE, distributed with this code, contains details of the terms
! under which the code may be used.
!-----------------------------------------------------------------------------
!> @brief Takes the place of a module of XIOS in a build without that library.
!>        See xios.f90.
module mod_wait

  implicit none

  private

  public :: init_wait

contains

  !> Starts the clock that XIOS uses while it waits. There is none here.
  subroutine init_wait()
  end subroutine init_wait

end module mod_wait
