!-----------------------------------------------------------------------------
! (C) Crown copyright 2026 Met Office. All rights reserved.
! The file LICENCE, distributed with this code, contains details of the terms
! under which the code may be used.
!-----------------------------------------------------------------------------
!> @brief Takes the place of a module of XIOS in a build without that library.
!>        See xios.f90.
module icontext

  use xios, only: xios_get_current_context

  implicit none

  private

  public :: xios_get_current_context

end module icontext
