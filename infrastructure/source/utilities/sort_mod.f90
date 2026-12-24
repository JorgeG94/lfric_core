!-----------------------------------------------------------------------------
! (c) Crown copyright 2022 Met Office. All rights reserved.
! The file LICENCE, distributed with this code, contains details of the terms
! under which the code may be used.
!-----------------------------------------------------------------------------
!> @brief A module providing sorting functionality.
!>
module sort_mod

  use constants_mod, only: i_def, l_def

  implicit none

  private

  public :: bubble_sort, merge_sort

contains

!>@brief Performs a simple bubble sort on an array
!> @param[in]     length Number of elements to be sorted
!> @param[in,out] array Data that will be sorted
!> @param[in,out] indx Optional index that will also be sorted
  subroutine bubble_sort(length, array, indx)
    implicit none

    integer(i_def),           intent(in)    :: length
    integer(i_def),           intent(inout) :: array(:)
    integer(i_def), optional, intent(inout) :: indx(:)

    logical(l_def) :: swapped   ! flag for if a sort changes the order of data
    integer(i_def) :: i         ! loop index
    integer(i_def) :: swap      ! temporary variable for swapping data

    if (present(indx)) then  ! sort data and index
      do
        swapped = .false.
        do i = 1,length-1
          if(array(i) > array(i+1))then
            swap = array(i)
            array(i) = array(i+1)
            array(i+1) = swap
            swap = indx(i)
            indx(i) = indx(i+1)
            indx(i+1) = swap
            swapped = .true.
          end if
        end do
        if( .not.swapped )exit
      end do
    else  ! just sort data
      do
        swapped = .false.
        do i = 1,length-1
          if(array(i) > array(i+1))then
            swap = array(i)
            array(i) = array(i+1)
            array(i+1) = swap
            swapped = .true.
          end if
        end do
        if( .not.swapped )exit
      end do
    end if

  end subroutine bubble_sort

!>@brief Sorts an array into ascending order. Suitable for large arrays.
!> @param[in,out] array Data that will be sorted
  subroutine merge_sort(array)
    implicit none

    integer(i_def), intent(inout) :: array(:)

    integer(i_def), allocatable :: work(:)
    integer(i_def) :: length    ! number of elements to be sorted
    integer(i_def) :: width     ! length of the runs that are already in order
    integer(i_def) :: first     ! start of the first of two runs to be merged
    integer(i_def) :: middle    ! end of the first run
    integer(i_def) :: last      ! end of the second run
    integer(i_def) :: i, j, k   ! positions in the two runs and in the result

    length = size(array)
    allocate(work(length))

    width = 1
    do while (width < length)
      do first = 1, length, 2*width
        middle = min(first + width - 1, length)
        last   = min(first + 2*width - 1, length)
        i = first
        j = middle + 1
        do k = first, last
          if (j > last) then
            work(k) = array(i)
            i = i + 1
          else if (i > middle) then
            work(k) = array(j)
            j = j + 1
          else if (array(i) <= array(j)) then
            work(k) = array(i)
            i = i + 1
          else
            work(k) = array(j)
            j = j + 1
          end if
        end do
      end do
      array(:) = work(:)
      width = 2*width
    end do

  end subroutine merge_sort

end module sort_mod

