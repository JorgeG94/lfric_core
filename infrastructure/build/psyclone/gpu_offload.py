# -----------------------------------------------------------------------------
# BSD 3-Clause License
#
# Copyright (c) 2018-2026, Science and Technology Facilities Council.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
# -----------------------------------------------------------------------------
# Based on examples/lfric/scripts/gpu_offloading.py from PSyclone 3.3.1
# (https://github.com/stfc/PSyclone), by A. R. Porter, R. W. Ford and S. Siso,
# STFC Daresbury Lab, and L. Mosimann, NVIDIA.
# Changed for LFRic: added the "do concurrent" option, support for PSyclone 3.4
# and the fallback to CPU threads when a loop, not only a kernel, is refused.
# -----------------------------------------------------------------------------
"""
PSyclone optimisation script that runs LFRic loops on a GPU.

The environment variable LFRIC_OFFLOAD_DIRECTIVES, which nvfortran.mk also
reads, selects how the loops are written:

    dc                  Fortran "do concurrent", with explicit data transfers
    dc_managed,
    dc_uniform          the same with managed or unified memory
    dc_emulated         like dc, but the "GPU" is other memory on the CPU
    acc, acc_uniform    OpenACC directives
    omp, omp_uniform    OpenMP target directives

A loop that cannot run on the GPU is run by OpenMP threads on the CPU.

An application uses it from its optimisation/<name>/psykal/global.py:

    from gpu_offload import trans

"""
import os
import sys

from psyclone.domain.lfric import LFRicConstants
from psyclone.domain.lfric.lfric_builtins import LFRicBuiltIn
from psyclone.domain.lfric.transformations import (
    LFRicRedundantComputationTrans)
from psyclone.errors import GenerationError, InternalError
from psyclone.psyGen import CodedKern
from psyclone.psyir.nodes import (
    ArrayReference, Assignment, CodeBlock, Container, Directive, IntrinsicCall,
    Literal, Loop, Reference, Routine)
from psyclone.psyir.symbols import ArrayType, DataSymbol, ScalarType
from psyclone.psyir.transformations import (
    ACCKernelsTrans, ACCLoopTrans, DotProduct2CodeTrans, InlineTrans,
    Matmul2CodeTrans, OMPDeclareTargetTrans, OMPParallelTrans,
    OMPTargetTrans, TransformationError)
from psyclone.transformations import (
    ACCParallelTrans, ACCRoutineTrans, LFRicColourTrans, LFRicOMPLoopTrans,
    OMPLoopTrans)
from psyclone.version import __MAJOR__, __MINOR__
try:
    from psyclone.psyir.transformations import (
        CopyRoutineToLocalContainerTrans as KernelModuleInlineTrans)
except ImportError:
    # PSyclone < 3.4
    from psyclone.domain.common.transformations import KernelModuleInlineTrans

from device_data import DeviceDataTrans
from do_concurrent import (
    DoConcurrentDirective, DoConcurrentTrans, MarkKernelPureTrans)
from kernel_callees import KernelCalleesTrans
from kernel_pointers import RemovePointersTrans
from module_variables import ModuleVariablesTrans, given_variables
from work_arrays import WorkArrayTrans

OFFLOAD_DIRECTIVES = os.getenv("LFRIC_OFFLOAD_DIRECTIVES", "none")

# Read by PSyclone: modules whose contents it needs to know.
RESOLVE_IMPORTS = ["constants_mod"]


# -----------------------------------------------------------------------------
def _routine_options(node):
    """
    PSyclone keeps statements that it does not know as text, and refuses to put
    them on a GPU. "exit" and "cycle" are harmless.

    :param node: a kernel or routine.

    :returns: the options for the transformation that marks it for the GPU.
    :rtype: dict[str, bool]

    """
    routines = [node] if isinstance(node, Routine) else node.get_callees()
    return {"force": all(
        line.strip().split()[0].lower() in ("exit", "cycle")
        for routine in routines
        for block in routine.walk(CodeBlock)
        for line in block.get_fortran_lines())}


# -----------------------------------------------------------------------------
class _OpenACC:
    """ Writes loops with OpenACC directives. """
    def __init__(self):
        self._loop = ACCLoopTrans()
        self._region = ACCParallelTrans(default_present=False)
        self._kernels = ACCKernelsTrans()
        self._routine = ACCRoutineTrans()

    def prepare_kernel(self, kern):
        """ Makes a kernel callable on the GPU. """
        self._routine.apply(kern, **_routine_options(kern))

    def prepare_routine(self, routine):
        """ Makes a routine that a kernel calls callable on the GPU. """
        self._routine.apply(routine, **_routine_options(routine))

    def cell_loop(self, loop):
        """ Offloads a loop over cells. """
        self._loop.apply(loop, options={"independent": True})
        self._region.apply(loop.ancestor(Directive))

    def dof_loop(self, loop):
        """ Offloads a loop over dofs, which may contain a reduction. """
        self._kernels.apply(loop)


# -----------------------------------------------------------------------------
class _OpenMP:
    """ Writes loops with OpenMP target directives. """
    def __init__(self):
        self._loop = OMPLoopTrans(omp_directive="teamsdistributeparalleldo",
                                  omp_schedule="none")
        self._region = OMPTargetTrans()
        self._routine = OMPDeclareTargetTrans()
        self._inline = InlineTrans()

    def prepare_kernel(self, kern):
        """ Inlines a kernel, or else makes it callable on the GPU. """
        try:
            self._inline.apply(kern)
        except TransformationError:
            self._routine.apply(kern, **_routine_options(kern))

    def prepare_routine(self, routine):
        """ Makes a routine that a kernel calls callable on the GPU. """
        self._routine.apply(routine, **_routine_options(routine))

    def cell_loop(self, loop):
        """ Offloads a loop over cells. """
        self._loop.apply(loop, options={"independent": True})
        self._region.apply(loop.ancestor(Directive))

    # A loop with a reduction is refused, and so stays on the CPU.
    dof_loop = cell_loop


# -----------------------------------------------------------------------------
class _DoConcurrent:
    """
    Writes loops as "do concurrent", including those with a reduction.

    Kernels also get "!$acc routine seq", a comment to other compilers, so
    that nvfortran builds them for the GPU.
    """
    def __init__(self):
        self._loop = DoConcurrentTrans()
        self._routine = ACCRoutineTrans()
        self._pure = MarkKernelPureTrans()

    def prepare_kernel(self, kern):
        """ Makes a kernel pure and callable on the GPU. """
        self._pure.validate(kern)
        self._routine.apply(kern, **_routine_options(kern))
        self._pure.apply(kern)

    def prepare_routine(self, routine):
        """ Makes a routine that a kernel calls pure and callable. """
        self._pure.validate_routine(routine)
        self._routine.apply(routine, **_routine_options(routine))
        routine.symbol.is_pure = True

    def cell_loop(self, loop):
        """ Offloads a loop over cells. """
        self._loop.apply(loop)

    dof_loop = cell_loop


# How to write loops, and whether to add the calls that move data.
_SETTINGS = {
    "acc": (_OpenACC, False),
    "acc_uniform": (_OpenACC, False),
    "omp": (_OpenMP, False),
    "omp_uniform": (_OpenMP, False),
    "dc": (_DoConcurrent, True),
    "dc_emulated": (_DoConcurrent, True),
    "dc_managed": (_DoConcurrent, False),
    "dc_uniform": (_DoConcurrent, False),
}


# -----------------------------------------------------------------------------
def _correct_depths(subroutine):
    """
    If a kernel has both a stencil whose depth is a variable and a loop into
    the halo, PSyclone 3.3 declares the depth of the halo first in the PSy-layer
    and passes the depth of the stencil first in the algorithm. Both are
    integers, so nothing else notices. This changes what is passed.

    :param subroutine: the invoke to correct.

    """
    # pylint: disable=protected-access
    invoke = getattr(subroutine, "invoke", None)
    if not invoke:
        return
    halo = invoke._alg_unique_halo_depth_args
    stencil = invoke.stencil.unique_alg_vars
    if not (halo and stencil):
        return
    if __MAJOR__ != 3 or __MINOR__ != 3:
        raise InternalError(
            f"The arguments of '{subroutine.name}' have to be corrected for "
            f"PSyclone 3.3. Check whether this version still needs that")
    places = [index for index, name in enumerate(invoke._alg_unique_args)
              if name in halo or name in stencil]
    names = halo + [name for name in stencil if name not in halo]
    for index, name in zip(places, names):
        invoke._alg_unique_args[index] = name


# -----------------------------------------------------------------------------
def _simplify_operands(call, routine):
    """
    PSyclone replaces MATMUL only if both operands are arrays, and neither is
    also the result. This copies other operands to a local array first, if they
    are the result or have the form REAL(array, kind=...).

    :param call: a call of MATMUL.
    :param routine: the routine that contains it.

    """
    statement = call.ancestor(Assignment)
    if not statement or statement.rhs is not call:
        return
    for operand in call.arguments:
        array, element = operand, None
        if isinstance(operand, IntrinsicCall) and \
                operand.intrinsic is IntrinsicCall.Intrinsic.REAL and \
                operand.argument_names[1:] == ["kind"] and \
                isinstance(operand.arguments[1], Reference):
            array = operand.arguments[0]
            element = ScalarType(ScalarType.Intrinsic.REAL,
                                 operand.arguments[1].copy())
        elif not isinstance(operand, Reference) or \
                operand.symbol is not statement.lhs.symbol:
            continue
        if not isinstance(array, Reference) or \
                not isinstance(array.datatype, ArrayType):
            continue
        shape = array.datatype.shape
        if not all(isinstance(bounds, ArrayType.ArrayBounds) and
                   isinstance(bounds.lower, Literal) and
                   isinstance(bounds.upper, Literal) for bounds in shape):
            continue
        copy = routine.symbol_table.new_symbol(
            "operand", symbol_type=DataSymbol, datatype=ArrayType(
                element or array.datatype.elemental_type,
                [(bounds.lower.copy(), bounds.upper.copy())
                 for bounds in shape]))
        whole = ArrayReference.create(copy, [":"] * len(shape))
        operand.replace_with(whole)
        statement.parent.addchild(
            Assignment.create(whole.copy(), operand), statement.position)


# -----------------------------------------------------------------------------
def _replace_intrinsics(routine):
    """
    Replaces MATMUL and DOT_PRODUCT with loops, because nvfortran does not
    provide every version of them on the GPU.

    :param routine: the routine to change.

    """
    # DOT_PRODUCT goes first. PSyclone declares its loop variable in the routine
    # without a look at the variables of inner scopes, where MATMUL's are.
    for call in routine.walk(IntrinsicCall):
        if call.intrinsic is IntrinsicCall.Intrinsic.DOT_PRODUCT:
            DotProduct2CodeTrans().apply(call)
    for call in routine.walk(IntrinsicCall):
        if call.intrinsic is IntrinsicCall.Intrinsic.MATMUL:
            _simplify_operands(call, routine)
            Matmul2CodeTrans().apply(call)


def _colour_and_set_halos(subroutine):
    """
    Colours loops over cells that share dofs, and makes setval_c fill the
    first halo level.

    :param subroutine: the invoke to change.

    """
    rtrans = LFRicRedundantComputationTrans()
    ctrans = LFRicColourTrans()
    const = LFRicConstants()
    for loop in subroutine.loops():
        if (loop.iteration_space == "dof" and len(loop.kernels()) == 1 and
                loop.kernels()[0].name == "setval_c"):
            rtrans.apply(loop, options={"depth": 1})
    for loop in subroutine.loops():
        if (loop.iteration_space.endswith("cell_column") and
                loop.field_space.orig_name not in
                const.VALID_DISCONTINUOUS_NAMES):
            ctrans.apply(loop)


def _simplify(routine):
    """
    Replaces what a GPU, or a pure procedure, does not support.

    :param routine: the routine to change.

    """
    RemovePointersTrans().apply(routine)
    _replace_intrinsics(routine)


class _ModuleState:
    """
    What a PSy-layer module contains before a kernel is prepared for the GPU.
    A kernel that turns out to need the CPU must be used from its own module
    again, without any half prepared copies.
    """
    # pylint: disable=protected-access

    def __init__(self, kern, callees_trans):
        """
        :param kern: the kernel.
        :param callees_trans: prepares the routines that kernels call.
        """
        self._module = kern.ancestor(Container)
        self._routines = self._module.walk(Routine)
        self._symbols = [
            (table, table._symbols.copy()) for table in
            [self._module.symbol_table] +
            [routine.symbol_table for routine in self._routines]]
        self._kernels = [
            (other, other.routine and other.routine.copy(), other._schedules)
            for other in self._module.walk(CodedKern)
            if other.name == kern.name]
        self._callees_trans = callees_trans
        self._copied = callees_trans.copied.copy()
        self._passed = callees_trans.variables and \
            callees_trans.variables.passed.copy()

    def restore(self):
        """ Removes everything that was added since. """
        for routine in self._module.walk(Routine):
            if not any(routine is known for known in self._routines):
                routine.detach()
        for table, symbols in self._symbols:
            table._symbols = symbols
        for kern, routine, schedules in self._kernels:
            kern.routine = routine
            kern._schedules = schedules
        self._callees_trans.copied = self._copied
        if self._callees_trans.variables:
            self._callees_trans.variables.passed = self._passed


def _prepare_kernels(subroutine, backend, callees_trans):
    """
    :param subroutine: the invoke whose kernels should run on the GPU.
    :param backend: how to write the loops.
    :param callees_trans: prepares the routines that kernels call.

    :returns: the names of the kernels that have to stay on the CPU.
    :rtype: set[str]

    """
    mod_inline_trans = KernelModuleInlineTrans()
    on_cpu = set()
    for loop in subroutine.loops():
        for kern in loop.kernels():
            if isinstance(kern, LFRicBuiltIn):
                continue
            # Inlining replaces the kernel, so take its name first.
            name = kern.name.lower()
            before = _ModuleState(kern, callees_trans)
            try:
                if not kern.module_inline:
                    for routine in kern.get_callees():
                        callees_trans.before_copy(routine)
                mod_inline_trans.apply(kern)
                for routine in kern.get_callees():
                    callees_trans.apply(routine)
                    _simplify(routine)
                backend.prepare_kernel(kern)
                print(f"GPU kernel: {name}")
            except TransformationError as err:
                before.restore()
                on_cpu.add(name)
                print(f"CPU kernel: {name} because: {err.value}")
    return on_cpu


def trans(psyir):
    """
    Puts every loop it can on the GPU and the rest on CPU threads.

    :param psyir: the PSyIR of the PSy-layer.
    :type psyir: :py:class:`psyclone.psyir.nodes.FileContainer`

    """
    if OFFLOAD_DIRECTIVES not in _SETTINGS:
        print(f"LFRIC_OFFLOAD_DIRECTIVES must be one of {list(_SETTINGS)}, "
              f"but is '{OFFLOAD_DIRECTIVES}'.")
        sys.exit(-1)
    backend_class, move_data = _SETTINGS[OFFLOAD_DIRECTIVES]
    backend = backend_class()

    def prepare_routine(routine):
        _simplify(routine)
        backend.prepare_routine(routine)

    # Only WorkArrayTrans can complete what this does to a kernel.
    variables = ModuleVariablesTrans() \
        if backend_class is _DoConcurrent else None
    callees_trans = KernelCalleesTrans(prepare_routine, variables)
    cpu_region_trans = OMPParallelTrans()
    cpu_loop_trans = LFRicOMPLoopTrans()

    for subroutine in psyir.walk(Routine):
        print(f"Invoke '{subroutine.name}'")
        _correct_depths(subroutine)
        _colour_and_set_halos(subroutine)
        on_cpu = _prepare_kernels(subroutine, backend, callees_trans)

        for loop in subroutine.walk(Loop):
            if loop.loop_type in ("colours", "null"):
                continue
            kernels = [kern.name.lower() for kern in loop.kernels()]
            if not on_cpu.intersection(kernels):
                try:
                    if loop.loop_type == "dof":
                        backend.dof_loop(loop)
                    else:
                        backend.cell_loop(loop)
                    print(f"GPU loop: {kernels}")
                    continue
                except TransformationError as err:
                    print(f"CPU loop: {kernels} because: {err.value}")
                    if any(given_variables(routine) for kern in loop.kernels()
                           if not isinstance(kern, LFRicBuiltIn)
                           for routine in kern.get_callees()):
                        raise GenerationError(
                            f"{kernels} were changed to run on the GPU, and "
                            f"their loop cannot") from err
            if loop.ancestor(Directive):
                # Already part of a parallel loop.
                continue
            cpu_region_trans.apply(loop)
            cpu_loop_trans.apply(loop, options={"reprod": True})

        work_trans = WorkArrayTrans()
        for node in subroutine.children[:]:
            if node.walk(DoConcurrentDirective):
                work_trans.apply(node)

        if move_data:
            data_trans = DeviceDataTrans()
            for node in subroutine.children[:]:
                if node.walk(Loop):
                    data_trans.apply(node)
