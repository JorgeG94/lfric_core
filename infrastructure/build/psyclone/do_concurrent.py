##############################################################################
# (c) Crown copyright 2026 Met Office. All rights reserved.
# The file LICENCE, distributed with this code, contains details of the terms
# under which the code may be used.
##############################################################################
"""
PSyclone extension that writes parallel loops as Fortran "do concurrent".

PSyclone parallelises a loop by putting a directive around it. Here the loop
itself is written differently instead:

    do concurrent (cell = loop0_start:loop0_stop)
      call some_kernel_code(...)
    end do

so any compiler that maps "do concurrent" on to a GPU or on to threads (for
example nvfortran -stdpar) can run it, and any other compiler runs it in order.

Two things follow from the Fortran standard:

* every procedure called from the loop must be pure, so kernels have to be
  marked with MarkKernelPureTrans first;
* a sum, minimum or maximum over the loop needs a "reduce" clause, which is
  Fortran 2023.

Importing this module teaches PSyclone's Fortran writer about the new node.
PSyclone itself is not modified.
"""

from psyclone.domain.lfric.lfric_builtins import LFRicBuiltIn
from psyclone.psyGen import Kern
from psyclone.psyir.backend.fortran import FortranWriter
from psyclone.psyir.backend.visitor import VisitorError
from psyclone.psyir.nodes import (
    Assignment,
    BinaryOperation,
    Call,
    IntrinsicCall,
    Literal,
    Loop,
    Reference,
    RegionDirective,
    Routine,
    ScopingNode,
)
from psyclone.psyir.symbols import (
    ArgumentInterface,
    StaticInterface,
    UnsupportedFortranType,
)
from psyclone.psyir.transformations import TransformationError
from psyclone.psyir.transformations.parallel_loop_trans import (
    ParallelLoopTrans)

_REDUCTION_INTRINSICS = {
    IntrinsicCall.Intrinsic.MIN: "min",
    IntrinsicCall.Intrinsic.MAX: "max",
}


# -----------------------------------------------------------------------------
class DoConcurrentDirective(RegionDirective):
    """
    Marks the single loop it contains to be written as "do concurrent".

    It is a directive only so that the rest of PSyclone treats the loop as
    parallel, for example when it decides where to set a reduction variable to
    zero. No directive appears in the generated code.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Pairs of operator and variable name, found when the node is lowered.
        self.reductions = []

    def lower_to_language_level(self):
        """
        Lowers the loop and works out its reduction clauses.

        :returns: the lowered version of this node.
        :rtype: :py:class:`psyclone.psyir.nodes.Node`

        """
        table = self.scope.symbol_table
        symbols = [
            table.lookup_with_tag(f"AlgArgs_{kern.reduction_arg.text}")
            for kern in self.walk(Kern) if kern.is_reduction]
        node = super().lower_to_language_level()
        node.reductions = [(self._operator(node, symbol), symbol.name)
                           for symbol in symbols]
        return node

    @staticmethod
    def _operator(node, symbol):
        """
        :param node: the lowered loop.
        :param symbol: the reduction variable.

        :returns: the operator to use in the "reduce" clause.
        :rtype: str

        :raises VisitorError: if the reduction is not a supported one.

        """
        found = set()
        for assignment in node.walk(Assignment):
            if (not isinstance(assignment.lhs, Reference) or
                    assignment.lhs.symbol is not symbol):
                continue
            rhs = assignment.rhs
            if (isinstance(rhs, BinaryOperation) and
                    rhs.operator == BinaryOperation.Operator.ADD):
                found.add("+")
            elif isinstance(rhs, IntrinsicCall):
                found.add(_REDUCTION_INTRINSICS.get(rhs.intrinsic))
            else:
                found.add(None)
        if len(found) != 1 or None in found:
            raise VisitorError(
                f"Cannot write a 'reduce' clause for '{symbol.name}'")
        return found.pop()


# -----------------------------------------------------------------------------
def _doconcurrentdirective_node(self, node):
    """
    FortranWriter method for DoConcurrentDirective.

    :param node: the node to write.
    :type node: :py:class:`DoConcurrentDirective`

    :returns: the Fortran for the loop.
    :rtype: str

    """
    # pylint: disable=protected-access
    if len(node.dir_body.children) != 1 or not isinstance(node.dir_body[0],
                                                          Loop):
        raise VisitorError("A 'do concurrent' must contain exactly one loop")
    loop = node.dir_body[0]
    control = (f"{loop.variable.name} = {self._visit(loop.start_expr)}:"
               f"{self._visit(loop.stop_expr)}")
    step = loop.step_expr
    if not (isinstance(step, Literal) and step.value == "1"):
        control += f":{self._visit(step)}"

    clauses = "".join(f" reduce({operator}:{name})"
                      for operator, name in node.reductions)
    self._depth += 1
    body = "".join(self._visit(child) for child in loop.loop_body)
    self._depth -= 1
    return (f"{self._nindent}do concurrent ({control}){clauses}\n"
            f"{body}"
            f"{self._nindent}enddo\n")


FortranWriter.doconcurrentdirective_node = _doconcurrentdirective_node


# -----------------------------------------------------------------------------
class DoConcurrentTrans(ParallelLoopTrans):
    """
    Turns a loop into a "do concurrent" loop.

    PSyclone's own checks for a parallel loop apply: a loop over colours, or
    one whose iterations depend on each other, is refused.
    """

    def __str__(self):
        return "Write a loop as 'do concurrent'"

    def _directive(self, children, collapse=None):
        """
        :param children: the loop, as a one-item list.
        :param collapse: not supported.

        :returns: the new node.
        :rtype: :py:class:`DoConcurrentDirective`

        """
        return DoConcurrentDirective(children=children)

    @staticmethod
    def _with_reductions(node, options):
        """
        PSyclone sees a reduction as a dependence between iterations. Tell it
        to accept the ones that are given a "reduce" clause.
        """
        options = dict(options or {})
        names = [kern.reduction_arg.name for kern in node.walk(Kern)
                 if kern.is_reduction and isinstance(kern, LFRicBuiltIn)]
        options["ignore_dependencies_for"] = (
            list(options.get("ignore_dependencies_for", [])) + names)
        return options

    def validate(self, node, options=None, **kwargs):
        """
        :param node: the loop to transform.
        :param options: options for ParallelLoopTrans.

        :raises TransformationError: if the loop cannot be "do concurrent".

        """
        super().validate(node, options=self._with_reductions(node, options),
                         **kwargs)
        if options and options.get("collapse"):
            raise TransformationError(
                "DoConcurrentTrans does not support 'collapse'")
        for kern in node.walk(Kern):
            if isinstance(kern, LFRicBuiltIn):
                continue
            if kern.is_reduction:
                raise TransformationError(
                    f"Kernel '{kern.name}' computes a reduction. Only "
                    f"built-ins can do that inside 'do concurrent'")
            for routine in kern.get_callees():
                if not routine.symbol.is_pure:
                    raise TransformationError(
                        f"Kernel '{kern.name}' is not pure")

    def apply(self, node, options=None, **kwargs):
        """
        :param node: the loop to transform.
        :param options: options for ParallelLoopTrans.
        """
        # Only the dictionary form can carry the reduction names through to
        # both the checks and the transformation.
        self.validate(node, options=options, **kwargs)
        super().apply(node, options=self._with_reductions(node, options),
                      **kwargs)


# -----------------------------------------------------------------------------
def only_read(node):
    """
    PSyclone takes every argument of a call to be written.

    :param node: a reference to a variable.

    :returns: whether it is an argument of a call that only reads it.
    :rtype: bool

    """
    call = node.parent
    if not isinstance(call, Call) or isinstance(call, IntrinsicCall) or \
            node is call.routine:
        return False
    index = [arg is node for arg in call.arguments].index(True)
    if call.argument_names[index]:
        return False
    return all(
        routine.symbol_table.argument_list[index].interface.access is
        ArgumentInterface.Access.READ for routine in call.get_callees())


class MarkKernelPureTrans:
    """
    Declares a kernel subroutine "pure", after checking that it qualifies.

    The kernel must already have been copied into the PSy-layer module, since
    the original source is not changed.
    """

    def validate(self, kern):
        """
        :param kern: the kernel to check.

        :raises TransformationError: if a "pure" version would be invalid.

        """
        for routine in kern.get_callees():
            if not kern.ancestor(Routine).parent or \
                    routine.parent is not kern.ancestor(Routine).parent:
                raise TransformationError(
                    f"Kernel '{kern.name}' has not been copied into the "
                    f"PSy-layer module")
            self.validate_routine(routine)

    def apply(self, kern):
        """
        :param kern: the kernel to declare "pure".
        """
        self.validate(kern)
        for routine in kern.get_callees():
            routine.symbol.is_pure = True

    @staticmethod
    def validate_routine(routine):
        """
        :param routine: the kernel subroutine to check.

        :raises TransformationError: if it breaks a rule for pure procedures.

        """
        def refuse(reason):
            raise TransformationError(
                f"'{routine.name}' cannot be pure: {reason}")

        table = routine.symbol_table
        for symbol in table.argument_list:
            if symbol.interface.access == ArgumentInterface.Access.UNKNOWN:
                refuse(f"argument '{symbol.name}' has no intent")

        scopes = routine.walk(ScopingNode)
        own = {symbol for scope in scopes
               for symbol in scope.symbol_table.symbols
               if not symbol.is_import}
        for scope in scopes:
            for symbol in scope.symbol_table.datasymbols:
                if symbol.is_constant or symbol.is_argument:
                    continue
                if isinstance(symbol.interface, StaticInterface):
                    refuse(f"'{symbol.name}' is saved between calls")
                if isinstance(symbol.datatype, UnsupportedFortranType):
                    text = symbol.datatype.declaration.lower()
                    # An initial value implies "save", a pointer can reach
                    # data outside the kernel.
                    if "save" in text or "=" in text.split("::")[-1] or \
                            "pointer" in text:
                        refuse(f"declaration '{text}'")

        for call in routine.walk(Call):
            if not call.is_pure:
                refuse(f"it calls '{call.routine.name}'")

        for signature, accesses in routine.reference_accesses().items():
            if not accesses.is_written():
                continue
            if any(access.node.symbol not in own and
                   not only_read(access.node)
                   for access in accesses.all_write_accesses
                   if isinstance(access.node, Reference)):
                refuse(f"it writes to '{signature}', which is not its own")
