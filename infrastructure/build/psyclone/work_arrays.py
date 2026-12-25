##############################################################################
# (c) Crown copyright 2026 Met Office. All rights reserved.
# The file LICENCE, distributed with this code, contains details of the terms
# under which the code may be used.
##############################################################################
"""
PSyclone extension that moves the work arrays of kernels out of GPU loops.

A kernel may declare a local array whose size it is given at run time:

    real(kind=r_def), dimension(0:nlayers-1) :: idx2

On a GPU every column then allocates memory while the loop runs. nvfortran
takes it from a small heap, which is slow and fails when the heap is full.

Here the kernel gets a copy, with "_work" added to its name, in which such
arrays are arguments. The PSy-layer hands each column its own part of memory
that was allocated once, by LFRic's kernel_work_mod. So that this memory stays
small, a long loop is cut into batches of columns:

    call work_count(idx2_work, nlayers)
    work_batch = work_batch_size(loop0_stop - loop0_start + 1)
    call work_array(idx2_work, nlayers, work_batch)
    do work_first = loop0_start, loop0_stop, work_batch
      do concurrent (cell = work_first:min(work_first + work_batch - 1, &
                                           loop0_stop))
        call some_kernel_code_work(..., work_batch, &
                                   cell - work_first + 1, idx2_work)
      end do
    end do

The kernel then uses idx2(work_cell,k) where it had idx2(k), so the values of
all columns at one level are next to each other. GPU threads that run in step
work on neighbouring columns, and can fetch their values together. This does
not work for an array that the kernel passes on to another routine, because
that routine expects a column in one piece. Such an array keeps its levels
together, and the kernel gets idx2_work(:,cell - work_first + 1). Setting
LFRIC_GPU_WORK_LAYOUT=levels when building does this for all arrays, to compare
the two.

A routine that a kernel calls may have such arrays too. They are first moved
from there to the kernel, and then out of the loop with the kernel's own.

An array stays where it is, and a message says so, if its size cannot be worked
out before the loop. The source of the kernel is not changed.

"""
import os

from psyclone.domain.lfric import LFRicTypes
from psyclone.psyir.nodes import (
    ArrayReference,
    Assignment,
    BinaryOperation,
    Call,
    CodeBlock,
    Container,
    IntrinsicCall,
    Literal,
    Loop,
    Node,
    Range,
    Reference,
    RegionDirective,
    Routine,
    Schedule,
    StructureReference,
    UnaryOperation,
    WhileLoop,
)
from psyclone.psyir.symbols import (
    ArgumentInterface,
    ArrayType,
    AutomaticInterface,
    ContainerSymbol,
    DataSymbol,
    ImportInterface,
    RoutineSymbol,
    ScalarType,
    SymbolError,
    UnsupportedFortranType,
)
from psyclone.errors import GenerationError
from psyclone.psyGen import Transformation
from psyclone.psyir.backend.fortran import FortranWriter
from psyclone.psyir.transformations import TransformationError

from do_concurrent import DoConcurrentDirective, only_read
from module_variables import copy_before_loop, given_variables

_MODULE = "kernel_work_mod"

_ADD = BinaryOperation.Operator.ADD
_SUB = BinaryOperation.Operator.SUB
_MUL = BinaryOperation.Operator.MUL
_DIV = BinaryOperation.Operator.DIV
_MIN = IntrinsicCall.Intrinsic.MIN
_MAX = IntrinsicCall.Intrinsic.MAX
_MAXVAL = IntrinsicCall.Intrinsic.MAXVAL


class _Unsuitable(Exception):
    """ Says why something has to stay as it is. """


def _one():
    """ :returns: the number 1. """
    return Literal("1", LFRicTypes("LFRicIntegerScalarDataType")())


# -----------------------------------------------------------------------------
class WorkArrayNode(RegionDirective):
    """
    Marks an outermost loop nest whose kernels may have work arrays. They are
    moved when it is lowered, because only then are the kernels' arguments
    known. The node never appears in the generated code.
    """

    def lower_to_language_level(self):
        """
        Lowers the loop nest and moves the work arrays out of it.

        :returns: the lowered loop nest.
        :rtype: :py:class:`psyclone.psyir.nodes.Node`

        """
        for child in self.dir_body.children[:]:
            child.lower_to_language_level()
        before = []
        for directive in self.walk(DoConcurrentDirective):
            before += self._move_out(directive)

        parent, position = self.parent, self.position
        nest = [child.detach() for child in self.dir_body.children[:]]
        self.detach()
        for offset, node in enumerate(before + nest):
            parent.addchild(node, position + offset)
        return nest[-1]

    def _move_out(self, directive):
        """
        :param directive: a lowered loop over cells.
        :type directive: :py:class:`DoConcurrentDirective`

        :returns: what to do before the loop nest.
        :rtype: list[:py:class:`psyclone.psyir.nodes.Node`]

        """
        loop = directive.dir_body[0]
        table = self.ancestor(Routine).symbol_table
        work, copies = [], []
        for call in loop.loop_body.walk(Call):
            if isinstance(call, IntrinsicCall):
                continue
            work += self._change_call(call, loop, table, copies)
        if not work:
            return copies

        integer = LFRicTypes("LFRicIntegerScalarDataType")
        batch = _shared_symbol(table, "work_batch", integer())
        first = _shared_symbol(table, "work_first", integer())

        before = copies + [
            Call.create(_procedure(table, "work_count"),
                        [Reference(symbol), size.copy()])
            for symbol, size, _ in work]
        before.append(Assignment.create(
            Reference(batch),
            Call.create(_procedure(table, "work_batch_size", integer()),
                        [self._number_of_cells(loop)])))
        for symbol, size, is_by_cell in work:
            extents = [size.copy(), Reference(batch)]
            if is_by_cell:
                extents.reverse()
            before.append(Call.create(_procedure(table, "work_array"),
                                      [Reference(symbol), *extents]))

        # One batch after another, and the cells of a batch in parallel.
        start, stop = loop.start_expr.copy(), loop.stop_expr.copy()
        loop.start_expr.replace_with(Reference(first))
        loop.stop_expr.replace_with(IntrinsicCall.create(
            _MIN,
            [BinaryOperation.create(
                _SUB,
                BinaryOperation.create(_ADD, Reference(first),
                                       Reference(batch)),
                _one()),
             stop.copy()]))
        parent, position = directive.parent, directive.position
        parent.addchild(
            Loop.create(first, start, stop, Reference(batch),
                        [directive.detach()]), position)
        return before

    def _change_call(self, call, loop, table, copies):
        """
        Makes a call use a version of the kernel without work arrays.

        :param call: a kernel call.
        :param loop: the loop over cells that contains the call.
        :param table: the symbol table of the invoke.
        :param copies: statements to put before the loop nest. This adds \
                       those that copy variables of modules.

        :returns: the memory that the kernel needs: a pointer for each array, \
                  the number of elements for one cell, and whether the cells \
                  come before the elements.
        :rtype: list[tuple[DataSymbol, Node, bool]]

        """
        try:
            kernel = _find_kernel(call)
        except _Unsuitable as err:
            if any(given_variables(routine) for routine in
                   self.ancestor(Container).walk(Routine)):
                # One of them may be the kernel, and be given nothing.
                raise GenerationError(
                    f"'{call.routine.name}' may use variables of modules, "
                    f"but {err}") from err
            print(f"Work arrays of '{call.routine.name}' stay: {err}")
            return []
        variables = given_variables(kernel)
        try:
            if not _work_arrays(kernel):
                raise _Unsuitable("")
            step = loop.step_expr
            if not (isinstance(step, Literal) and step.value == "1"):
                raise _Unsuitable("the step of the loop is not one")
            self._number_of_cells(loop)
            arrays = _work_arrays(kernel)
        except _Unsuitable as err:
            if str(err):
                print(f"Work arrays of '{call.routine.name}' stay: {err}")
            arrays = []

        # Kernels are shared by the invokes of a module, so an array is moved
        # out of the kernel only if every call could provide it. That depends
        # on the call, so the version is named after the arrays it lacks.
        sizes = {}
        for symbol in arrays:
            try:
                sizes[symbol.name] = _size(symbol, kernel, call, loop, table)
            except _Unsuitable as err:
                print(f"Work array '{symbol.name}' of '{kernel.name}' stays: "
                      f"{err}")
        if not (sizes or variables):
            return []
        by_cell = _arrays_by_cell(kernel, list(sizes))
        version = _kernel_version(
            kernel, list(sizes), by_cell,
            [symbol.name for symbol, _, _ in variables])

        work = []
        if sizes:
            slot = BinaryOperation.create(
                _ADD,
                BinaryOperation.create(
                    _SUB, Reference(loop.variable),
                    Reference(_shared_symbol(
                        table, "work_first",
                        LFRicTypes("LFRicIntegerScalarDataType")()))),
                _one())
        if by_cell:
            call.addchild(Reference(_shared_symbol(
                table, "work_batch",
                LFRicTypes("LFRicIntegerScalarDataType")())))
            call.addchild(slot.copy())
        for name, size in sizes.items():
            symbol = _work_pointer(
                kernel.symbol_table.lookup(name), table)
            work.append((symbol, size, name in by_cell))
            call.addchild(
                Reference(symbol) if name in by_cell else
                ArrayReference.create(symbol, [":", slot.copy()]))
        for symbol, module, name in variables:
            local, copy = copy_before_loop(symbol, module, name, table)
            copies.append(copy)
            call.addchild(Reference(local))
        call.routine.symbol = version
        print(f"Moved out of '{kernel.name}': "
              f"{', '.join([*sizes, *(name for _, _, name in variables)])}")
        return work

    @staticmethod
    def _number_of_cells(loop):
        """
        :param loop: a loop over cells, perhaps those of one colour.

        :returns: the most cells that the loop can have.
        :rtype: :py:class:`psyclone.psyir.nodes.Node`

        """
        stop = loop.stop_expr.copy()
        outer = loop.ancestor(Loop)
        if outer:
            # The limit is an element of an array, for the current colour.
            stop = _over_all(stop, outer.variable)
        return BinaryOperation.create(
            _ADD, BinaryOperation.create(_SUB, stop, loop.start_expr.copy()),
            _one())


# -----------------------------------------------------------------------------
def _over_all(node, variable):
    """
    :param node: an expression.
    :param variable: the variable of a loop.

    :returns: a value that the expression does not exceed in the loop.
    :rtype: :py:class:`psyclone.psyir.nodes.Node`

    :raises _Unsuitable: if that cannot be told.

    """
    def uses(tree):
        return any(ref.symbol is variable for ref in tree.walk(Reference))

    if not uses(node):
        return node
    # pylint: disable=unidiomatic-typecheck
    if type(node) is not ArrayReference:
        raise _Unsuitable(f"'{node.debug_string()}' differs between cells")
    indices = []
    for index in node.indices:
        indices.append(":" if uses(index) else index.copy())
    return IntrinsicCall.create(
        _MAXVAL, [ArrayReference.create(node.symbol, indices)])


def _varies(node):
    """
    :param node: an expression from _in_invoke.

    :returns: whether it stands for something that differs between cells.
    :rtype: bool

    """
    return any(call.intrinsic is _MAXVAL for call in node.walk(IntrinsicCall))


def _find_kernel(call):
    """
    :param call: a kernel call.

    :returns: the kernel, which must be in the PSy-layer module.
    :rtype: :py:class:`psyclone.psyir.nodes.Routine`

    :raises _Unsuitable: if it is not known which routine is called.

    """
    try:
        candidates = call.get_callees()
    except (NotImplementedError, SymbolError) as err:
        raise _Unsuitable(f"its source is not known ({err})") from err
    for routine in candidates:
        _take_from_callees(routine)
    if not any(_work_arrays(routine) or given_variables(routine)
               for routine in candidates):
        return candidates[0]
    if len(candidates) > 1:
        candidates = [routine for routine in candidates
                      if _matches(call, routine)]
    if len(candidates) != 1:
        raise _Unsuitable("cannot tell which version of it is called")
    return candidates[0]


def _matches(call, routine):
    """
    :param call: a call to a generic kernel.
    :param routine: one of the routines behind the generic name.

    :returns: whether the arguments of the call have the precisions that the \
              routine declares.
    :rtype: bool

    """
    dummies = routine.symbol_table.argument_list
    if len(dummies) != len(call.arguments):
        return False
    for dummy, actual in zip(dummies, call.arguments):
        if not isinstance(actual, Reference):
            continue
        # PSyclone gets the type of some integer arguments wrong, so only real
        # numbers are compared.
        types = [_element_type(dummy), _element_type(actual.symbol)]
        if all(given and given.intrinsic is ScalarType.Intrinsic.REAL
               for given in types) and _kind(types[0]) != _kind(types[1]):
            return False
    return True


# The kinds of constants_mod that a kernel may use under another name. LFRic
# chooses them when it is compiled, so versions of a kernel for "real32" and
# "real64" can only be told apart with these.
_KIND_MACROS = {
    "r_def": ("RDEF_PRECISION", "64"),
    "r_solver": ("R_SOLVER_PRECISION", "32"),
    "r_tran": ("R_TRAN_PRECISION", "64"),
    "r_bl": ("R_BL_PRECISION", "64"),
}

_FIXED_KINDS = {"r_single": "real32", "r_double": "real64"}


def _kind(datatype):
    """
    :param datatype: the type of a number.

    :returns: its kind, in a form that can be compared.
    :rtype: str

    """
    precision = datatype.precision
    name = getattr(precision, "name", None) or \
        getattr(getattr(precision, "symbol", None), "name", None) or \
        str(precision)
    name = name.lower()
    if name in _FIXED_KINDS:
        return _FIXED_KINDS[name]
    if name in _KIND_MACROS:
        macro, default = _KIND_MACROS[name]
        return f"real{os.getenv(macro, default)}"
    return name


def _element_type(symbol):
    """
    :param symbol: a variable.

    :returns: the type of the variable or of its elements, or None.
    :rtype: Optional[:py:class:`ScalarType`]

    """
    datatype = getattr(symbol, "datatype", None)
    if isinstance(datatype, UnsupportedFortranType):
        datatype = datatype.partial_datatype
    if isinstance(datatype, ArrayType):
        datatype = datatype.elemental_type
    return datatype if isinstance(datatype, ScalarType) else None


# -----------------------------------------------------------------------------
def _take_from_callees(routine):
    """
    Moves work arrays from the routines that a routine calls to the routine
    itself. Calls that need the same array share one, as only one of them runs
    at a time.

    :param routine: a routine in the PSy-layer module.

    """
    module = routine.ancestor(Container)
    shared = {}
    for call in routine.walk(Call):
        if isinstance(call, IntrinsicCall):
            continue
        try:
            callee = _find_kernel(call)
        except _Unsuitable as err:
            print(f"Work arrays of '{call.routine.name}' stay: {err}")
            continue
        if callee is routine or callee.ancestor(Container) is not module:
            continue
        sizes = {}
        for symbol in _work_arrays(callee):
            try:
                if callee.return_symbol:
                    raise _Unsuitable("it belongs to a function")
                sizes[symbol.name] = _number_of_elements(
                    symbol,
                    # pylint: disable=cell-var-from-loop
                    lambda limit: _in_caller(limit, callee, call, routine))
            except _Unsuitable as err:
                print(f"Work array '{symbol.name}' of '{callee.name}' stays: "
                      f"{err}")
        if not sizes:
            continue
        by_cell = _arrays_by_cell(callee, list(sizes))
        version = _kernel_version(callee, list(sizes), by_cell)
        if by_cell:
            # The kernel's array is for one cell. This changes when it is
            # moved on, see _store_by_cell.
            call.addchild(_one())
            call.addchild(_one())
        for name, size in sizes.items():
            key = (callee.name, name, size.debug_string())
            if key not in shared:
                element = _element_type(callee.symbol_table.lookup(name))
                shared[key] = routine.symbol_table.new_symbol(
                    name, symbol_type=DataSymbol,
                    datatype=ArrayType(
                        _local_type(element, routine),
                        [_one(), size.copy()] if name in by_cell
                        else [size.copy()]))
            call.addchild(Reference(shared[key]))
        call.routine.symbol = version


def _local_type(element, routine):
    """
    :param element: the type of an array's elements in one routine.
    :param routine: another routine.

    :returns: the same type for use in the other routine.
    :rtype: :py:class:`psyclone.psyir.symbols.ScalarType`

    """
    precision = element.precision
    kind = getattr(precision, "symbol", precision)
    if not isinstance(kind, DataSymbol) or not kind.is_import:
        return element
    kind = _import(kind, routine.symbol_table)
    return ScalarType(
        element.intrinsic,
        Reference(kind) if isinstance(precision, Reference) else kind)


def _assignments_before(reference):
    """
    :param reference: a use of a local variable.

    :returns: the assignments that may have given the variable its value.
    :rtype: list[:py:class:`psyclone.psyir.nodes.Assignment`]

    """
    def inside(node):
        return [assignment for assignment in node.walk(Assignment)
                if assignment.lhs.symbol is reference.symbol]

    found = []
    cursor = reference
    while not isinstance(cursor, Routine):
        if isinstance(cursor.parent, Schedule):
            for statement in reversed(cursor.parent[:cursor.position]):
                found += inside(statement)
                if isinstance(statement, Assignment) and inside(statement):
                    return found
        cursor = cursor.parent
        if isinstance(cursor, (Loop, WhileLoop)):
            # It may come from an earlier iteration.
            found += [assignment for assignment in inside(cursor)
                      if not any(assignment is known for known in found)]
    return found


def _limit(node, routine, which, seen=()):
    """
    Finds a value that an expression does not exceed (or is not less than),
    whenever a routine evaluates it.

    :param node: an integer expression in the routine.
    :param routine: the routine.
    :param which: _MAX for the largest value, or _MIN for the smallest.
    :param seen: the variables that led to this expression.

    :returns: the value, in terms of what the routine is given.
    :rtype: :py:class:`psyclone.psyir.nodes.Node`

    :raises _Unsuitable: if it cannot be told.

    """
    def is_given(ref):
        symbol = ref.symbol
        return isinstance(symbol, DataSymbol) and (
            symbol.is_constant or symbol.is_import or
            (symbol.is_argument and
             symbol.interface.access is ArgumentInterface.Access.READ))

    if all(is_given(ref) for ref in node.walk(Reference)):
        return node.copy()

    other = _MIN if which is _MAX else _MAX
    if isinstance(node, BinaryOperation) and node.operator in (_ADD, _SUB):
        return BinaryOperation.create(
            node.operator,
            _limit(node.children[0], routine, which, seen),
            _limit(node.children[1], routine,
                   which if node.operator is _ADD else other, seen))
    if isinstance(node, IntrinsicCall) and node.intrinsic in (_MIN, _MAX):
        return IntrinsicCall.create(
            node.intrinsic, [_limit(argument, routine, which, seen)
                             for argument in node.arguments])

    # pylint: disable=unidiomatic-typecheck
    if type(node) is Reference and not node.symbol.is_argument and \
            node.symbol not in seen and \
            not any(loop.variable is node.symbol
                    for loop in routine.walk(Loop)) and \
            not any(ref.symbol is node.symbol and
                    isinstance(ref.parent, Call) and
                    not isinstance(ref.parent, IntrinsicCall) and
                    not only_read(ref) for ref in routine.walk(Reference)):
        values = [_limit(assignment.rhs, routine, which, (*seen, node.symbol))
                  for assignment in _assignments_before(node)]
        if values:
            return values[0] if len(values) == 1 else \
                IntrinsicCall.create(which, values)
    raise _Unsuitable(f"its size depends on '{node.debug_string()}', which "
                      f"'{routine.name}' computes")


def _in_caller(node, callee, call, routine):
    """
    Rewrites an expression from a routine so that its caller can evaluate it
    before it does anything else.

    :param node: the expression.
    :param callee: the routine that contains it.
    :param call: a call to the routine.
    :param routine: the caller.

    :returns: the new expression.
    :rtype: :py:class:`psyclone.psyir.nodes.Node`

    :raises _Unsuitable: if that is not possible.

    """
    def convert(symbol):
        arguments = callee.symbol_table.argument_list
        return _limit(call.arguments[arguments.index(symbol)], routine, _MAX)

    return _convert(node, callee, convert, routine.symbol_table)


def _work_arrays(routine):
    """
    :param routine: a kernel.

    :returns: its local arrays with a size that is known only at run time.
    :rtype: list[:py:class:`DataSymbol`]

    """
    found = []
    for symbol in routine.symbol_table.datasymbols:
        if (not isinstance(symbol.interface, AutomaticInterface) or
                symbol.is_constant or symbol.initial_value or
                not isinstance(symbol.datatype, ArrayType)):
            continue
        if any(not _is_constant(ref.symbol)
               for bounds in symbol.datatype.shape
               for limit in _limits(bounds)
               for ref in limit.walk(Reference)):
            found.append(symbol)
    return found


def _limits(bounds):
    """
    :param bounds: one dimension of an array.

    :returns: its lower and upper limits.
    :rtype: tuple[Node]

    """
    if not isinstance(bounds, ArrayType.ArrayBounds):
        return ()
    return tuple(limit for limit in (bounds.lower, bounds.upper)
                 if isinstance(limit, Node))


def _is_constant(symbol):
    """
    :param symbol: a symbol in the declaration of an array.

    :returns: whether its value is known when the kernel is compiled. Whatever \
              a kernel imports is taken to be a parameter.
    :rtype: bool

    """
    return (symbol.is_import or symbol.is_unresolved or
            (isinstance(symbol, DataSymbol) and symbol.is_constant) or
            isinstance(symbol, RoutineSymbol))


def _size(symbol, kernel, call, loop, table):
    """
    :param symbol: a work array.
    :param kernel: the kernel that declares it.
    :param call: a call to the kernel.
    :param loop: the loop over cells that contains the call.
    :param table: the symbol table of the invoke.

    :returns: the number of elements, in terms of the variables of the invoke.
    :rtype: :py:class:`psyclone.psyir.nodes.Node`

    :raises _Unsuitable: if the array cannot be moved.

    """
    if not isinstance(_element_type(symbol), ScalarType) or \
            _element_type(symbol).intrinsic not in (
                ScalarType.Intrinsic.REAL, ScalarType.Intrinsic.INTEGER,
                ScalarType.Intrinsic.BOOLEAN):
        raise _Unsuitable("its type is not supported")
    return _number_of_elements(
        symbol, lambda limit: _in_invoke(limit, kernel, call, loop, table))


def _number_of_elements(symbol, convert):
    """
    :param symbol: an array.
    :param convert: a function that rewrites a limit for use somewhere else.

    :returns: the number of elements, in terms of what convert returns.
    :rtype: :py:class:`psyclone.psyir.nodes.Node`

    :raises _Unsuitable: if it cannot be told.

    """
    size = None
    for bounds in symbol.datatype.shape:
        limits = _limits(bounds)
        if len(limits) != 2:
            raise _Unsuitable("its shape is not known")
        lower, upper = [convert(limit) for limit in limits]
        if isinstance(lower, Literal) and lower.value == "1":
            extent = upper
        elif isinstance(lower, Literal) and lower.value == "0" and \
                isinstance(upper, BinaryOperation) and \
                upper.operator is _SUB and \
                isinstance(upper.children[1], Literal) and \
                upper.children[1].value == "1":
            # 0:n-1 is by far the most common shape
            extent = upper.children[0].copy()
        else:
            if _varies(lower):
                raise _Unsuitable("its lower limit differs between cells")
            extent = BinaryOperation.create(
                _ADD, BinaryOperation.create(_SUB, upper, lower), _one())
        if size is None or (isinstance(size, Literal) and size.value == "1"):
            size = extent
        else:
            size = BinaryOperation.create(_MUL, size, extent)
    return size


def _in_invoke(node, kernel, call, loop, table):
    """
    Rewrites an expression from a kernel so that the invoke can evaluate it.

    :param node: the expression.
    :param kernel: the kernel.
    :param call: a call to the kernel.
    :param loop: the loop over cells that contains the call.
    :param table: the symbol table of the invoke.

    :returns: the new expression. If a part of it differs between cells, that \
              part has the largest value for any cell.
    :rtype: :py:class:`psyclone.psyir.nodes.Node`

    :raises _Unsuitable: if that is not possible.

    """
    def convert(symbol):
        arguments = kernel.symbol_table.argument_list
        actual = call.arguments[arguments.index(symbol)]
        if actual.walk(StructureReference):
            raise _Unsuitable(f"its size depends on '{actual.debug_string()}'")
        actual = _over_all(actual.copy(), loop.variable)
        outer = loop.ancestor(Loop)
        return _over_all(actual, outer.variable) if outer else actual

    return _convert(node, kernel, convert, table)


def _convert(node, routine, convert_argument, table):
    """
    Rewrites an expression from a routine for use in another one.

    :param node: the expression.
    :param routine: the routine that contains it.
    :param convert_argument: a function that returns the new expression for an \
        argument of the routine.
    :param table: the symbol table of the other routine.

    :returns: the new expression.
    :rtype: :py:class:`psyclone.psyir.nodes.Node`

    :raises _Unsuitable: if that is not possible.

    """
    def convert(child):
        return _convert(child, routine, convert_argument, table)

    # pylint: disable=unidiomatic-typecheck
    if isinstance(node, Literal):
        return Literal(node.value, _one().datatype) \
            if node.datatype.intrinsic is ScalarType.Intrinsic.INTEGER \
            else node.copy()

    if isinstance(node, (BinaryOperation, UnaryOperation, IntrinsicCall)):
        if isinstance(node, IntrinsicCall) and node.intrinsic.name not in (
                "MAX", "MIN"):
            raise _Unsuitable(f"its size depends on '{node.debug_string()}'")
        parts = [convert(child) for child in (
            node.arguments if isinstance(node, IntrinsicCall)
            else node.children)]
        if isinstance(node, IntrinsicCall):
            return IntrinsicCall.create(node.intrinsic, parts)
        # The largest value of a - b is not that of a less that of b.
        if isinstance(node, UnaryOperation) or \
                node.operator not in (_ADD, _MUL):
            if _varies(parts[-1]):
                raise _Unsuitable(
                    f"its size depends on '{node.debug_string()}'")
        if isinstance(node, UnaryOperation):
            return UnaryOperation.create(node.operator, parts[0])
        return BinaryOperation.create(node.operator, *parts)

    if type(node) is not Reference:
        raise _Unsuitable(f"its size depends on '{node.debug_string()}'")

    symbol = node.symbol
    if symbol in routine.symbol_table.argument_list:
        return convert_argument(symbol)
    if symbol.is_import:
        return Reference(_import(symbol, table))
    if isinstance(symbol, DataSymbol) and symbol.is_constant and \
            symbol.initial_value:
        return convert(symbol.initial_value)
    raise _Unsuitable(f"its size depends on '{symbol.name}'")


# -----------------------------------------------------------------------------
def _import(symbol, table):
    """
    :param symbol: a symbol that a kernel imports.
    :param table: the symbol table of the invoke.

    :returns: the same symbol for use in the invoke.
    :rtype: :py:class:`psyclone.psyir.symbols.Symbol`

    :raises _Unsuitable: if the name means something else there.

    """
    module = symbol.interface.container_symbol.name
    found = table.lookup(symbol.name, otherwise=None)
    if found:
        if found.is_import and \
                found.interface.container_symbol.name.lower() == \
                module.lower():
            return found
        raise _Unsuitable(f"'{symbol.name}' has two meanings")
    container = table.lookup(module, otherwise=None)
    if not container:
        container = ContainerSymbol(module)
        table.add(container)
    new = symbol.copy()
    new.interface = ImportInterface(container,
                                    orig_name=symbol.interface.orig_name)
    table.add(new)
    return new


def _shared_symbol(table, name, datatype):
    """
    :param table: the symbol table of the invoke.
    :param name: the name of a local variable.
    :param datatype: its type.

    :returns: the variable, which is created the first time.
    :rtype: :py:class:`psyclone.psyir.symbols.DataSymbol`

    """
    return table.find_or_create_tag(
        f"{_MODULE}:{name}", root_name=name, symbol_type=DataSymbol,
        datatype=datatype)


def _procedure(table, name, datatype=None):
    """
    :param table: the symbol table of the invoke.
    :param name: a procedure in kernel_work_mod.
    :param datatype: the type of its result, if it is a function.

    :returns: the symbol of the procedure, which is imported if necessary.
    :rtype: :py:class:`psyclone.psyir.symbols.RoutineSymbol`

    """
    module = table.find_or_create_tag(_MODULE, symbol_type=ContainerSymbol)
    options = {"datatype": datatype} if datatype else {}
    return table.find_or_create_tag(
        f"{_MODULE}:{name}", root_name=name, symbol_type=RoutineSymbol,
        interface=ImportInterface(module), **options)


def _work_pointer(symbol, table):
    """
    :param symbol: a work array of a kernel.
    :param table: the symbol table of the invoke.

    :returns: a new pointer to memory for the array in every cell of a batch.
    :rtype: :py:class:`psyclone.psyir.symbols.DataSymbol`

    """
    element = _element_type(symbol)
    precision = element.precision
    kind = getattr(precision, "symbol", precision)
    if isinstance(kind, DataSymbol) and kind.is_import:
        kind = _import(kind, table)
        element = ScalarType(
            element.intrinsic,
            Reference(kind) if isinstance(precision, Reference) else kind)
    name = table.next_available_name(f"{symbol.name}_work")
    # The writer knows how to put the type of a number into words.
    text = FortranWriter().gen_vardecl(DataSymbol("x", element))
    text = text.split("::", maxsplit=1)[0].strip()
    pointer = DataSymbol(name, UnsupportedFortranType(
        f"{text}, pointer, contiguous :: {name}(:,:)",
        partial_datatype=ArrayType(
            element, [ArrayType.Extent.DEFERRED, ArrayType.Extent.DEFERRED])))
    table.add(pointer)
    return pointer


# The arguments of a kernel with arrays in which the cells come first: the number
# of cells in the arrays, and the one to work on.
_CELL_ARGUMENTS = ["work_cells", "work_cell"]


def _arrays_by_cell(kernel, names):
    """
    :param kernel: a kernel in the PSy-layer module.
    :param names: the work arrays that it is to get as arguments.

    :returns: those of which the values of all cells at one level can be next \
              to each other. This does not depend on the call.
    :rtype: list[str]

    """
    if os.getenv("LFRIC_GPU_WORK_LAYOUT", "cells") == "levels" or \
            any(name in kernel.symbol_table for name in _CELL_ARGUMENTS):
        return []
    found = []
    for name in names:
        reason = _needs_one_piece(kernel.symbol_table.lookup(name), kernel)
        if reason:
            print(f"Work array '{name}' of '{kernel.name}' keeps its levels "
                  f"together: {reason}")
        else:
            found.append(name)
    # The arrays that go to one call of a routine are for the same cells.
    calls = [_arrays_with_cells(call) for call in kernel.walk(Call)]
    while True:
        lost = [symbol.name for symbols in calls for symbol in symbols
                if symbol.name in found and
                not all(other.name in found for other in symbols)]
        if not lost:
            return found
        found = [name for name in found if name not in lost]


def _arrays_with_cells(call):
    """
    :param call: a call in a kernel.

    :returns: the arguments with a dimension for cells, if the call is to a \
              version of a routine that _store_by_cell has changed.
    :rtype: list[:py:class:`DataSymbol`]

    """
    if isinstance(call, IntrinsicCall):
        return []
    container = call.ancestor(Container)
    callee = container.find_routine_psyir(
        call.routine.name, allow_private=True) if container else None
    if not callee:
        return []
    dummies = callee.symbol_table.argument_list
    cells = [dummy for dummy in dummies if dummy.name == _CELL_ARGUMENTS[0]]
    if not cells:
        return []
    return [actual.symbol for dummy, actual in zip(dummies, call.arguments)
            if isinstance(dummy.datatype, ArrayType) and
            any(ref.symbol is cells[0] for ref in
                _limits(dummy.datatype.shape[0])[1].walk(Reference))]


def _needs_one_piece(symbol, kernel):
    """
    :param symbol: a work array.
    :param kernel: the kernel that declares it.

    :returns: why its elements have to be next to each other, or an empty text.
    :rtype: str

    """
    for block in kernel.walk(CodeBlock):
        if symbol.name.lower() in [
                name.lower() for name in block.get_symbol_names()]:
            return "it is used in code that PSyclone does not understand"
    for ref in kernel.walk(Reference):
        if ref.symbol is not symbol:
            continue
        call = ref.parent
        # pylint: disable=unidiomatic-typecheck
        if isinstance(call, IntrinsicCall):
            if call.is_inquiry and "dim" not in call.argument_names:
                return f"'{call.debug_string()}' has no dimension"
        elif isinstance(call, Call):
            if any(symbol is other for other in _arrays_with_cells(call)):
                continue
            if type(ref) is Reference or ref.walk(Range) or \
                    not _takes_scalar(call, ref):
                return f"it is passed to '{call.routine.name}'"
    return ""


def _takes_scalar(call, argument):
    """
    :param call: a call to a routine.
    :param argument: one of its arguments, an element of an array.

    :returns: whether the routine is known to use nothing but that element.
    :rtype: bool

    """
    try:
        callees = call.get_callees()
    except (NotImplementedError, SymbolError):
        return False
    # The routine itself is the first child of a call.
    index = argument.position - 1
    return all(isinstance(callee.symbol_table.argument_list[index].datatype,
                          ScalarType) for callee in callees)


def _cell_position(call):
    """
    :param call: a call for which _arrays_with_cells finds arrays.

    :returns: the position of the first of its _CELL_ARGUMENTS.
    :rtype: int

    """
    callee = call.ancestor(Container).find_routine_psyir(
        call.routine.name, allow_private=True)
    return [dummy.name for dummy in callee.symbol_table.argument_list
            ].index(_CELL_ARGUMENTS[0])


def _store_by_cell(symbol, routine, cells, cell):
    """
    Gives a work array another dimension, for the cells of a batch.

    :param symbol: the array, an argument of the routine.
    :param routine: the version of a kernel.
    :param cells: the number of cells.
    :param cell: the cell that the routine works on.

    """
    old = symbol.datatype
    calls = [call for call in routine.walk(Call)
             if any(symbol is other for other in _arrays_with_cells(call))]
    if calls:
        # It has the dimension already, but for one cell.
        symbol.datatype = ArrayType(
            old.elemental_type,
            [Reference(cells)] + [(bounds.lower.copy(), bounds.upper.copy())
                                  for bounds in old.shape[1:]])
        for call in calls:
            position = _cell_position(call)
            call.arguments[position].replace_with(Reference(cells))
            call.arguments[position + 1].replace_with(Reference(cell))
        return
    dimensions = len(old.shape)
    symbol.datatype = ArrayType(
        old.elemental_type,
        [Reference(cells)] + [
            (bounds.lower.copy(), bounds.upper.copy())
            for bounds in old.shape])
    # From the inside out, because an index may use the array as well.
    for ref in reversed(routine.walk(Reference)):
        if ref.symbol is not symbol:
            continue
        parent = ref.parent
        if isinstance(parent, IntrinsicCall) and parent.is_inquiry:
            position = parent.argument_names.index("dim")
            dimension = parent.arguments[position]
            dimension.replace_with(
                Literal(str(int(dimension.value) + 1), dimension.datatype)
                if isinstance(dimension, Literal) else
                BinaryOperation.create(_ADD, dimension.copy(), _one()))
            if isinstance(ref, ArrayReference):
                ref.replace_with(Reference(symbol))
        elif isinstance(ref, ArrayReference):
            ref.addchild(Reference(cell), 0)
        else:
            ref.replace_with(ArrayReference.create(
                symbol, [Reference(cell)] + [":"] * dimensions))


def _kernel_version(kernel, names, by_cell=(), variables=()):
    """
    :param kernel: a kernel in the PSy-layer module.
    :param names: the work arrays that it should get as arguments.
    :param by_cell: those of them that hold all cells, for _store_by_cell.
    :param variables: the local variables that stand for variables of a \
                      module, which it should also get.

    :returns: the version of the kernel that does, which is created the first \
              time it is asked for.
    :rtype: :py:class:`psyclone.psyir.symbols.RoutineSymbol`

    """
    module = kernel.ancestor(Container)
    root = f"{kernel.name}_work"
    number = len(kernel.symbol_table.argument_list)
    arguments = (_CELL_ARGUMENTS if by_cell else []) + names + list(variables)
    for routine in module.walk(Routine):
        if (routine.name.startswith(root) and arguments ==
                [arg.name for arg in
                 routine.symbol_table.argument_list[number:]]):
            return routine.symbol

    version = kernel.copy()
    version.name = module.symbol_table.next_available_name(root)
    module.addchild(version)
    version.symbol.is_pure = kernel.symbol.is_pure
    table = version.symbol_table
    # Arguments for the cells, which the arrays are declared with.
    if by_cell:
        integer = _local_type(_one().datatype, version)
        for name in _CELL_ARGUMENTS:
            table.append_argument(table.new_symbol(
                name, symbol_type=DataSymbol, datatype=integer,
                interface=ArgumentInterface(ArgumentInterface.Access.READ)))
        cells, cell = table.argument_list[-2:]
    for name in names:
        symbol = table.lookup(name)
        symbol.interface = ArgumentInterface(
            ArgumentInterface.Access.READWRITE)
        table.append_argument(symbol)
    for name in variables:
        symbol = table.lookup(name)
        symbol.interface = ArgumentInterface(ArgumentInterface.Access.READ)
        table.append_argument(symbol)
    for name in by_cell:
        symbol = table.lookup(name)
        _store_by_cell(symbol, version, cells, cell)
        # Declare it last, after the number of cells. PSyclone has no other
        # way to change the order.
        # pylint: disable=protected-access
        key = next(key for key, value in table._symbols.items()
                   if value is symbol)
        table._symbols[key] = table._symbols.pop(key)
    return version.symbol


# -----------------------------------------------------------------------------
class WorkArrayTrans(Transformation):
    """
    Marks a loop nest so that the work arrays of its kernels are moved out of
    it. Apply it to the outermost loop or directive of the nest, before
    DeviceDataTrans.
    """

    def __str__(self):
        return "Move the work arrays of kernels out of a loop nest"

    def validate(self, node, options=None, **kwargs):
        """
        :param node: the loop nest.
        :param options: not used.

        :raises TransformationError: if it is not an outermost loop nest.

        """
        if not isinstance(node.parent, Routine):
            raise TransformationError(
                "WorkArrayTrans must be given the outermost node of a loop "
                "nest")
        if not node.walk(DoConcurrentDirective):
            raise TransformationError(
                "WorkArrayTrans needs a 'do concurrent' loop")

    def apply(self, node, options=None, **kwargs):
        """
        :param node: the loop nest.
        :param options: not used.
        """
        self.validate(node, options, **kwargs)
        parent, position = node.parent, node.position
        parent.addchild(WorkArrayNode(children=[node.detach()]), position)
