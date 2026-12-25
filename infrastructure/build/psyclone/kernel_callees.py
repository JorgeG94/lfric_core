##############################################################################
# (c) Crown copyright 2026 Met Office. All rights reserved.
# The file LICENCE, distributed with this code, contains details of the terms
# under which the code may be used.
##############################################################################
"""
PSyclone extension for kernels that call other routines.

A routine that runs on a GPU has to be marked for that, and one that is called
from "do concurrent" has to be pure. The kernels' source is not changed, so the
routines that a kernel calls, and those that they call, are copied into the
PSy-layer module, as PSyclone does with the kernel itself. There they can be
marked.

Importing this module also tells PSyclone that a kernel on the GPU may call a
routine that has been marked. PSyclone itself is not modified.
"""

from psyclone.domain.common.transformations import KernelModuleInlineTrans
from psyclone.psyir.nodes import (
    ACCRoutineDirective,
    ArrayReference,
    Call,
    Container,
    IntrinsicCall,
    OMPDeclareTargetDirective,
    Reference,
    Routine,
)
from psyclone.psyir.symbols import (
    ContainerSymbol,
    DataSymbol,
    GenericInterfaceSymbol,
    ImportInterface,
    RoutineSymbol,
    Symbol,
    SymbolError,
    UnresolvedType,
    UnsupportedFortranType,
)
from psyclone.psyir.transformations import TransformationError

from module_variables import find_definition


def _is_available_on_device(self, device_string=""):
    """
    Replaces the method of PSyclone's Call, which always says no.

    :param device_string: not used.

    :returns: whether every routine that may be called is marked for the GPU.
    :rtype: bool

    """
    # pylint: disable=unused-argument
    try:
        routines = self.get_callees()
    except (NotImplementedError, SymbolError):
        return False
    return all(routine.walk((ACCRoutineDirective, OMPDeclareTargetDirective))
               for routine in routines)


# IntrinsicCall has its own version. Its list for nvfortran lacks FLOOR
# and functions like EPSILON, which only ask about a type.
Call.is_available_on_device = _is_available_on_device
_INTRINSIC_ON_DEVICE = IntrinsicCall.is_available_on_device


def _is_intrinsic_available(self, device_string=""):
    """
    :param device_string: the compiler and platform, or nothing.

    :returns: whether the intrinsic function can be used on the GPU.
    :rtype: bool

    """
    return (self.is_inquiry or
            self.intrinsic is IntrinsicCall.Intrinsic.FLOOR or
            _INTRINSIC_ON_DEVICE(self, device_string))


IntrinsicCall.is_available_on_device = _is_intrinsic_available


# -----------------------------------------------------------------------------
def _calls(routine):
    """
    :param routine: a routine.

    :returns: its calls to other routines, without intrinsic functions.
    :rtype: list[:py:class:`psyclone.psyir.nodes.Call`]

    """
    return [call for call in routine.walk(Call)
            if not isinstance(call, IntrinsicCall)]


def _find_arrays(routine):
    """
    Without the source of a module, an element of an array in it looks like a
    call to a function. This corrects such calls.

    :param routine: the routine to correct.

    """
    for call in reversed(_calls(routine)):
        symbol = call.routine.symbol
        if not symbol.is_import or isinstance(symbol, RoutineSymbol):
            continue
        try:
            container = symbol.interface.container_symbol.find_container_psyir(
                local_node=routine)
        except SymbolError:
            # The build has not made this module yet.
            continue
        original = container and container.symbol_table.lookup(
            symbol.interface.orig_name or symbol.name, otherwise=None)
        # An array has a shape, and a function does not.
        if not isinstance(original, DataSymbol) or \
                not isinstance(original.datatype, UnsupportedFortranType) and \
                not original.is_array:
            continue
        if not isinstance(symbol, DataSymbol):
            symbol.specialise(DataSymbol, datatype=UnresolvedType())
        symbol.datatype = original.datatype
        if original.initial_value:
            symbol.initial_value = original.initial_value.copy()
            symbol.is_constant = original.is_constant
        call.replace_with(ArrayReference.create(
            symbol, [index.detach() for index in call.arguments[:]]))


def _find_types(routine):
    """
    PSyclone knows little about what a routine imports. It needs to know the
    parameters: they can be used on the GPU, and to replace MATMUL it needs
    their type. This looks them up.

    :param routine: the routine to correct.

    """
    for ref in routine.walk(Reference):
        symbol = ref.symbol
        if not symbol.is_import or isinstance(symbol, RoutineSymbol) or \
                isinstance(symbol, DataSymbol) and (
                    symbol.is_constant or
                    not isinstance(symbol.datatype, UnresolvedType)):
            continue
        original = find_definition(symbol, routine)
        if not isinstance(original, DataSymbol) or not original.is_constant:
            continue
        if not isinstance(symbol, DataSymbol):
            symbol.specialise(DataSymbol, datatype=UnresolvedType())
        symbol.datatype = original.datatype
        symbol.initial_value = original.initial_value.copy()
        symbol.is_constant = True


def import_neighbours(routine):
    """
    A copy of a routine in another module no longer sees the other routines of
    its own module. This makes it import them, like any others.

    :param routine: a routine that is about to be copied, in its own module.

    :raises TransformationError: if a call cannot be changed.

    """
    module = routine.ancestor(Container)
    table = routine.symbol_table
    for call in _calls(routine):
        symbol = call.routine.symbol
        if symbol.is_import or symbol.name in table or \
                symbol.name not in module.symbol_table:
            continue
        container = table.lookup(module.name, otherwise=None)
        if not container:
            container = ContainerSymbol(module.name)
            table.add(container)
        elif not isinstance(container, ContainerSymbol):
            raise TransformationError(
                f"'{routine.name}' uses the name of its module")
        # Only routines that are public can be imported. This changes what
        # PSyclone has read, not the source.
        original = container.find_container_psyir(local_node=routine)
        if not original:
            raise TransformationError(
                f"The source of module '{module.name}' was not found")
        original.symbol_table.lookup(symbol.name).visibility = \
            Symbol.Visibility.PUBLIC
        new = RoutineSymbol(symbol.name, interface=ImportInterface(container))
        table.add(new)
        for other in _calls(routine):
            if other.routine.symbol is symbol:
                other.routine.symbol = new


# -----------------------------------------------------------------------------
class KernelCalleesTrans:
    """
    Copies the routines that a routine calls into its module, and prepares them
    for the GPU, starting with those that call no others.
    """

    def __init__(self, prepare, variables=None):
        """
        :param prepare: a function that prepares a routine for the GPU, or \
            raises a TransformationError.
        :param variables: makes variables of modules into arguments, or None \
            to refuse routines that use them.
        :type variables: Optional[ModuleVariablesTrans]
        """
        self._prepare = prepare
        self.variables = variables
        self._inline = KernelModuleInlineTrans()
        # The routines that were copied, and the modules they came from.
        self.copied = {}

    def apply(self, routine, callers=()):
        """
        :param routine: a routine that is in the PSy-layer module.
        :param callers: the names of the routines that led to this one.

        :raises TransformationError: if a routine that is called cannot run \
            on the GPU.

        """
        callers = (*callers, routine.name.lower())
        module = routine.ancestor(Container)
        _find_arrays(routine)
        _find_types(routine)
        # The calls are looked up every time, because a change to one can
        # change others.
        for index in range(len(_calls(routine))):
            call = _calls(routine)[index]
            for callee in self._callees_here(call, module):
                if callee.name.lower() in callers:
                    raise TransformationError(
                        f"'{callee.name}' calls itself")
                if not callee.walk((ACCRoutineDirective,
                                    OMPDeclareTargetDirective)):
                    self.apply(callee, callers)
                    self._prepare(callee)
            symbol = call.routine.symbol
            if isinstance(symbol, GenericInterfaceSymbol):
                symbol.is_pure = all(
                    callee.symbol.is_pure for callee in call.get_callees())
        if self.variables:
            self.variables.apply(routine, is_kernel=len(callers) == 1)

    def before_copy(self, routine):
        """
        :param routine: a routine that is about to be copied, in its own \
            module.
        """
        import_neighbours(routine)
        if self.variables:
            self.variables.import_own(routine)

    def _callees_here(self, call, module):
        """
        :param call: a call.
        :param module: the PSy-layer module, which contains the call.

        :returns: the routines that may be called, which are now in the module.
        :rtype: list[:py:class:`psyclone.psyir.nodes.Routine`]

        :raises TransformationError: if that is not possible.

        """
        symbol = call.routine.symbol
        if not symbol.is_import:
            return self._find(call)
        name = symbol.name
        source = symbol.interface.container_symbol.name.lower()
        if name.lower() in self.copied:
            if self.copied[name.lower()] != source:
                raise TransformationError(
                    f"There are two routines with the name '{name}'")
            self._use_copy(call, module)
            return self._find(call)

        # pylint: disable=unidiomatic-typecheck
        if type(symbol) is Symbol:
            # A function that is imported by name. PSyclone copies nothing else
            # than a routine.
            symbol.specialise(RoutineSymbol)
        callees = self._find(call)
        original = callees[0].ancestor(Container)
        for callee in callees:
            self.before_copy(callee)
        self._inline.apply(call)
        self.copied[name.lower()] = source
        # PSyclone makes the name of an interface private where it comes from.
        if name in original.symbol_table:
            original.symbol_table.lookup(name).visibility = \
                Symbol.Visibility.PUBLIC
        self._use_copy(call, module)
        return self._find(call)

    @staticmethod
    def _find(call):
        """
        :param call: a call.

        :returns: the routines that may be called.
        :rtype: list[:py:class:`psyclone.psyir.nodes.Routine`]

        :raises TransformationError: if they cannot be found.

        """
        try:
            return call.get_callees()
        except (NotImplementedError, SymbolError, TypeError,
                FileNotFoundError) as err:
            raise TransformationError(
                f"The source of '{call.routine.symbol.name}' was not found: "
                f"{err}") from err

    @staticmethod
    def _use_copy(call, module):
        """
        Makes a routine call the copy in the PSy-layer module.

        :param call: a call.
        :param module: the PSy-layer module, which contains the call.

        """
        old = call.routine.symbol
        present = module.symbol_table.lookup(old.name, scope_limit=module)
        if present is old:
            return
        caller = call.ancestor(Routine)
        for other in _calls(caller):
            if other.routine.symbol is old:
                other.routine.symbol = present
        table = caller.symbol_table
        if table.lookup(old.name) is old:
            # pylint: disable=protected-access
            table._symbols.pop(old.name.lower())
