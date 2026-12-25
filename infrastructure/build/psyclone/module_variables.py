##############################################################################
# (c) Crown copyright 2026 Met Office. All rights reserved.
# The file LICENCE, distributed with this code, contains details of the terms
# under which the code may be used.
##############################################################################
"""
PSyclone extension for kernels that use variables of a module.

Such a variable is on the CPU, and a kernel on the GPU cannot read it there:

    use sci_chi_transform_mod, only: to_stretch

Here the routines that a kernel calls get the variables that they read as extra
arguments. In the kernel itself each one becomes a local variable with a tag,
because the arguments of a kernel call are not known until PSyclone lowers it.
WorkArrayTrans then turns these into arguments too. The PSy-layer copies the
module's variable just before the loop and passes the copy, so a change to the
variable between two loops is not missed.

The variable has to be public, and a number, a logical or an array of fixed
size. It must not be changed by the kernel. The kernels' source is not changed.
"""

import re

from psyclone.psyir.frontend.fortran import FortranReader
from psyclone.psyir.nodes import (
    Assignment, Call, Container, IntrinsicCall, Literal, Reference)
from psyclone.psyir.symbols import (
    ArgumentInterface, ArrayType, AutomaticInterface, ContainerSymbol,
    DataSymbol, ImportInterface, ScalarType, Symbol, SymbolError,
    UnresolvedType, UnsupportedFortranType)
from psyclone.psyir.transformations import TransformationError

from do_concurrent import only_read

_TAG = "module_variable:"


# -----------------------------------------------------------------------------
def find_definition(symbol, routine):
    """
    :param symbol: a symbol that a routine imports.
    :param routine: the routine.

    :returns: what it is in the module that defines it, or None if the source \
              of that module is not known.
    :rtype: Optional[:py:class:`psyclone.psyir.symbols.Symbol`]

    """
    while symbol and symbol.is_import:
        try:
            module = symbol.interface.container_symbol.find_container_psyir(
                local_node=routine)
        except SymbolError:
            return None
        symbol = module and module.symbol_table.lookup(
            symbol.interface.orig_name or symbol.name, otherwise=None)
    if isinstance(symbol, DataSymbol) and \
            isinstance(symbol.datatype, UnsupportedFortranType):
        _find_protected_type(symbol, module.symbol_table)
    return symbol


def _find_protected_type(symbol, table):
    """
    PSyclone does not read declarations with "protected", which all variables
    of the namelist modules have. This does so without that word, if nothing
    else in the declaration needs care.

    :param symbol: a variable of a module. This sets its type.
    :param table: the symbol table of that module.

    """
    match = re.fullmatch(
        r"(?P<type>(real|integer|logical)(\s*\((\s*kind\s*=)?\s*\w+\s*\))?)"
        r"(?P<attributes>[^:]*)::\s*(?P<name>\w+)\s*(?P<shape>\([\d\s,]+\))?"
        r"\s*(=.*)?", symbol.datatype.declaration.strip().lower())
    if not match:
        return
    attributes = [word.strip() for word in match["attributes"].split(",")]
    if not set(attributes) <= {"", "public", "protected", "save"}:
        return
    lines = ["subroutine declare()"]
    kind = re.search(r"(\w+)\s*\)", match["type"])
    if kind and not kind[1].isdigit():
        found = table.lookup(kind[1], otherwise=None)
        if not found or not found.is_import:
            return
        original = found.interface.orig_name or found.name
        lines.append(f"use {found.interface.container_symbol.name}, "
                     f"only: {found.name} => {original}"
                     if original != found.name else
                     f"use {found.interface.container_symbol.name}, "
                     f"only: {found.name}")
    lines += [f"{match['type']} :: {match['name']}{match['shape'] or ''}",
              "end subroutine declare"]
    declared = FortranReader().psyir_from_source("\n".join(lines) + "\n")
    symbol.datatype = declared.children[0].symbol_table.lookup(
        match["name"]).datatype


def _datatype(original, table):
    """
    :param original: a variable of a module.
    :param table: the symbol table where the type is needed.

    :returns: the type of the variable for use there.
    :rtype: :py:class:`psyclone.psyir.symbols.DataType`

    :raises TransformationError: if it is a type that cannot be passed on.

    """
    datatype = original.datatype
    element = datatype.elemental_type if isinstance(datatype, ArrayType) \
        else datatype
    if not isinstance(element, ScalarType) or \
            element.intrinsic is ScalarType.Intrinsic.CHARACTER:
        raise TransformationError(
            f"it uses '{original.name}' of a module, which cannot be passed")
    precision = element.precision
    kind = getattr(precision, "symbol", precision)
    if isinstance(kind, DataSymbol):
        if not kind.is_import:
            raise TransformationError(
                f"the kind of '{original.name}' is not imported")
        kind = import_symbol(kind, table)
        if not kind.is_constant:
            # A kind is always a parameter. Its value is not used, because it
            # is imported, but PSyclone wants one.
            kind.initial_value = Literal("0", ScalarType.integer_type())
            kind.is_constant = True
        element = ScalarType(
            element.intrinsic,
            Reference(kind) if isinstance(precision, Reference) else kind)
    if not isinstance(datatype, ArrayType):
        return element
    shape = []
    for bounds in datatype.shape:
        if not isinstance(bounds, ArrayType.ArrayBounds) or not all(
                isinstance(limit, Literal)
                for limit in (bounds.lower, bounds.upper)):
            raise TransformationError(
                f"it uses '{original.name}' of a module, and its size is not "
                f"a number")
        shape.append((bounds.lower.copy(), bounds.upper.copy()))
    return ArrayType(element, shape)


def import_symbol(symbol, table):
    """
    Imports something under its own name, or under another if that is taken.

    :param symbol: a symbol that is imported somewhere else.
    :param table: the symbol table of a routine.

    :returns: the same symbol for use in that routine.
    :rtype: :py:class:`psyclone.psyir.symbols.Symbol`

    """
    module = symbol.interface.container_symbol.name
    name = symbol.interface.orig_name or symbol.name
    for found in table.get_symbols().values():
        if found.is_import and name.lower() == \
                (found.interface.orig_name or found.name).lower() and \
                found.interface.container_symbol.name.lower() == \
                module.lower():
            return found
    container = table.lookup(module, otherwise=None)
    if not container:
        container = ContainerSymbol(module)
        table.add(container)
    here = table.next_available_name(name)
    new = DataSymbol(
        here, symbol.datatype.copy() if hasattr(symbol.datatype, "copy")
        else symbol.datatype,
        interface=ImportInterface(
            container, orig_name=None if here == name else name))
    table.add(new)
    return new


def given_variables(routine):
    """
    :param routine: a kernel in the PSy-layer module.

    :returns: its local variables that stand for variables of a module, with \
              the name of the module and the variable's name there.
    :rtype: list[tuple[DataSymbol, str, str]]

    """
    return [(symbol, *tag[len(_TAG):].split(":"))
            for tag, symbol in routine.symbol_table.get_tags().items()
            if tag.startswith(_TAG) and
            isinstance(symbol.interface, AutomaticInterface)]


def copy_before_loop(symbol, module, name, table):
    """
    :param symbol: the variable in the kernel, from given_variables.
    :param module: the name of the module it comes from.
    :param name: its name there.
    :param table: the symbol table of the invoke.

    :returns: a local variable of the invoke, and the statement that sets it.
    :rtype: tuple[DataSymbol, :py:class:`psyclone.psyir.nodes.Assignment`]

    """
    source = import_symbol(
        DataSymbol(name, symbol.datatype,
                   interface=ImportInterface(ContainerSymbol(module))), table)
    local = table.find_or_create_tag(
        f"{_TAG}{module}:{name}", root_name=f"{name}_copy",
        symbol_type=DataSymbol, datatype=_datatype(symbol, table))
    return local, Assignment.create(Reference(local), Reference(source))


# -----------------------------------------------------------------------------
class ModuleVariablesTrans:
    """
    Makes the module variables that a kernel and the routines it calls use into
    arguments. Apply it to a routine after the routines that it calls.
    """

    def __init__(self):
        # For each routine, the modules and names of its extra arguments.
        self.passed = {}

    @staticmethod
    def import_own(routine):
        """
        A copy of a routine in another module no longer sees the variables and
        parameters of its own module. This makes it import those that are
        public.

        :param routine: a routine that is about to be copied, in its own \
            module.

        """
        module = routine.ancestor(Container)
        table = routine.symbol_table
        new = {}
        for ref in routine.walk(Reference):
            symbol = ref.symbol
            if not isinstance(symbol, DataSymbol) or symbol.is_import or \
                    symbol.name in table or \
                    module.symbol_table.lookup(
                        symbol.name, otherwise=None) is not symbol or \
                    symbol.visibility is not Symbol.Visibility.PUBLIC:
                continue
            if symbol.name not in new:
                container = table.lookup(module.name, otherwise=None)
                if not container:
                    container = ContainerSymbol(module.name)
                    table.add(container)
                elif not isinstance(container, ContainerSymbol):
                    continue
                new[symbol.name] = DataSymbol(
                    symbol.name, UnresolvedType(),
                    interface=ImportInterface(container))
            ref.symbol = new[symbol.name]
        for symbol in new.values():
            table.add(symbol)

    def apply(self, routine, is_kernel):
        """
        :param routine: a routine that is in the PSy-layer module.
        :param is_kernel: whether it is the kernel itself.

        :raises TransformationError: if that is not possible.

        """
        if is_kernel and given_variables(routine):
            # An earlier call of the same kernel had this done.
            return
        table = routine.symbol_table
        local = {}

        def stand_in(module, name, original=None, datatype=None):
            key = (module.lower(), name.lower())
            if key not in local:
                local[key] = table.new_symbol(
                    name, tag=f"{_TAG}{key[0]}:{key[1]}",
                    symbol_type=DataSymbol,
                    datatype=_datatype(
                        original or DataSymbol(name, datatype), table))
            return local[key]

        # What the routines need that this one calls.
        for call in routine.walk(Call):
            if isinstance(call, IntrinsicCall):
                continue
            needs = [self.passed.get(callee.name.lower(), {})
                     for callee in call.get_callees()]
            if any(list(need) != list(needs[0]) for need in needs):
                raise TransformationError(
                    f"the versions of '{call.routine.symbol.name}' use "
                    f"different variables of modules")
            for (module, name), datatype in needs[0].items():
                call.addchild(Reference(stand_in(module, name, None,
                                                 datatype)))

        # What it reads itself.
        replaced = set()
        for ref in routine.walk(Reference):
            symbol = ref.symbol
            if not symbol.is_import or isinstance(ref.parent, Call) and \
                    not isinstance(ref.parent, IntrinsicCall) and \
                    ref is ref.parent.routine:
                continue
            original = find_definition(symbol, routine)
            if not isinstance(original, DataSymbol) or original.is_constant:
                continue
            if original.visibility is not Symbol.Visibility.PUBLIC:
                raise TransformationError(
                    f"it uses '{original.name}', which is private")
            if ref.is_write and not only_read(ref):
                raise TransformationError(
                    f"it changes '{original.name}' of a module")
            replaced.add(symbol)
            ref.symbol = stand_in(symbol.interface.container_symbol.name,
                                  original.name, original)
        for symbol in replaced:
            # PSyclone has no other way to remove an import.
            if table.lookup(symbol.name) is symbol:
                # pylint: disable=protected-access
                table._symbols.pop(symbol.name.lower(), None)

        if is_kernel:
            return
        for symbol in local.values():
            symbol.interface = ArgumentInterface(
                ArgumentInterface.Access.READ)
            table.append_argument(symbol)
        self.passed[routine.name.lower()] = {
            key: symbol.datatype for key, symbol in local.items()}
