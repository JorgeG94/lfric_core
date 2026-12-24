##############################################################################
# (c) Crown copyright 2026 Met Office. All rights reserved.
# The file LICENCE, distributed with this code, contains details of the terms
# under which the code may be used.
##############################################################################
"""
PSyclone extension that replaces pointers in kernels.

A pure procedure must not point to its arguments. Some of LFRic's do, to choose
between two arrays:

    if (log_space) then                    if (log_space) then
      field_ptr => log_field                 field_ptr_first = .true.
    else                                   else
      field_ptr => field                     field_ptr_first = .false.
    end if                                 end if
    x = field_ptr(k)                       x = merge(log_field(k), field(k), &
                                                     field_ptr_first)

The code on the right does the same without a pointer.
"""

from psyclone.psyir.nodes import (
    ArrayReference,
    Assignment,
    Call,
    CodeBlock,
    IntrinsicCall,
    Literal,
    Reference,
)
from psyclone.psyir.symbols import (
    ArgumentInterface,
    AutomaticInterface,
    DataSymbol,
    ScalarType,
    UnsupportedFortranType,
)
from psyclone.psyir.transformations import TransformationError


def _attributes(symbol):
    """
    :param symbol: a symbol with a declaration that PSyclone keeps as text.

    :returns: the attributes in the declaration, without its type.
    :rtype: list[str]

    """
    text = symbol.datatype.declaration.lower().split("::", maxsplit=1)[0]
    parts, depth, start = [], 0, 0
    for index, character in enumerate(text):
        depth += (character == "(") - (character == ")")
        if character == "," and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return ["".join(part.split()) for part in parts[1:]]


def _declared(routine, attribute):
    """
    :param routine: a routine.
    :param str attribute: "pointer" or "target".

    :returns: its variables with that attribute.
    :rtype: list[:py:class:`psyclone.psyir.symbols.DataSymbol`]

    """
    return [symbol for symbol in routine.symbol_table.datasymbols
            if isinstance(symbol.datatype, UnsupportedFortranType) and
            symbol.datatype.partial_datatype and
            attribute in _attributes(symbol)]


# -----------------------------------------------------------------------------
class RemovePointersTrans:
    """
    Replaces each pointer of a routine that chooses between two arrays, and
    then removes the "target" attribute of the arrays.
    """

    def apply(self, routine):
        """
        :param routine: the routine to change.

        :raises TransformationError: if a pointer is used in another way.

        """
        for pointer in _declared(routine, "pointer"):
            self._replace(pointer, routine)
        if any(assignment.is_pointer
               for assignment in routine.walk(Assignment)):
            return
        for symbol in _declared(routine, "target"):
            self._make_ordinary(symbol)

    @staticmethod
    def _replace(pointer, routine):
        """
        :param pointer: the pointer to replace.
        :param routine: the routine that declares it.

        :raises TransformationError: if that is not possible.

        """
        def refuse(reason):
            raise TransformationError(
                f"Pointer '{pointer.name}' of '{routine.name}' cannot be "
                f"replaced: {reason}")

        if any(pointer.name.lower() in
               [name.lower() for name in block.get_symbol_names()]
               for block in routine.walk(CodeBlock)):
            refuse("PSyclone does not understand all uses of it")
        assignments = [
            node for node in routine.walk(Assignment)
            if node.is_pointer and node.lhs.symbol is pointer]
        targets = []
        for assignment in assignments:
            # pylint: disable=unidiomatic-typecheck
            if type(assignment.rhs) is not Reference:
                refuse("it points to a part of an array")
            if assignment.rhs.symbol not in targets:
                targets.append(assignment.rhs.symbol)
        if len(targets) != 2:
            refuse(f"it has {len(targets)} targets and not two")

        uses = [ref for ref in routine.walk(ArrayReference)
                if ref.symbol is pointer]
        inside = [ref for use in uses for ref in use.walk(Reference)
                  if ref.symbol is pointer]
        for ref in routine.walk(Reference):
            if ref.symbol is not pointer or \
                    any(ref is known for known in inside) or \
                    any(ref is assignment.lhs for assignment in assignments):
                continue
            refuse(f"it is used in '{ref.parent.debug_string().strip()}'")
        for use in uses:
            parent = use.parent
            while isinstance(parent, IntrinsicCall):
                parent = parent.parent
            if isinstance(parent, Call) or (
                    isinstance(parent, Assignment) and parent.lhs is use):
                refuse(f"it is used in '{parent.debug_string().strip()}'")

        table = routine.symbol_table
        first = table.new_symbol(
            f"{pointer.name}_first", symbol_type=DataSymbol,
            datatype=ScalarType.boolean_type())
        for assignment in assignments:
            value = "true" if assignment.rhs.symbol is targets[0] else "false"
            assignment.replace_with(Assignment.create(
                Reference(first),
                Literal(value, ScalarType.boolean_type())))
        # An index can contain the bounds of the pointer.
        for use in uses:
            choices = []
            for target in targets:
                choice = use.copy()
                for ref in choice.walk(Reference):
                    if ref.symbol is pointer:
                        ref.symbol = target
                choices.append(choice)
            use.replace_with(IntrinsicCall.create(
                IntrinsicCall.Intrinsic.MERGE, [*choices, Reference(first)]))
        # pylint: disable=protected-access
        table._symbols.pop(pointer.name.lower())

    @staticmethod
    def _make_ordinary(symbol):
        """
        :param symbol: an array that has the "target" attribute but that no \
            pointer uses.
        """
        access = {
            "intent(in)": ArgumentInterface.Access.READ,
            "intent(out)": ArgumentInterface.Access.WRITE,
            "intent(inout)": ArgumentInterface.Access.READWRITE}
        others = [item for item in _attributes(symbol)
                  if item != "target" and not item.startswith("dimension(")]
        if any(item not in access for item in others):
            return
        if symbol.is_argument:
            if not others:
                return
            symbol.interface = ArgumentInterface(access[others[0]])
        elif "=" in symbol.datatype.declaration:
            return
        else:
            symbol.interface = AutomaticInterface()
        symbol.datatype = symbol.datatype.partial_datatype
