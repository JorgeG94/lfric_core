##############################################################################
# (c) Crown copyright 2026 Met Office. All rights reserved.
# The file LICENCE, distributed with this code, contains details of the terms
# under which the code may be used.
##############################################################################
"""
Adds the calls that move data between the CPU and a GPU to a PSy-layer.

The calls are to LFRic's device_data_mod, which explains the rules. In short:

- before a loop on the GPU, every array it uses is given to "device_use", and
  "device_done" follows the loop;
- before a loop on the CPU, the fields and operators it uses are copied to the
  CPU, and afterwards the ones it changed are copied back to the GPU.

"""
from psyclone.core import AccessType
from psyclone.domain.lfric import LFRicConstants, LFRicTypes
from psyclone.errors import GenerationError, InternalError
from psyclone.psyGen import Kern, Transformation
from psyclone.psyir.nodes import (
    ArrayReference,
    Assignment,
    Call,
    Loop,
    Reference,
    RegionDirective,
    Routine,
    StructureReference,
)
from psyclone.psyir.symbols import (
    ArrayType,
    ContainerSymbol,
    DataSymbol,
    ImportInterface,
    RoutineSymbol,
    UnsupportedFortranType,
)
from psyclone.psyir.transformations import TransformationError

from do_concurrent import DoConcurrentDirective

_MODULE = "device_data_mod"


# -----------------------------------------------------------------------------
class DeviceDataNode(RegionDirective):
    """
    Marks one loop nest, on the CPU or on the GPU. When it is lowered it is
    replaced by the loop nest with the calls around it, because only then are
    the names of all the arrays known. It never appears in the generated code.
    """

    def lower_to_language_level(self):
        """
        Lowers the loop nest and puts the calls around it.

        :returns: the lowered loop nest.
        :rtype: :py:class:`psyclone.psyir.nodes.Node`

        """
        fields, changed = self._fields()
        for child in self.dir_body.children[:]:
            child.lower_to_language_level()

        gpu_loops = self.walk(DoConcurrentDirective)
        if gpu_loops:
            self._replace_components(gpu_loops)
            arrays = self._arrays_on_gpu(gpu_loops)
            before = [("device_use", symbol) for symbol in arrays]
            after = [("device_done", None)]
            # A local array has gone, or changed, by the next invoke.
            after += [("device_release", symbol) for symbol in arrays
                      if symbol not in fields and not self._persists(symbol)]
        else:
            before = [("device_to_host", symbol) for symbol in fields]
            after = [("host_to_device", symbol) for symbol in changed]

        parent = self.parent
        position = self.position
        nest = [child.detach() for child in self.dir_body.children[:]]
        before = [self._call(*item) for item in before]
        after = [self._call(*item) for item in after]
        self.detach()
        # WorkArrayTrans may have put calls in front of the loop nest. They
        # come first, because they can create arrays that the nest uses.
        for offset, node in enumerate(nest[:-1] + before + nest[-1:] + after):
            parent.addchild(node, position + offset)
        return nest[-1]

    def _fields(self):
        """
        :returns: the arrays of the fields and operators that the kernels use, \
                  and the ones among them that they change.
        :rtype: tuple[list[DataSymbol], list[DataSymbol]]

        """
        table = self.ancestor(Routine).symbol_table
        suffixes = LFRicConstants().ARG_TYPE_SUFFIX_MAPPING
        used, changed = [], []
        for kern in self.walk(Kern):
            for arg in kern.arguments.args:
                if not (arg.is_field or arg.is_operator):
                    continue
                suffix = suffixes[arg.argument_type]
                if arg.vector_size > 1:
                    tags = [f"{arg.name}_{idx}:{suffix}"
                            for idx in range(1, arg.vector_size + 1)]
                else:
                    tags = [f"{arg.name}:{suffix}"]
                for tag in tags:
                    symbol = table.lookup_with_tag(tag)
                    if symbol not in used:
                        used.append(symbol)
                    if (arg.access in AccessType.all_write_accesses() and
                            symbol not in changed):
                        changed.append(symbol)
        return used, changed

    def _replace_components(self, gpu_loops):
        """
        Kernels are given the number of cells of an operator as a component of
        its proxy, and a proxy cannot be copied to the GPU. This copies the
        number to a variable before the loop nest, and uses that instead.

        :param gpu_loops: the lowered loops that run on the GPU.
        :type gpu_loops: list[:py:class:`DoConcurrentDirective`]

        """
        table = self.ancestor(Routine).symbol_table
        for gpu_loop in gpu_loops:
            for ref in gpu_loop.dir_body[0].loop_body.walk(
                    StructureReference):
                if ref.member.name.lower() != "ncell_3d":
                    continue
                tag = f"{ref.symbol.name}:ncell_3d:device_data"
                if tag not in table.get_tags():
                    number = table.new_symbol(
                        f"{ref.symbol.name}_ncell_3d", tag=tag,
                        symbol_type=DataSymbol,
                        datatype=LFRicTypes("LFRicIntegerScalarDataType")())
                    self.parent.addchild(
                        Assignment.create(Reference(number), ref.copy()),
                        self.position)
                ref.replace_with(Reference(table.lookup_with_tag(tag)))

    @staticmethod
    def _arrays_on_gpu(gpu_loops):
        """
        :param gpu_loops: the lowered loops that run on the GPU.
        :type gpu_loops: list[:py:class:`DoConcurrentDirective`]

        :returns: every array that the loops use.
        :rtype: list[DataSymbol]

        """
        arrays = []
        for gpu_loop in gpu_loops:
            # The limits of the loop are worked out on the CPU.
            for ref in gpu_loop.dir_body[0].loop_body.walk(Reference):
                symbol = ref.symbol
                if isinstance(symbol, RoutineSymbol):
                    continue
                if isinstance(ref, StructureReference):
                    raise GenerationError(
                        f"A GPU loop uses a component of '{symbol.name}', "
                        f"which cannot be copied to the GPU")
                if symbol not in arrays and _is_array(ref):
                    arrays.append(symbol)
        return arrays

    @staticmethod
    def _persists(symbol):
        """
        :param symbol: an array that is not part of a field or operator.

        :returns: whether it is a table that LFRic keeps, and releases from \
                  the GPU itself, rather than one that belongs to the invoke.
        :rtype: bool

        """
        # Quadrature objects are often local to an algorithm.
        return (isinstance(symbol.datatype, UnsupportedFortranType) and
                "pointer" in symbol.datatype.declaration.lower() and
                not symbol.name.lower().startswith("weights_"))

    def _call(self, name, symbol):
        """
        :param name: the procedure in device_data_mod to call.
        :param symbol: the array to give it, or None.

        :returns: the call.
        :rtype: :py:class:`psyclone.psyir.nodes.Call`

        """
        table = self.ancestor(Routine).symbol_table
        if symbol is None:
            return Call.create(_procedure(table, name))
        array = Call.create(_procedure(table, "device_array"),
                            [Reference(symbol)])
        return Call.create(_procedure(table, name), [array])


# -----------------------------------------------------------------------------
def _is_array(ref):
    """
    :param ref: a reference in a lowered loop.

    :returns: whether it is to an array.
    :rtype: bool

    :raises InternalError: if that cannot be told.

    """
    if isinstance(ref, ArrayReference):
        return True
    symbol = ref.symbol
    if not isinstance(symbol, DataSymbol):
        raise InternalError(f"'{symbol.name}' is of unknown type")
    datatype = symbol.datatype
    if isinstance(datatype, UnsupportedFortranType):
        if datatype.partial_datatype:
            datatype = datatype.partial_datatype
        else:
            declaration = datatype.declaration.lower()
            return "dimension" in declaration or \
                "(" in declaration.split("::")[-1]
    return isinstance(datatype, ArrayType)


def _procedure(table, name):
    """
    :param table: the symbol table of the invoke.
    :param name: a procedure in device_data_mod.

    :returns: the symbol of the procedure, which is imported if necessary.
    :rtype: :py:class:`psyclone.psyir.symbols.RoutineSymbol`

    """
    module = table.find_or_create_tag(_MODULE, symbol_type=ContainerSymbol)
    return table.find_or_create_tag(
        f"{_MODULE}:{name}", root_name=name, symbol_type=RoutineSymbol,
        interface=ImportInterface(module))


# -----------------------------------------------------------------------------
class DeviceDataTrans(Transformation):
    """
    Marks a loop nest so that its data is moved. Apply it after every other
    transformation, to the outermost loop or directive of the nest.
    """

    def __str__(self):
        return "Move the data of a loop nest to where it runs"

    def validate(self, node, options=None, **kwargs):
        """
        :param node: the loop nest.
        :param options: not used.

        :raises TransformationError: if it is not an outermost loop nest.

        """
        if not isinstance(node.parent, Routine):
            raise TransformationError(
                "DeviceDataTrans must be given the outermost node of a loop "
                "nest")
        if not node.walk(Loop):
            raise TransformationError("DeviceDataTrans needs a loop")

    def apply(self, node, options=None, **kwargs):
        """
        :param node: the loop nest.
        :param options: not used.
        """
        self.validate(node, options, **kwargs)
        parent = node.parent
        position = node.position
        parent.addchild(DeviceDataNode(children=[node.detach()]), position)
