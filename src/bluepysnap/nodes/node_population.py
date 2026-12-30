# Copyright (c) 2019, EPFL/Blue Brain Project

# This file is part of BlueBrain SNAP library <https://github.com/BlueBrain/snap>

# This library is free software; you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License version 3.0 as published
# by the Free Software Foundation.

# This library is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more
# details.

# You should have received a copy of the GNU Lesser General Public License
# along with this library; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

"""Node population access.

Group Concept
=============

A `Group` is a flexible way to address a series of node IDs, it can take the form of:

- ``int``, ``CircuitNodeId``: return a single node ID if it belongs to the circuit.
- ``CircuitNodeIds`` return IDs of nodes from the node population in an array.
- ``sequence``: return IDs of nodes in an array.
- ``str``: return IDs of nodes in a node set.
- ``mapping``: return IDs of nodes matching a properties filter.
- ``None``: return all node IDs.

If ``group`` is a ``sequence``, the order of results is preserved.
Otherwise the result is sorted and contains no duplicates.

Examples:
    The available group parameter values:

    >>> nodes.ids(group=None)  #  returns all IDs
    >>> nodes.ids(group={})  #  returns all IDs
    >>> nodes.ids(group=1)  #  returns the single ID if present in population
    >>> #  returns the single ID if present in population and the circuit id population
    >>> #  corresponds to nodes.name
    >>> nodes.ids(group=CircuitNodeId("pop", 1))
    >>> nodes.ids(group=[1, 2, 3])  # returns list of IDs if all present in population
    >>> #  returns list of IDs if all present in population
    >>> nodes.ids(group=CircuitNodeIds.from_dict({"pop": [0, 1, 2]}))
    >>> nodes.ids(group="node_set_name")  # returns list of IDs matching node set
    >>> nodes.ids(group={Node.LAYER: 2})  # returns list of IDs matching layer==2
    >>> nodes.ids(group={Node.LAYER: [2, 3]})  # returns list of IDs with layer in [2,3]
    >>> nodes.ids(group={Node.X: (0, 1)})  # returns list of IDs with 0 < x < 1
    >>> # returns list of IDs of biophysical node populations
    >>> nodes.ids(group={"population_type": "biophysical"})
    >>> # returns list of IDs matching one of the queries inside the 'or' list
    >>> nodes.ids(group={'$or': [{ Node.LAYER: [2, 3]},
    >>>                          { Node.X: (0, 1), Node.MTYPE: 'L1_SLAC' }]})
    >>> # returns list of IDs matching all the queries inside the 'and' list
    >>> nodes.ids(group={'$and': [{ Node.LAYER: [2, 3]},
    >>>                           { Node.X: (0, 1), Node.MTYPE: 'L1_SLAC' }]})

    See more examples in ``NodePopulation::get``
"""

import builtins
import inspect
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any, overload

import libsonata
import numpy as np
import numpy.typing as npt
import pandas as pd
from more_itertools import first

from bluepysnap import query, utils
from bluepysnap.circuit_ids import CircuitNodeIds
from bluepysnap.circuit_ids_types import CircuitNodeId
from bluepysnap.exceptions import BluepySnapError
from bluepysnap.node_sets import NodeSet
from bluepysnap.sonata_constants import DYNAMICS_PREFIX, ConstContainer, Node
from bluepysnap.typing import IdsArray, MultiNodeGroup, NodeGroup, NodeId

if TYPE_CHECKING:
    from bluepysnap.circuit import Circuit
    from bluepysnap.morph import MorphHelper
    from bluepysnap.neuron_models import NeuronModelsHelper
    from bluepysnap.node_sets import NodeSets


class NodePopulation:
    """Node population access."""

    def __init__(self, circuit: "Circuit", population_name: str) -> None:
        """Initializes a NodePopulation object.

        Args:
            circuit: the circuit object containing the node population
            population_name: the name of the node population

        Returns:
            A NodePopulation object.
        """
        self._circuit = circuit
        self.name = population_name

    @property
    def _node_sets(self) -> "NodeSets":
        """Node sets defined for this node population."""
        return self._circuit.node_sets

    @cached_property
    def _cache(self) -> pd.DataFrame:
        """Cached DataFrame of nodes, to be accessed through _get_data()."""
        return pd.DataFrame(index=pd.RangeIndex(self.size, name="node_ids"))

    def _get_libsonata_selection(self, node_ids: npt.ArrayLike | None) -> libsonata.Selection:
        """Return a libsonata Selection from the given node_ids."""
        if node_ids is None:
            return libsonata.Selection([(0, self.size)])
        return libsonata.Selection(node_ids)

    def _get_values_from_sonata(
        self, nodes: libsonata.NodePopulation, attr: str, node_ids: npt.ArrayLike | None
    ) -> npt.NDArray[Any] | pd.Categorical:
        """Return the selected values as np.ndarray or pd.Categorical."""
        selection = self._get_libsonata_selection(node_ids)
        if attr in nodes.enumeration_names:
            enumeration = np.asarray(nodes.get_enumeration(attr, selection))
            values = np.asarray(nodes.enumeration_values(attr))
            # if the size of `values` is large enough compared to `enumeration`, not using
            # categorical reduces the memory usage.
            # We compare with nodes.size instead of len(enumeration) to not depend on the selection.
            if len(values) < 0.5 * nodes.size:
                # pandas accepts any index-like categories, but pandas-stubs only accepts Index
                return pd.Categorical.from_codes(  # ty: ignore[no-matching-overload]
                    enumeration, categories=values
                )
            return values[enumeration]
        if attr in nodes.attribute_names:
            return nodes.get_attribute(attr, selection)
        if attr.startswith(DYNAMICS_PREFIX):
            stripped = attr[len(DYNAMICS_PREFIX) :]
            if stripped in nodes.dynamics_attribute_names:
                return nodes.get_dynamics_attribute(stripped, selection)
        raise BluepySnapError(f"Attribute not found in population {self.name}: {attr}")

    def _iter_selected_properties(
        self, existing: Iterable[str], desired: Iterable[str]
    ) -> Iterator[tuple[int, str]]:
        """Yield ordered (idx, attr) for each attr in desired, and not in existing.

        Called to ensure that the order of the columns of the cached DataFrame doesn't depend
        on the order of the retrieved attributes, when _get_data is called multiple times
        with different properties.

        Args:
            existing: existing attributes, that are going to be skipped.
            desired: desired attributes, that are going to be yielded in order.
        """
        idx = 0
        existing = set(existing)
        desired = set(desired)
        for attr in self._ordered_property_names:
            if attr in existing:
                idx += 1
                continue
            if attr not in desired:
                continue
            yield idx, attr

    def _get_data(
        self,
        properties: str | Iterable[str] | None = None,
        node_ids: list[int] | npt.NDArray[np.integer] | None = None,
    ) -> pd.DataFrame:
        """Collect data for the node population as a pandas.DataFrame.

        Return a DataFrame with node_ids as index, loading the requested properties if needed.

        The returned DataFrame isn't filtered by columns, so it may contain more properties than
        requested, if they were loaded previously.

        This is done for efficiency, since a copy of the data is not needed:
        - in self.get(), the DataFrame is filtered by node_ids first, and by property later
        - in self.property_dtypes(), all the properties are needed
        - in self._node_ids_by_filter(), the required columns are selected if and when needed

        Args:
            properties: properties to load, or None to load all of them.
            node_ids: node ids to select.
                If None, all the ids are selected, and the cache is read and updated if needed.
                If not None, the cache is read and used if possible, but not updated.
        """
        result = self._cache
        if properties is None:
            properties_set = self.property_names
        else:
            properties_set = set(utils.ensure_list(properties))
            self._check_properties(properties_set)
        if node_ids is not None:
            # Select the ids from the cached dataframe.
            # The original dataframe won't be updated in this case.
            result = result.loc[node_ids]
        cached_columns = properties_set.intersection(result.columns)
        if len(cached_columns) < len(properties_set):
            # some requested properties miss from the cache
            nodes = self.to_libsonata
            # insert columns at the correct position
            for n, (loc, name) in enumerate(
                self._iter_selected_properties(existing=result.columns, desired=properties_set)
            ):
                values = self._get_values_from_sonata(nodes=nodes, attr=name, node_ids=node_ids)
                # pandas-stubs doesn't accept a Categorical as column values, pandas does
                result.insert(n + loc, name, values)  # ty: ignore[invalid-argument-type]
        return result

    @cached_property
    def _properties(self) -> Any:
        """Node population properties."""
        return self._circuit.to_libsonata.node_population_properties(self.name)

    @property
    def to_libsonata(self) -> libsonata.NodePopulation:
        """Libsonata node population.

        Not cached because it would keep the hdf5 file open.
        """
        return self._circuit.to_libsonata.node_population(self.name)

    @cached_property
    def size(self) -> int:
        """Node population size."""
        return self.to_libsonata.size

    @property
    def type(self) -> str:
        """Population type."""
        return self._properties.type

    @cached_property
    def _property_names(self) -> set[str]:
        return set(self.to_libsonata.attribute_names)

    @cached_property
    def _dynamics_params_names(self) -> set[str]:
        return set(utils.add_dynamic_prefix(self.to_libsonata.dynamics_attribute_names))

    @cached_property
    def _ordered_property_names(self) -> list[str]:
        """Similar to self.property_names, but as an ordered list."""
        return sorted(self._property_names) + sorted(self._dynamics_params_names)

    def source_in_edges(self) -> set[str]:
        """Set of edge population names that use this node population as source.

        Returns:
            a set containing the names of edge populations using this NodePopulation as
            source.
        """
        return set(
            edge.name for edge in self._circuit.edges.values() if self.name == edge.source.name
        )

    def target_in_edges(self) -> set[str]:
        """Set of edge population names that use this node population as target.

        Returns:
            a set containing the names of edge populations using this NodePopulation as
            target.
        """
        return set(
            edge.name for edge in self._circuit.edges.values() if self.name == edge.target.name
        )

    @property
    def config(self) -> dict[str, Any]:
        """Access the configuration for the population.

        This configuration is extended with:

        * 'components' of the circuit config
        * 'nodes_file': the path the h5 file containing the population.
        """
        return self._circuit.get_node_population_config(self.name)

    @property
    def property_names(self) -> set[str]:
        """Set of available node properties.

        Notes:
            Properties are a combination of the group attributes and the dynamics_params.
        """
        return self._property_names | self._dynamics_params_names

    def container_property_names(self, container: builtins.type[ConstContainer]) -> list[str]:
        """Lists the ConstContainer properties shared with the NodePopulation.

        Args:
            container: a container class for node properties.

        Returns:
            A list of strings corresponding to the properties that you can use from the
            container class

        Examples:
            >>> from bluepysnap.sonata_constants import Node
            >>> print(my_node_population.container_property_names(Node))
            >>> ["X", "Y", "Z"]  # values from Node that you can use with my_node_population
            >>> my_node_population.property_values(Node.X)
            >>> my_node_population.property_values(Node.get("X"))
        """
        if not inspect.isclass(container) or not issubclass(container, ConstContainer):
            raise BluepySnapError("'container' must be a subclass of ConstContainer")
        in_file = self.property_names
        return [k for k in container.key_set() if container.get(k) in in_file]

    def property_values(self, prop: str, is_present: bool = False) -> set[Any]:
        """Set of values for a given property.

        Args:
           prop: Name of the property to retrieve.
           is_present: if the field is categorical it forces the values to be actually
           present inside the dataset. (see: Notes for more information).

        Returns:
            A set of the unique values of the property in the node population.

        Notes:
            For categorical fields returning 'unique' values can be confusing, see:
            https://pandas.pydata.org/pandas-docs/stable/user_guide/categorical.html
            in #working-with-categories.
            The is_present argument forces the unique() even on the categorical fields.
        """
        res = self.get(properties=prop)
        if isinstance(res.dtype, pd.CategoricalDtype) and not is_present:
            return set(res.cat.categories)
        return set(res.unique())

    @cached_property
    def property_dtypes(self) -> pd.Series:
        """Returns the dtypes of all the properties.

        Returns:
            series indexed by field name with the corresponding dtype as value.
        """
        # read all the properties, without loading any node id
        return self._get_data(properties=None, node_ids=[]).dtypes.sort_index()

    def _check_id(self, node_id: int | np.integer) -> None:
        """Check that single node ID belongs to the circuit."""
        if node_id < 0 or node_id >= self.size:
            raise BluepySnapError(f"node ID not found: {node_id} in population '{self.name}'")

    def _check_ids(self, node_ids: Sequence[int] | npt.NDArray[np.integer]) -> None:
        """Check that node IDs belong to the circuit."""
        if len(node_ids) == 0:
            return
        # use the function with better performance for arrays or lists
        if isinstance(node_ids, np.ndarray):
            # np.max instead of node_ids.max, rejected by the numpy 2.6 stubs for np.integer
            max_id = np.max(node_ids)
            min_id = np.min(node_ids)
        else:
            max_id = max(node_ids)
            min_id = min(node_ids)
        if min_id < 0 or max_id >= self.size:
            raise BluepySnapError(
                f"All node IDs must be >= 0 and < {self.size} for population '{self.name}'"
            )

    def _check_properties(self, properties: set[str]) -> None:
        """Check if the properties exist inside the dataset."""
        unknown_props = properties - self.property_names
        if unknown_props:
            raise BluepySnapError(f"Unknown node properties: {sorted(unknown_props)}")

    def _node_ids_by_filter(
        self, queries: Mapping[str, Any], raise_missing_prop: bool
    ) -> npt.NDArray[np.intp]:
        """Return node IDs if their properties match the `queries` dict.

        `props` values could be:
            pairs (range match for floating dtype fields)
            scalar or iterables (exact or "one of" match for other fields)

        You can use the special operators '$or' and '$and' also to combine different queries
        together.

        Examples:
            >>> _node_ids_by_filter({Node.X: (0, 1), Node.MTYPE: "L1_SLAC"})
            >>> _node_ids_by_filter({Node.LAYER: [2, 3]})
            >>> _node_ids_by_filter({'$or': [{ Node.LAYER: [2, 3]},
            >>>                              { Node.X: (0, 1), Node.MTYPE: 'L1_SLAC' }]})

        """
        queries = query.resolve_nodesets(self._node_sets, self, queries, raise_missing_prop)
        properties = query.get_properties(queries)
        if raise_missing_prop:
            self._check_properties(properties)
        # load all the properties needed to execute the query, excluding the unknown properties
        data = self._get_data(properties & self.property_names)
        idx = query.resolve_ids(data, self.name, self.type, queries)
        return idx.nonzero()[0]

    def ids(
        self,
        group: NodeGroup | NodeSet = None,
        limit: int | None = None,
        sample: int | None = None,
        raise_missing_property: bool = True,
    ) -> IdsArray:
        """Node IDs corresponding to node ``group``.

        Args:
            group: See :ref:`Group Concept`
            sample: If specified, randomly choose ``sample`` number of
                IDs from the match result. If the size of the sample is greater than
                the size of the NodePopulation then all ids are taken and shuffled.

            limit: If specified, return the first ``limit`` number of
                IDs from the match result. If limit is greater than the size of the population
                all node IDs are returned.

            raise_missing_property: if True, raises if a property is not listed in this
                population. Otherwise the ids are just not selected if a property is missing.

        Returns:
            A numpy array of IDs.
        """
        # pylint: disable=too-many-branches
        preserve_order = False
        if isinstance(group, str):
            group = self._node_sets[group]
        elif isinstance(group, CircuitNodeIds):
            group = group.filter_population(self.name).get_ids()

        if group is None:
            result = np.arange(self.size)
        elif isinstance(group, NodeSet):
            result = group.get_ids(self.to_libsonata, raise_missing_property)
        elif isinstance(group, Mapping):
            result = self._node_ids_by_filter(group, raise_missing_property)
        elif isinstance(group, np.ndarray):
            result = group
            self._check_ids(result)
            preserve_order = True
        else:
            result = utils.ensure_list(group)
            # test if first value is a CircuitNodeId all values are all CircuitNodeId
            if isinstance(first(result, None), CircuitNodeId):
                try:
                    result = [cid.id for cid in result if cid.population == self.name]
                except AttributeError as e:
                    raise BluepySnapError(
                        "All values from a list must be of type int or CircuitNodeId."
                    ) from e
            self._check_ids(result)
            preserve_order = isinstance(group, Sequence)

        if sample is not None:
            if len(result) > 0:
                result = np.random.choice(result, min(sample, len(result)), replace=False)
            preserve_order = False
        if limit is not None:
            result = result[:limit]

        result = utils.ensure_ids(result)
        if preserve_order:
            return result
        else:
            return np.unique(result)

    @overload
    def get(self, group: NodeId, properties: str, raise_missing_property: bool = True) -> Any: ...
    # pyright reports a partial overlap between CircuitNodeId and Sequence[int | np.integer],
    # but a CircuitNodeId (a str and an int) can't be a sequence of ints
    @overload
    def get(  # pyright: ignore[reportOverlappingOverload]
        self,
        group: NodeId,
        properties: Collection[str] | None = None,
        raise_missing_property: bool = True,
    ) -> pd.Series: ...
    @overload
    def get(
        self, group: MultiNodeGroup, properties: str, raise_missing_property: bool = True
    ) -> pd.Series: ...
    @overload
    def get(
        self,
        group: MultiNodeGroup = None,
        *,
        properties: str,
        raise_missing_property: bool = True,
    ) -> pd.Series: ...
    @overload
    def get(
        self,
        group: MultiNodeGroup = None,
        properties: Collection[str] | None = None,
        raise_missing_property: bool = True,
    ) -> pd.DataFrame: ...
    def get(
        self,
        group: NodeGroup = None,
        properties: str | Collection[str] | None = None,
        raise_missing_property: bool = True,
    ) -> Any:
        """Node properties as a pandas Series or DataFrame.

        Args:
            group: see :ref:`Group Concept`
            properties: If specified, return only the properties in the list.
                Otherwise, return all the properties.
            raise_missing_property: when a property used for filtering ids is not present in
                the population, raise an error if True, or return empty Series/DataFrame if False.

        Returns:
            The type of the returned object depends on the type of the input parameters,
            see the Examples for an explanation of the different cases.

        Notes:
            The NodePopulation.property_names function will give you all the usable properties
            for the `properties` argument.

        Examples:
            Considering a node population composed by 3 nodes (0, 1, 2) and 12 properties,
            the following examples show the types of the returned objects.

            - If ``group`` is a single node ID and ``properties`` a single property,
              returns a single scalar value.

                >>> result = my_node_population.get(group=0, properties=Cell.MTYPE)
                >>> type(result)
                str

            - If ``group`` is a single node ID and ``properties`` a list or None,
              returns a pandas Series indexed by the properties.

                >>> result = my_node_population.get(group=0)
                >>> type(result), result.shape
                (pandas.core.series.Series, (12,))

                >>> result = my_node_population.get(group=0, properties=[Cell.MTYPE])
                >>> type(result), result.shape
                (pandas.core.series.Series, (1,))

            - If ``group`` is anything other than a single node ID, and ``properties`` is a single
              property, returns a pandas Series indexed by node IDs.

                >>> result = my_node_population.get(properties=Cell.MTYPE)
                >>> type(result), result.shape
                (pandas.core.series.Series, (3,))

                >>> result = my_node_population.get(group=[0], properties=Cell.MTYPE)
                >>> type(result), result.shape
                (pandas.core.series.Series, (1,))

            - In all the other cases, returns a pandas DataFrame indexed by node IDs.

                >>> result = my_node_population.get()
                >>> type(result), result.shape
                (pandas.core.frame.DataFrame, (3, 12))

                >>> result = my_node_population.get(group=[0])
                >>> type(result), result.shape
                (pandas.core.frame.DataFrame, (1, 12))

                >>> result = my_node_population.get(properties=[Cell.MTYPE])
                >>> type(result), result.shape
                (pandas.core.frame.DataFrame, (3, 1))

                >>> result = my_node_population.get(group=[0], properties=[Cell.MTYPE])
                >>> type(result), result.shape
                (pandas.core.frame.DataFrame, (1, 1))
        """
        if group is not None:
            if isinstance(group, (int, np.integer)):
                self._check_id(group)
            elif isinstance(group, CircuitNodeId):
                group = self.ids(group, raise_missing_property=raise_missing_property)[0]
            else:
                group = self.ids(group, raise_missing_property=raise_missing_property)

        if properties is not None and not isinstance(properties, str):
            # pandas doesn't accept a set as indexer, and it considers a tuple as a single key
            properties = list(properties)
        # the type depends on group and properties, as described by the overloads
        result: Any = self._get_data(properties=properties)
        result = result.loc[group] if group is not None else result
        result = result[properties] if properties is not None else result
        return result

    # see the comment about pyright in the overloads of get
    @overload
    def positions(self, group: NodeId) -> pd.Series: ...  # pyright: ignore[reportOverlappingOverload]
    @overload
    def positions(self, group: MultiNodeGroup = None) -> pd.DataFrame: ...
    def positions(self, group: NodeGroup = None) -> pd.Series | pd.DataFrame:
        """Node position(s) as pandas Series or DataFrame.

        Args:
            group: Which nodes will
                have their positions returned depends on the type of the ``group`` argument:

                - ``int``, ``CircuitNodeId``: return the position of a single node.
                - ``CircuitNodeIds`` return the position from a NodeCircuitNodeIds.
                - ``sequence``: return the positions from a list of node IDs.
                - ``str``: return the positions of nodes in a node set.
                - ``mapping``: return the positions of nodes matching a properties filter.
                - ``None``: return the positions of all nodes.

        Returns:
            Series of ('x', 'y', 'z') if single node ID is
            passed as ``group``. Otherwise, a pandas.DataFrame of ('x', 'y', 'z') indexed
            by node IDs.
        """
        result = self.get(group=group, properties=[Node.X, Node.Y, Node.Z])
        return result.astype(float)

    # see the comment about pyright in the overloads of get
    @overload
    def orientations(  # pyright: ignore[reportOverlappingOverload]
        self, group: NodeId
    ) -> npt.NDArray[np.float64]: ...
    @overload
    def orientations(self, group: MultiNodeGroup = None) -> pd.Series: ...
    def orientations(self, group: NodeGroup = None) -> npt.NDArray[np.float64] | pd.Series:
        """Node orientation(s) as a pandas numpy array or pandas Series.

        Args:
            group: Which nodes will
                have their positions returned depends on the type of the ``group`` argument:

                - ``int``, ``CircuitNodeId``: return the orientation of a single node.
                - ``CircuitNodeIds`` return the orientation from a NodeCircuitNodeIds.
                - ``sequence``: return the orientations from a list of node IDs.
                - ``str``: return the orientations of nodes in a node set.
                - ``mapping``: return the orientations of nodes matching a properties filter.
                - ``None``: return the orientations of all nodes.

        Returns:
            A 3x3 rotation matrix if a single node ID is passed as ``group``.
            Otherwise a pandas Series with rotation matrices indexed by node IDs.
        """
        # need to keep this quaternion ordering for quaternion2mat (expects w, x, y , z)
        props = np.array(
            [Node.ORIENTATION_W, Node.ORIENTATION_X, Node.ORIENTATION_Y, Node.ORIENTATION_Z]
        )
        props_mask = np.isin(props, list(self.property_names))
        orientation_count = np.count_nonzero(props_mask)
        if orientation_count == 4:
            trans = utils.quaternion2mat
        elif orientation_count in [1, 2, 3]:
            raise BluepySnapError(
                "Missing orientation fields. Should be 4 quaternions or euler angles or nothing"
            )
        else:
            # need to keep this rotation_angle ordering for euler2mat (expects z, y, x)
            props = np.array(
                [
                    Node.ROTATION_ANGLE_Z,
                    Node.ROTATION_ANGLE_Y,
                    Node.ROTATION_ANGLE_X,
                ]
            )
            props_mask = np.isin(props, list(self.property_names))
            trans = utils.euler2mat

        result = self.get(group=group, properties=props[props_mask])

        def _get_values(prop: str) -> Any:
            """Retrieve prop from the result Dataframe/Series."""
            if isinstance(result, pd.Series):
                return [result.get(prop, 0)]
            return result.get(prop, np.zeros((result.shape[0],)))

        args = [_get_values(prop) for prop in props]
        if utils.is_node_id(group):
            return trans(*args)[0]
        return pd.Series(trans(*args), index=result.index, name="orientation")

    def count(self, group: NodeGroup = None) -> int:
        """Total number of nodes for a given node group.

        Args:
            group: Which nodes will
                have their positions returned depends on the type of the ``group`` argument:

                - ``int``, ``CircuitNodeId``: return the count of a single node.
                - ``CircuitNodeIds`` return the count of nodes from a NodeCircuitNodeIds.
                - ``sequence``: return the count of nodes from a list of node IDs.
                - ``str``: return the count of nodes in a node set.
                - ``mapping``: return count of nodes matching a properties filter.
                - ``None``: return the count of all nodes.

        Returns:
            The total number of nodes in a given group.
        """
        return len(self.ids(group))

    @cached_property
    def morph(self) -> "MorphHelper":
        """Access to node morphologies."""
        from bluepysnap.morph import MorphHelper

        return MorphHelper(
            self._properties.morphologies_dir,
            self,
            alternate_morphologies=self._properties.alternate_morphology_formats,
        )

    @cached_property
    def models(self) -> "NeuronModelsHelper":
        """Access to node neuron models."""
        from bluepysnap.neuron_models import NeuronModelsHelper

        return NeuronModelsHelper(self._properties, self)

    @property
    def h5_filepath(self) -> str:
        """Get the H5 nodes file associated with population."""
        return self.config["nodes_file"]

    @cached_property
    def spatial_segment_index(self) -> Any:
        """Access to edges spatial index."""
        from brain_indexer import open_index

        index_dir = self._properties.spatial_segment_index_dir
        if not index_dir:
            raise BluepySnapError(f"It appears {self.name} does not have segment indices")
        return open_index(index_dir)

    def __getstate__(self) -> tuple["Circuit", str]:
        """Make NodePopulation pickle-able, without storing state of caches."""
        return (self._circuit, self.name)

    def __setstate__(self, state: tuple["Circuit", str]) -> None:
        """Load from pickle state."""
        circuit, name = state
        self.__init__(circuit=circuit, population_name=name)
