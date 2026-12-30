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

"""Edge population access."""

import builtins
import inspect
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence, Sized
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, overload

import libsonata
import numpy as np
import numpy.typing as npt
import pandas as pd
from more_itertools import first

from bluepysnap import query, utils
from bluepysnap.circuit_ids import CircuitEdgeIds, CircuitNodeId
from bluepysnap.circuit_ids_types import IDS_DTYPE, CircuitEdgeId
from bluepysnap.edges.edge_population_stats import StatsHelper
from bluepysnap.exceptions import BluepySnapError
from bluepysnap.sonata_constants import DYNAMICS_PREFIX, ConstContainer, Edge
from bluepysnap.typing import (
    Connection,
    ConnectionWithCount,
    ConnectionWithEdgeIds,
    EdgeGroup,
    IdsArray,
    NodeGroup,
)

if TYPE_CHECKING:
    from bluepysnap.circuit import Circuit
    from bluepysnap.nodes.node_population import NodePopulation


def _is_empty(xs: Sized | None) -> bool:
    return (xs is not None) and (len(xs) == 0)


def _estimate_range_size(
    func: Callable[[Any], libsonata.Selection],
    node_ids: Sequence[int] | npt.NDArray[np.integer],
    n: int = 3,
) -> np.floating:
    """Median size of index second level for some node IDs from the provided list."""
    assert len(node_ids) > 0
    if len(node_ids) > n:
        node_ids = np.random.choice(node_ids, size=n, replace=False)
    return np.median([len(func(node_id).ranges) for node_id in node_ids])


class EdgePopulation:
    """Edge population access."""

    def __init__(self, circuit: "Circuit", population_name: str) -> None:
        """Initializes a EdgePopulation object from a EdgeStorage and a population name.

        Args:
            circuit: the circuit object containing the edge population
            population_name: the name of the edge population

        Returns:
            An EdgePopulation object.
        """
        self._circuit = circuit
        self.name = population_name

    @property
    def to_libsonata(self) -> libsonata.EdgePopulation:
        """Libsonata node population.

        Not cached because it would keep the hdf5 file open.
        """
        return self._circuit.to_libsonata.edge_population(self.name)

    @cached_property
    def _properties(self) -> Any:
        """Edge population properties."""
        return self._circuit.to_libsonata.edge_population_properties(self.name)

    @staticmethod
    def _resolve_node_ids(nodes: "NodePopulation", group: NodeGroup) -> IdsArray | None:
        """Node IDs corresponding to node group filter."""
        if group is None:
            return None
        return nodes.ids(group)

    @property
    def size(self) -> int:
        """Population size."""
        return self.to_libsonata.size

    def _nodes(self, population_name: str) -> "NodePopulation":
        """Returns the NodePopulation corresponding to population."""
        result = self._circuit.nodes[population_name]
        return result

    @property
    def type(self) -> str:
        """Population type."""
        return self._properties.type

    @cached_property
    def source(self) -> "NodePopulation":
        """Source NodePopulation."""
        return self._nodes(self.to_libsonata.source)

    @cached_property
    def target(self) -> "NodePopulation":
        """Target NodePopulation."""
        return self._nodes(self.to_libsonata.target)

    @cached_property
    def _attribute_names(self) -> set[str]:
        return set(self.to_libsonata.attribute_names)

    @cached_property
    def _dynamics_params_names(self) -> set[str]:
        return set(utils.add_dynamic_prefix(self.to_libsonata.dynamics_attribute_names))

    @property
    def _topology_property_names(self) -> set[str]:
        return {Edge.SOURCE_NODE_ID, Edge.TARGET_NODE_ID}

    @property
    def config(self) -> dict[str, Any]:
        """Access the configuration for the population.

        This configuration is extended with:

        * 'components' of the circuit config
        * 'edges_file': the path the h5 file containing the population.
        """
        return self._circuit.get_edge_population_config(self.name)

    @property
    def property_names(self) -> set[str]:
        """Set of available edge properties.

        Notes:
            Properties are a combination of the group attributes, the dynamics_params and the
            topology properties.
        """
        return self._attribute_names | self._dynamics_params_names | self._topology_property_names

    @cached_property
    def property_dtypes(self) -> pd.Series:
        """Returns the dtypes of all the properties.

        Returns:
            series indexed by field name with the corresponding dtype as value.
        """
        return self.get([0], list(self.property_names)).dtypes.sort_index()

    @cached_property
    def stats(self) -> StatsHelper:
        """Access edge population stats methods."""
        return StatsHelper(self)

    def container_property_names(self, container: builtins.type[ConstContainer]) -> list[str]:
        """Lists the ConstContainer properties shared with the EdgePopulation.

        Args:
            container: a container class for edge properties.

        Returns:
            A list of strings corresponding to the properties that you can use from the
            container class

        Examples:
            >>> from bluepysnap.sonata_constants import Edge
            >>> print(my_edge_population.container_property_names(Edge))
            >>> ["AXONAL_DELAY", "SYN_WEIGHT"]  # values you can use with my_edge_population
        """
        if not inspect.isclass(container) or not issubclass(container, ConstContainer):
            raise BluepySnapError("'container' must be a subclass of ConstContainer")
        in_file = self.property_names
        return [k for k in container.key_set() if container.get(k) in in_file]

    def _get_property(self, prop: str, selection: libsonata.Selection) -> npt.NDArray[Any]:
        if prop == Edge.SOURCE_NODE_ID:
            result = utils.ensure_ids(self.to_libsonata.source_nodes(selection))
        elif prop == Edge.TARGET_NODE_ID:
            result = utils.ensure_ids(self.to_libsonata.target_nodes(selection))
        elif prop in self._attribute_names:
            result = self.to_libsonata.get_attribute(prop, selection)
        elif prop in self._dynamics_params_names:
            result = self.to_libsonata.get_dynamics_attribute(
                prop.split(DYNAMICS_PREFIX)[1], selection
            )
        else:
            raise BluepySnapError(f"No such property: {prop}")
        return result

    def _get(self, selection: libsonata.Selection, properties: Any = None) -> Any:
        """Get an array of edge IDs or DataFrame with edge properties.

        The type of the result depends on ``properties``, as described by the overloads of get.
        """
        edge_ids = utils.ensure_ids(selection.flatten())
        if properties is None:
            return edge_ids

        if utils.is_iterable(properties):
            # pandas doesn't accept a set as columns
            properties = list(properties)
            if len(edge_ids) == 0:
                result = pd.DataFrame(columns=properties)
            else:
                result = pd.DataFrame(index=edge_ids)
                for p in properties:
                    result[p] = self._get_property(p, selection)
        else:
            if len(edge_ids) == 0:
                result = pd.Series(name=properties, dtype=np.float64)
            else:
                result = pd.Series(
                    self._get_property(properties, selection), index=edge_ids, name=properties
                )

        return result

    def _edge_ids_by_filter(self, queries: Mapping[str, Any], raise_missing_prop: bool) -> IdsArray:
        """Return edge IDs if their properties match the `queries` dict.

        `props` values could be:
            pairs (range match for floating dtype fields)
            scalar or iterables (exact or "one of" match for other fields)

        You can use the special operators '$or' and '$and' also to combine different queries
        together.

        Examples:
            >>> self._edge_ids_by_filter({ Edge.POST_SECTION_ID: (0, 1),
            >>>                            Edge.AXONAL_DELAY: (.5, 2.) })
            >>> self._edge_ids_by_filter({'$or': [{ Edge.PRE_X_CENTER: [2, 3]},
            >>>                              { Edge.POST_SECTION_POS: (0, 1),
            >>>                              Edge.SYN_WEIGHT: (0.,1.4) }]})

        """
        properties = query.get_properties(queries)
        unknown_props = properties - self.property_names
        if raise_missing_prop and unknown_props:
            raise BluepySnapError(f"Unknown edge properties: {unknown_props}")
        res = []
        ids = self.ids(None)
        chunk_size = int(1e8)
        for chunk in np.array_split(ids, 1 + len(ids) // chunk_size):
            data = self.get(chunk, list(properties - unknown_props))
            res.extend(chunk[query.resolve_ids(data, self.name, self.type, queries)])
        return np.array(res, dtype=IDS_DTYPE)

    def ids(
        self,
        group: EdgeGroup = None,
        limit: int | None = None,
        sample: int | None = None,
        raise_missing_property: bool = True,
    ) -> IdsArray:
        """Edge IDs corresponding to edges ``edge_ids``.

        Args:
            group: Which IDs will be
                returned depends on the type of the ``group`` argument:

                - ``None``: return all IDs.
                - ``int``, ``CircuitEdgeId``: return a single edge ID.
                - ``CircuitEdgeIds`` return IDs of edges the edge population in an array.
                - ``sequence``: return IDs of edges in an array.

            sample: If specified, randomly choose ``sample`` number of
                IDs from the match result. If the size of the sample is greater than
                the size of the EdgePopulation then all ids are taken and shuffled.

            limit: If specified, return the first ``limit`` number of
                IDs from the match result. If limit is greater than the size of the population
                all node IDs are returned.

            raise_missing_property: if True, raises if a property is not listed in this
                population. Otherwise the ids are just not selected if a property is missing.

        Returns:
            A numpy array of IDs.
        """
        if group is None:
            result = self.to_libsonata.select_all().flatten()
        elif isinstance(group, CircuitEdgeIds):
            result = group.filter_population(self.name).get_ids()
        elif isinstance(group, np.ndarray):
            result = group
        elif isinstance(group, Mapping):
            result = self._edge_ids_by_filter(
                queries=group, raise_missing_prop=raise_missing_property
            )
        else:
            result = utils.ensure_list(group)
            # test if first value is a CircuitEdgeId if yes then all values must be CircuitEdgeId
            if isinstance(first(result, None), CircuitEdgeId):
                try:
                    result = [cid.id for cid in result if cid.population == self.name]
                except AttributeError as e:
                    raise BluepySnapError(
                        "All values from a list must be of type int or CircuitEdgeId."
                    ) from e
        if sample is not None:
            if len(result) > 0:
                result = np.random.choice(result, min(sample, len(result)), replace=False)
        if limit is not None:
            result = result[:limit]
        return utils.ensure_ids(result)

    @overload
    def get(self, edge_ids: EdgeGroup, properties: None = None) -> IdsArray: ...
    @overload
    def get(self, edge_ids: EdgeGroup, properties: str) -> pd.Series: ...
    @overload
    def get(self, edge_ids: EdgeGroup, properties: Collection[str]) -> pd.DataFrame: ...
    def get(self, edge_ids: EdgeGroup, properties: str | Collection[str] | None = None) -> Any:
        """Edge properties as pandas DataFrame.

        Args:
            edge_ids: array-like of edge IDs
            properties: an edge property name or a list of edge property names

        Returns:
            - A numpy array of edge IDs if ``properties`` is None.
            - A pandas Series indexed by edge IDs if ``properties`` is scalar.
            - A pandas DataFrame indexed by edge IDs if ``properties`` is list.

        Notes:
            The EdgePopulation.property_names function will give you all the usable properties
            for the `properties` argument.
        """
        edge_ids = self.ids(edge_ids)
        selection = libsonata.Selection(edge_ids)
        return self._get(selection, properties)

    def positions(
        self,
        edge_ids: EdgeGroup,
        side: Literal["afferent", "efferent"],
        kind: Literal["center", "surface"],
    ) -> pd.DataFrame:
        """Edge positions as a pandas DataFrame.

        Args:
            edge_ids: array-like of edge IDs
            side: ``afferent`` or ``efferent``
            kind: ``center`` or ``surface``

        Returns:
            Pandas Dataframe with ('x', 'y', 'z') columns indexed by edge IDs.
        """
        assert side in ("afferent", "efferent")
        assert kind in ("center", "surface")
        props = {f"{side}_{kind}_{p}": p for p in ["x", "y", "z"]}
        result = self.get(edge_ids, list(props))
        # assign the columns instead of using rename, because rename copies the data in pandas<3
        result.columns = [props[c] for c in result.columns]
        return result.sort_index(axis=1)

    def afferent_nodes(self, target: NodeGroup, unique: bool = True) -> IdsArray:
        """Get afferent node IDs for given target ``node_id``.

        Notes:
            Afferent nodes are nodes projecting an outgoing edge to one of the ``target`` node.

        Args:
            target: the target you want to resolve
            and use as target nodes.
            unique: If ``True``, return only unique afferent node IDs.

        Returns:
            Afferent node IDs for all the targets.
        """
        if target is not None:
            selection = self.to_libsonata.afferent_edges(
                self._resolve_node_ids(self.target, target)
            )
        else:
            selection = self.to_libsonata.select_all()
        result = self.to_libsonata.source_nodes(selection)
        if unique:
            result = np.unique(result)
        return utils.ensure_ids(result)

    def efferent_nodes(self, source: NodeGroup, unique: bool = True) -> IdsArray:
        """Get efferent node IDs for given source ``node_id``.

        Notes:
            Efferent nodes are nodes receiving an incoming edge from one of the ``source`` node.

        Args:
            source: the source you want to resolve
                and use as source nodes.
            unique: If ``True``, return only unique afferent node IDs.

        Returns:
            Efferent node IDs for all the sources.
        """
        if source is not None:
            selection = self.to_libsonata.efferent_edges(
                self._resolve_node_ids(self.source, source)
            )
        else:
            selection = self.to_libsonata.select_all()
        result = self.to_libsonata.target_nodes(selection)
        if unique:
            result = np.unique(result)
        return utils.ensure_ids(result)

    @overload
    def pathway_edges(
        self, source: NodeGroup = None, target: NodeGroup = None, properties: None = None
    ) -> IdsArray: ...
    @overload
    def pathway_edges(self, source: NodeGroup, target: NodeGroup, properties: str) -> pd.Series: ...
    @overload
    def pathway_edges(
        self, source: NodeGroup = None, target: NodeGroup = None, *, properties: str
    ) -> pd.Series: ...
    @overload
    def pathway_edges(
        self, source: NodeGroup, target: NodeGroup, properties: Collection[str]
    ) -> pd.DataFrame: ...
    @overload
    def pathway_edges(
        self, source: NodeGroup = None, target: NodeGroup = None, *, properties: Collection[str]
    ) -> pd.DataFrame: ...
    def pathway_edges(
        self,
        source: NodeGroup = None,
        target: NodeGroup = None,
        properties: str | Collection[str] | None = None,
    ) -> Any:
        """Get edges corresponding to ``source`` -> ``target`` connections.

        Args:
            source: source node group
            target: target node group
            properties: None / edge property name / list of edge property names

        Returns:
            - A numpy array of edge IDs, if ``properties`` is None or empty;
            - Pandas Series indexed by edge IDs if ``properties`` is string;
            - Pandas DataFrame indexed by edge IDs if ``properties`` is list.
        """
        return self._pathway_edges(source, target, properties)

    def _pathway_edges(
        self, source: NodeGroup, target: NodeGroup, properties: str | Collection[str] | None
    ) -> Any:
        """Implementation of pathway_edges, without the overloads.

        The methods that forward ``properties`` call it, because ty fails to match a call to the
        overloads of pathway_edges when all the arguments are unions (pyright accepts it).
        """
        if source is None and target is None:
            raise BluepySnapError("Either `source` or `target` should be specified")

        source_node_ids = self._resolve_node_ids(self.source, source)
        target_edge_ids = self._resolve_node_ids(self.target, target)

        if source_node_ids is None:
            selection = self.to_libsonata.afferent_edges(target_edge_ids)
        elif target_edge_ids is None:
            selection = self.to_libsonata.efferent_edges(source_node_ids)
        else:
            selection = self.to_libsonata.connecting_edges(source_node_ids, target_edge_ids)

        # The truthiness of numpy arrays with 2+ items raises, and iterators have no len
        # (not in the annotations, but still accepted at runtime for backward compatibility)
        if properties is not None and not isinstance(properties, str):
            properties = list(properties)
        if properties:
            return self._get(selection, properties)
        return utils.ensure_ids(selection.flatten())

    @overload
    def afferent_edges(self, node_id: NodeGroup, properties: None = None) -> IdsArray: ...
    @overload
    def afferent_edges(self, node_id: NodeGroup, properties: str) -> pd.Series: ...
    @overload
    def afferent_edges(self, node_id: NodeGroup, properties: Collection[str]) -> pd.DataFrame: ...
    def afferent_edges(
        self, node_id: NodeGroup, properties: str | Collection[str] | None = None
    ) -> Any:
        """Get afferent edges for given ``node_id``.

        Args:
            node_id: Target node ID.
            properties: An edge property name, a list of edge property names, or None.

        Returns:
            - A pandas Series indexed by edge ID if ``properties`` is a string.
            - A pandas DataFrame indexed by edge ID if ``properties`` is a list.
            - A numpy array of edge IDs, if ``properties`` is None or empty.
        """
        return self._pathway_edges(source=None, target=node_id, properties=properties)

    @overload
    def efferent_edges(self, node_id: NodeGroup, properties: None = None) -> IdsArray: ...
    @overload
    def efferent_edges(self, node_id: NodeGroup, properties: str) -> pd.Series: ...
    @overload
    def efferent_edges(self, node_id: NodeGroup, properties: Collection[str]) -> pd.DataFrame: ...
    def efferent_edges(
        self, node_id: NodeGroup, properties: str | Collection[str] | None = None
    ) -> Any:
        """Get efferent edges for given ``node_id``.

        Args:
            node_id: source node ID
            properties: None / edge property name / list of edge property names

        Returns:
            - A numpy array of edge IDs, if ``properties`` is None or empty;
            - Pandas Series indexed by edge IDs if ``properties`` is string;
            - Pandas DataFrame indexed by edge IDs if ``properties`` is list.
        """
        return self._pathway_edges(source=node_id, target=None, properties=properties)

    @overload
    def pair_edges(
        self, source_node_id: NodeGroup, target_node_id: NodeGroup, properties: None = None
    ) -> IdsArray: ...
    @overload
    def pair_edges(
        self, source_node_id: NodeGroup, target_node_id: NodeGroup, properties: str
    ) -> pd.Series: ...
    @overload
    def pair_edges(
        self, source_node_id: NodeGroup, target_node_id: NodeGroup, properties: Collection[str]
    ) -> pd.DataFrame: ...
    def pair_edges(
        self,
        source_node_id: NodeGroup,
        target_node_id: NodeGroup,
        properties: str | Collection[str] | None = None,
    ) -> Any:
        """Get edges corresponding to ``source_node_id`` -> ``target_node_id`` connection.

        Args:
            source_node_id: source node ID
            target_node_id: target node ID
            properties: None / edge property name / list of edge property names

        Returns:
            - A numpy array of edge IDs, if ``properties`` is None or empty;
            - Pandas Series indexed by edge IDs if ``properties`` is string;
            - Pandas DataFrame indexed by edge IDs if ``properties`` is list.
        """
        return self._pathway_edges(
            source=source_node_id, target=target_node_id, properties=properties
        )

    def _iter_connections(
        self,
        source_node_ids: IdsArray | None,
        target_node_ids: IdsArray | None,
        unique_node_ids: bool,
        shuffle: bool,
    ) -> Iterator[tuple[int, int, int]]:
        """Iterate through `source_node_ids` -> `target_node_ids` connections."""

        # pylint: disable=too-many-branches,too-many-locals
        def _optimal_direction() -> Literal["source", "target"]:
            """Choose between source and target node IDs for iterating."""
            if target_node_ids is None and source_node_ids is None:
                raise BluepySnapError("Either `source` or `target` should be specified")
            if source_node_ids is None:
                return "target"
            if target_node_ids is None:
                return "source"
            else:
                # Checking the indexing 'direction'. One direction has contiguous indices.
                range_size_source = _estimate_range_size(
                    self.to_libsonata.efferent_edges, source_node_ids
                )
                range_size_target = _estimate_range_size(
                    self.to_libsonata.afferent_edges, target_node_ids
                )
                return "source" if (range_size_source < range_size_target) else "target"

        if _is_empty(source_node_ids) or _is_empty(target_node_ids):
            return

        direction = _optimal_direction()
        if direction == "target":
            primary_node_ids, secondary_node_ids = target_node_ids, source_node_ids
            get_connected_node_ids = self.afferent_nodes
        else:
            primary_node_ids, secondary_node_ids = source_node_ids, target_node_ids
            get_connected_node_ids = self.efferent_nodes

        # _optimal_direction raises if both are None, and the primary side is never None
        assert primary_node_ids is not None
        primary_node_ids = np.unique(primary_node_ids)
        if shuffle:
            np.random.shuffle(primary_node_ids)

        if secondary_node_ids is not None:
            secondary_node_ids = np.unique(secondary_node_ids)

        secondary_node_ids_used = set()

        # tolist converts the numpy scalars to the ints in the annotations
        for key_node_id in primary_node_ids.tolist():
            connected_node_ids = get_connected_node_ids(key_node_id, unique=False)
            # [[secondary_node_id, count], ...]
            connected_node_ids_with_count = np.stack(
                np.unique(connected_node_ids, return_counts=True)
            ).transpose()
            # np.stack(uint64, int64) -> float64
            connected_node_ids_with_count = connected_node_ids_with_count.astype(np.uint32)
            if secondary_node_ids is not None:
                mask = np.isin(
                    connected_node_ids_with_count[:, 0], secondary_node_ids, assume_unique=True
                )
                connected_node_ids_with_count = connected_node_ids_with_count[mask]
            if shuffle:
                np.random.shuffle(connected_node_ids_with_count)

            for conn_node_id, edge_count in connected_node_ids_with_count.tolist():
                if unique_node_ids and (conn_node_id in secondary_node_ids_used):
                    continue
                if direction == "target":
                    yield conn_node_id, key_node_id, edge_count
                else:
                    yield key_node_id, conn_node_id, edge_count
                if unique_node_ids:
                    secondary_node_ids_used.add(conn_node_id)
                    break

    def _add_circuit_ids(
        self, its: Iterable[tuple[int, int, int]]
    ) -> Iterator[ConnectionWithCount]:
        """Completes the CircuitNodeId."""
        return (
            (
                CircuitNodeId(self.source.name, source_id),
                CircuitNodeId(self.target.name, target_id),
                count,
            )
            for source_id, target_id, count in its
        )

    def _add_edge_ids(self, its: Iterable[tuple[int, int, int]]) -> Iterator[ConnectionWithEdgeIds]:
        """Completes the CircuitNodeId and adds the CircuitEdgeIds."""
        return (
            (
                CircuitNodeId(self.source.name, source_id),
                CircuitNodeId(self.target.name, target_id),
                CircuitEdgeIds.from_dict({self.name: self.pair_edges(source_id, target_id)}),
            )
            for source_id, target_id, _ in its
        )

    def _omit_edge_count(self, its: Iterable[tuple[int, int, int]]) -> Iterator[Connection]:
        """Completes the CircuitNodeId and removes the edge count."""
        return (
            (
                CircuitNodeId(self.source.name, source_id),
                CircuitNodeId(self.target.name, target_id),
            )
            for source_id, target_id, _ in its
        )

    @overload
    def iter_connections(
        self,
        source: NodeGroup = None,
        target: NodeGroup = None,
        unique_node_ids: bool = False,
        shuffle: bool = False,
        return_edge_ids: Literal[False] = False,
        return_edge_count: Literal[False] = False,
    ) -> Iterator[Connection]: ...
    @overload
    def iter_connections(
        self,
        source: NodeGroup = None,
        target: NodeGroup = None,
        unique_node_ids: bool = False,
        shuffle: bool = False,
        *,
        return_edge_ids: Literal[True],
        return_edge_count: Literal[False] = False,
    ) -> Iterator[ConnectionWithEdgeIds]: ...
    @overload
    def iter_connections(
        self,
        source: NodeGroup = None,
        target: NodeGroup = None,
        unique_node_ids: bool = False,
        shuffle: bool = False,
        return_edge_ids: Literal[False] = False,
        *,
        return_edge_count: Literal[True],
    ) -> Iterator[ConnectionWithCount]: ...
    @overload
    def iter_connections(
        self,
        source: NodeGroup = None,
        target: NodeGroup = None,
        unique_node_ids: bool = False,
        shuffle: bool = False,
        return_edge_ids: bool = False,
        return_edge_count: bool = False,
    ) -> Iterator[Connection | ConnectionWithCount | ConnectionWithEdgeIds]: ...
    def iter_connections(
        self,
        source: NodeGroup = None,
        target: NodeGroup = None,
        unique_node_ids: bool = False,
        shuffle: bool = False,
        return_edge_ids: bool = False,
        return_edge_count: bool = False,
    ) -> Iterator[Connection | ConnectionWithCount | ConnectionWithEdgeIds]:
        """Iterate through ``source`` -> ``target`` connections.

        Args:
            source: source node group
            target: target node group
            unique_node_ids: if True, no node ID will be used more than once as source or
                target for edges. Careful, this flag does not provide unique (source, target)
                pairs but unique node IDs.
            shuffle: if True, result order would be (somewhat) randomized
            return_edge_count: if True, edge count is added to yield result
            return_edge_ids: if True, edge ID list is added to yield result

        ``return_edge_count`` and ``return_edge_ids`` are mutually exclusive.

        Yields:
            - (source_node_id, target_node_id, edge_ids) if ``return_edge_ids`` is True;
            - (source_node_id, target_node_id, edge_count) if ``return_edge_count`` is True;
            - (source_node_id, target_node_id) otherwise.
        """
        if return_edge_ids and return_edge_count:
            raise BluepySnapError(
                "`return_edge_count` and `return_edge_ids` are mutually exclusive"
            )

        source_node_ids = self._resolve_node_ids(self.source, source)
        target_node_ids = self._resolve_node_ids(self.target, target)

        it = self._iter_connections(source_node_ids, target_node_ids, unique_node_ids, shuffle)

        if return_edge_count:
            return self._add_circuit_ids(it)
        elif return_edge_ids:
            return self._add_edge_ids(it)
        else:
            return self._omit_edge_count(it)

    @property
    def h5_filepath(self) -> str:
        """Get the H5 edges file associated with population."""
        return self.config["edges_file"]

    @cached_property
    def spatial_synapse_index(self) -> Any:
        """Access to edges spatial index."""
        from brain_indexer import open_index

        index_dir = self._properties.spatial_synapse_index_dir
        if not index_dir:
            raise BluepySnapError(f"It appears {self.name} does not have synapse indices")
        return open_index(index_dir)

    def __getstate__(self) -> tuple["Circuit", str]:
        """Make EdgePopulation pickle-able, without storing state of caches."""
        return self._circuit, self.name

    def __setstate__(self, state: tuple["Circuit", str]) -> None:
        """Load from pickle state."""
        circuit, population_name = state
        self.__init__(circuit, population_name)
