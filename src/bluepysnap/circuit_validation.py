"""Standalone module that validates Sonata circuit. See ``validate`` function.

The idea here is to not depend on libsonata if possible, so we can use this in all situations
"""

import logging
import os
from collections.abc import Generator, Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt
import pandas as pd

from bluepysnap import schemas
from bluepysnap._typing import ValidationErrors
from bluepysnap.config import Parser
from bluepysnap.exceptions import BluepySnapValidationError
from bluepysnap.morph_constants import EXTENSIONS_MAPPING
from bluepysnap.sonata_constants import DEFAULT_EDGE_TYPE, DEFAULT_NODE_TYPE
from bluepysnap.utils import load_json, print_validation_errors

L = logging.getLogger("brainbuilder")
MAX_MISSING_FILES_DISPLAY = 10
# Node population types whose model templates are JSON files in 'point_neuron_models_dir'
POINT_NEURON_TYPES = {"nest_point", "brian2_point"}


@contextmanager
def _np_printoptions() -> Generator[None]:
    """Get numpy print options."""
    with np.printoptions(legacy=("1.25" if np.version.version >= "2.0.0" else None)):
        yield


def _check_partial_circuit_config(config: Mapping[str, Any]) -> bool:
    return config.get("metadata", {}).get("status") == "partial"


def _check_components_dir(name: str, components: Mapping[str, Any]) -> ValidationErrors:
    """Checks existence of directory within Sonata config 'components'.

    Args:
        name: components directory name
        components: ref to config's components

    Returns:
        List of errors, empty if no errors
    """
    dirpath = components.get(name)
    if not dirpath or not Path(dirpath).is_dir():
        return [BluepySnapValidationError.fatal(f'Invalid components "{name}": {dirpath}')]
    return []


def _check_files(name: str, files: Iterable[Path]) -> ValidationErrors:
    """Checks for existence of files within an h5 group.

    Args:
        name: h5 group name
        files: files to check for existence

    Returns:
        List of errors, empty if no errors
    """
    files = set(files)
    missing = []
    for f in sorted(files):
        if not f.is_file():
            missing.append(f)

        if len(missing) >= MAX_MISSING_FILES_DISPLAY:
            break

    if missing:
        filenames = "".join(f"\t{m.name}\n" for m in missing)

        return [
            BluepySnapValidationError.warning(
                f"missing at least {len(missing)} files in group {name}:\n{filenames}"
            )
        ]

    return []


def _check_duplicate_populations(networks: Mapping[str, Any], key: str) -> ValidationErrors:
    """Check that that for key = nodes|edges, no duplicate populations names exists."""
    seen: set[str] = set()
    errors = []
    for network in networks.get(key, {}):
        for population in network.get("populations", {}):
            if population in seen:
                errors.append(
                    BluepySnapValidationError.fatal(
                        f'Already have population "{population}" in config for type "{key}"'
                    )
                )
            seen.add(population)

    return errors


def _find_nodes_population(
    node_population_name: str, nodes: Iterable[dict[str, Any]]
) -> dict[str, Any] | None:
    """Finds node population item in config.

    Args:
        node_population_name: name of node population
        nodes: "nodes" part of the resolved bluepysnap config

    Returns:
        A dict item of "nodes" of the resolved bluepysnap config.
        None if it finds nothing.
    """
    for nodes_dict in nodes:
        if node_population_name in nodes_dict.get("populations", {}):
            return nodes_dict

    return None


def _get_group_name(group: h5py.Group, parents: int = 0) -> Path:
    """Gets group name of h5 group.

    Args:
        group: nodes group in nodes .h5 file
        parents: number of extra parents needed
    """
    return Path(*Path(group.name).parts[-(parents + 1) :])


def _get_model_template_file(model_template: str) -> str:
    """Resolves 'model_template' field of nodes group to a proper filename."""
    parts = model_template.split(":", 1)
    return parts[1] + "." + parts[0]


def _get_point_model_template_file(model_template: str) -> str:
    """Resolves 'model_template' of a point neuron nodes group to a proper filename.

    NEST names the template (``iaf_psc_alpha``) and Brian2 prefixes it (``json:adex``); both are
    a JSON file in 'point_neuron_models_dir'.
    """
    return model_template.split(":", 1)[-1] + ".json"


def _check_library(group: h5py.Group) -> ValidationErrors:
    """Checks that every '@library' entry of a nodes group has its dataset.

    Args:
        group: nodes group in nodes .h5 file

    Returns:
        List of errors, empty if no errors
    """
    if "@library" not in group:
        return []
    return [
        BluepySnapValidationError.fatal(
            f"'{group.name}/@library/{k}' has no '{k}' dataset in {group.file.filename}"
        )
        for k, v in group["@library"].items()
        if isinstance(v, h5py.Dataset) and k not in group
    ]


def _nodes_group_to_dataframe(group: h5py.Group, population: h5py.Group) -> pd.DataFrame:
    """Transforms hdf5 population group to pandas DataFrame.

    Args:
        group: HDF5 nodes group
        population: HDF5 nodes population

    Returns:
        dataframe with all group attributes
    """
    # TODO: remove multi-indexing (BBP only supports group '0')
    df = pd.DataFrame(population["node_type_id"][:], columns=["type_id"])
    size = df.size
    df["id"] = population["node_id"] if "node_id" in population else np.arange(size)
    df["group_id"] = population["node_group_id"] if "node_group_id" in population else 0
    df["group_index"] = (
        population["node_group_index"] if "node_group_index" in population else np.arange(size)
    )
    df = df[df["group_id"] == int(str(_get_group_name(group)))]

    for k, v in group.items():
        if k == "@library":
            continue
        if isinstance(v, h5py.Dataset):
            if v.dtype == h5py.string_dtype():
                df[k] = v.asstr()[:]
            else:
                df[k] = v[:]

    if "@library" in group:
        for k, v in group["@library"].items():
            # an entry without its dataset is reported by _check_library
            if isinstance(v, h5py.Dataset) and k in df:
                df[k] = pd.Categorical.from_codes(df[k], categories=v.asstr()[:])

    return df


def _check_bio_nodes_group(
    group_df: pd.DataFrame,
    group: h5py.Group,
    population: dict[str, Any],
    population_name: str,
    ignore_node_properties: Iterable[str],
) -> ValidationErrors:
    """Checks biophysical nodes group for errors.

    Args:
        group_df: nodes group as a dataframe
        group: nodes group in nodes .h5 file
        population: a merged dictionary (current population and 'components' in config)
        population_name: name of the population
        ignore_node_properties: Node properties to ignore when validating. Ignoring
            'model_template' also skips the 'biophysical_neuron_models_dir' existence check.

    Returns:
        List of errors, empty if no errors
    """
    L.debug("Check biophysical nodes group")

    errors = []

    group_name = _get_group_name(group, parents=1)

    morph_dirs: set[tuple[str, str]] = set()
    if "morphologies_dir" in population:
        dir_errors = _check_components_dir("morphologies_dir", population)
        errors += dir_errors
        if len(dir_errors) == 0:
            morph_dirs = {(population["morphologies_dir"], "swc")}

    if "alternate_morphologies" in population:
        for morph_type, morph_path in population["alternate_morphologies"].items():
            if Path(morph_path).is_file():
                if morph_type == "h5v1":
                    morph_dirs |= {(morph_path, "h5")}
                else:
                    msg = (
                        f"Morphology path `{morph_path}` is a file, "
                        "but that is only suported for h5v1"
                    )
                    errors += [BluepySnapValidationError.fatal(msg)]
                continue
            dir_errors = _check_components_dir(morph_type, population["alternate_morphologies"])
            errors += dir_errors
            if dir_errors:
                continue

            for extension, _type in EXTENSIONS_MAPPING.items():
                if _type == morph_type:
                    morph_dirs |= {(morph_path, extension)}

    if "morphologies_dir" not in population and "alternate_morphologies" not in population:
        errors.append(
            BluepySnapValidationError.fatal(
                "at least one of 'morphologies_dir' or 'alternate_morphologies' "
                f"must to be defined for 'biophysical' population '{population_name}'"
            )
        )

    if "morphology" in group_df.columns:
        for morph_path, extension in morph_dirs:
            L.debug("Checking morph files (%s): %s", extension, morph_path)

            if extension == "h5" and Path(morph_path).is_file():
                with h5py.File(morph_path) as h5:
                    # Compare each name as path (e.g., "morphology/<id>" in spiny morphologies)
                    missing = {m for m in group_df["morphology"].unique() if m not in h5}
                if len(missing) > MAX_MISSING_FILES_DISPLAY:
                    msg = (
                        f"Missing at least {len(missing)} morphologies in the container: "
                        f"`{morph_path}`"
                    )
                    errors += [BluepySnapValidationError.fatal(msg)]
                elif len(missing):
                    errors += [
                        BluepySnapValidationError.fatal(f"Missing `{miss}` from container")
                        for miss in missing
                    ]
            else:
                errors += _check_files(
                    f"morphology: {group_name}[{group.file.filename}]",
                    (
                        Path(morph_path, m + "." + extension)
                        for m in group_df["morphology"].unique()
                    ),
                )

    if "biophysical_neuron_models_dir" in population:
        # The directory must be declared, but its existence is only checked for electrical models.
        if "model_template" not in ignore_node_properties:
            errors += _check_components_dir("biophysical_neuron_models_dir", population)

            bio_path = Path(population["biophysical_neuron_models_dir"])
            L.debug("Checking neuron model files: %s", bio_path)
            errors += _check_files(
                f"model_template: {group_name}[{group.file.filename}]",
                (
                    bio_path / _get_model_template_file(m)
                    for m in group_df.get("model_template", pd.Series(dtype="object")).unique()
                ),
            )
    else:
        errors.append(
            BluepySnapValidationError.fatal(
                f"'biophysical_neuron_models_dir' not defined for population '{population_name}'"
            )
        )
    return errors


def _check_point_nodes_group(
    group_df: pd.DataFrame,
    group: h5py.Group,
    population: dict[str, Any],
    population_name: str,
    ignore_node_properties: Iterable[str],
) -> ValidationErrors:
    """Checks point neuron (NEST, Brian2) nodes group for errors.

    Args:
        group_df: nodes group as a dataframe
        group: nodes group in nodes .h5 file
        population: a merged dictionary (current population and 'components' in config)
        population_name: name of the population
        ignore_node_properties: Node properties to ignore when validating. Ignoring
            'model_template' also skips the 'point_neuron_models_dir' existence check.

    Returns:
        List of errors, empty if no errors
    """
    L.debug("Check point neuron nodes group")

    if "point_neuron_models_dir" not in population:
        return [
            BluepySnapValidationError.fatal(
                f"'point_neuron_models_dir' not defined for population '{population_name}'"
            )
        ]

    errors = []
    # The directory must be declared, but its existence is only checked for model templates.
    if "model_template" not in ignore_node_properties:
        errors += _check_components_dir("point_neuron_models_dir", population)

        models_path = Path(population["point_neuron_models_dir"])
        L.debug("Checking point neuron model files: %s", models_path)
        errors += _check_files(
            f"model_template: {_get_group_name(group, parents=1)}[{group.file.filename}]",
            (
                models_path / _get_point_model_template_file(m)
                for m in group_df.get("model_template", pd.Series(dtype="object")).unique()
            ),
        )
    return errors


def _check_nodes_group(
    group_df: pd.DataFrame,
    group: h5py.Group,
    population: dict[str, Any],
    population_name: str,
    ignore_node_properties: Iterable[str],
) -> ValidationErrors:
    """Validates nodes group in nodes population.

    Args:
        group_df: nodes group in nodes .h5 file
        group: nodes group in nodes .h5 file
        population: the node population config merged with the components config
        population_name: the name of the population
        ignore_node_properties: Node properties to ignore when validating

    Returns:
        List of errors, empty if no errors
    """
    L.debug("Check nodes group: %s", group.name)

    errors = []
    if "model_type" in group_df and group_df["model_type"][0] != population["type"]:
        errors.append(
            BluepySnapValidationError.fatal(
                f"Population '{population_name}' type mismatch: "
                f"'{group_df['model_type'][0]}' (nodes_file), "
                f"'{population['type']}' (config)"
            )
        )

    if population["type"] == "biophysical":
        return errors + _check_bio_nodes_group(
            group_df, group, population, population_name, ignore_node_properties
        )

    if population["type"] in POINT_NEURON_TYPES:
        return errors + _check_point_nodes_group(
            group_df, group, population, population_name, ignore_node_properties
        )

    return errors


def validate_node_population(
    nodes_file: str | os.PathLike[str],
    population_dict: dict[str, Any],
    name: str,
    ignore_node_properties: Iterable[str],
) -> ValidationErrors:
    """Validates nodes population.

    Args:
        nodes_file: path to the nodes file (.h5)
        population_dict: the node population config merged with the components config
        name: population name
        ignore_node_properties: Node properties to ignore when validating

    Returns:
        List of errors, empty if no errors
    """
    with h5py.File(nodes_file, "r") as h5f:
        if "nodes" not in h5f or len(h5f["nodes"]) == 0:
            return []

        # special case in which there are populations but not the one expected
        if name not in h5f["nodes"]:
            return [
                BluepySnapValidationError.fatal(f"population '{name}' not found in {nodes_file}")
            ]

        population = h5f[f"nodes/{name}"]

        if "0" in population and "node_type_id" in population:
            group = population["0"]
            errors = _check_library(group)
            group_df = _nodes_group_to_dataframe(group, population)
            if len(group_df) > 0:
                errors += _check_nodes_group(
                    group_df, group, population_dict, name, ignore_node_properties
                )
            return errors

    return []


def _get_node_ids(nodes_h5: h5py.File, population_name: str) -> npt.NDArray[Any]:
    """Gets node ids of node population.

    Args:
        nodes_h5: nodes file h5 instance
        population_name: node population name

    Returns:
        Numpy array of node ids, empty if couldn't find any
    """
    if f"nodes/{population_name}" in nodes_h5:
        node_population = nodes_h5["nodes"][population_name]
        if "node_id" in node_population:
            return node_population["node_id"][:]
        elif "0" in node_population:
            for attr in node_population["0"].values():
                if isinstance(attr, h5py.Dataset):
                    return np.arange(len(attr))

    return np.empty(0)


def _check_edges_node_ids(
    nodes_ds: h5py.Dataset, nodes: Iterable[dict[str, Any]]
) -> ValidationErrors:
    """Checks that nodes ids in edges can be resolved to nodes ids in nodes populations.

    Args:
        nodes_ds: nodes dataset in edges population
        nodes: "nodes" part of the resolved bluepysnap config

    Returns:
        List of errors, empty if no errors
    """
    L.debug("Check edges node ids: %s", nodes_ds.name)

    if "node_population" not in nodes_ds.attrs:
        return []

    node_population_name = nodes_ds.attrs["node_population"]

    nodes_dict = _find_nodes_population(node_population_name, nodes)
    if not nodes_dict:
        return [BluepySnapValidationError.fatal(f'No node population for "{nodes_ds.name}"')]

    if "nodes_file" not in nodes_dict or not Path(nodes_dict["nodes_file"]).is_file():
        return []

    errors = []
    with h5py.File(nodes_dict["nodes_file"], "r") as h5f:
        node_ids = _get_node_ids(h5f, node_population_name)
        if node_ids.size > 0:
            missing_ids = sorted(set(nodes_ds[:]) - set(node_ids))
            if missing_ids:
                with _np_printoptions():
                    errors.append(
                        BluepySnapValidationError.fatal(
                            f"{nodes_ds.name} misses node ids in its node population: {missing_ids}"
                        )
                    )
        elif f"nodes/{node_population_name}" in h5f:
            errors.append(
                BluepySnapValidationError.fatal(
                    f"{nodes_ds.name} does not have node ids in its node population"
                )
            )

    return errors


def _check_edges_indices(population: h5py.Group) -> ValidationErrors:
    """Check edges population indices.

    Args:
        population: edges population

    Returns:
        List of errors, empty if no errors
    """
    L.debug("Check edges indices: %s", population.name)

    def _check(indices: h5py.Group, nodes_ds: h5py.Dataset) -> None:
        """The main indices check.

        It iterates over edge indices and verifies that each has its
        nodes in place in nodes populations
        """
        nodes_ranges = indices["node_id_to_ranges"]
        node_to_edges_ranges = indices["range_to_edge_id"]
        for node_id, nodes_range in enumerate(nodes_ranges[:]):
            if 0 <= nodes_range[0] < nodes_range[1]:
                edges_range = node_to_edges_ranges[nodes_range[0] : nodes_range[1]][0]
                edge_node_ids = list(set(nodes_ds[edges_range[0] : edges_range[1]]))
                if len(edge_node_ids) > 1 or edge_node_ids[0] != node_id:
                    with _np_printoptions():
                        errors.append(
                            BluepySnapValidationError.fatal(
                                f"Population {population.file.filename} edges {edge_node_ids} have "
                                f"node ids {edges_range} instead of single id {node_id}"
                            )
                        )

    errors = []
    indices = population["indices"]
    source_to_target = indices["source_to_target"] if "source_to_target" in indices else None
    target_to_source = indices["target_to_source"] if "target_to_source" in indices else None

    # These are "optional" (not mentioned in our spec) but better to at least give a warning
    if not source_to_target:
        errors.append(
            BluepySnapValidationError.warning(
                f'No "source_to_target" in {population.file.filename}'
            )
        )

    if not target_to_source:
        errors.append(
            BluepySnapValidationError.warning(
                f'No "target_to_source" in {population.file.filename}'
            )
        )

    if target_to_source and source_to_target:
        if "source_node_id" in population:
            _check(source_to_target, population["source_node_id"])
        if "target_node_id" in population:
            _check(target_to_source, population["target_node_id"])

    return errors


def _check_edge_population_data(
    population: h5py.Group, nodes: Iterable[dict[str, Any]]
) -> ValidationErrors:
    """Check edges population data.

    Args:
        population: edges population
        nodes: "nodes" part of the resolved bluepysnap config

    Returns:
        List of errors, empty if no errors
    """
    L.debug("Check edges population data")

    errors = []

    if "source_node_id" in population:
        errors += _check_edges_node_ids(population["source_node_id"], nodes)

    if "target_node_id" in population:
        errors += _check_edges_node_ids(population["target_node_id"], nodes)

    if "indices" in population:
        errors += _check_edges_indices(population)
    else:  # "optional" (not mentioned in our spec) but better to at least give a warning
        errors.append(
            BluepySnapValidationError.warning(f'No "indices" in {population.file.filename}')
        )

    return errors


def validate_edge_population(
    edges_file: str | os.PathLike[str], name: str, nodes: Iterable[dict[str, Any]]
) -> ValidationErrors:
    """Validate an edge population.

    Args:
        edges_file: path to the edges file
        name: name of the population
        nodes: "nodes" listing of the config

    Returns:
        List of errors, empty if no errors
    """
    with h5py.File(edges_file, "r") as h5f:
        if "edges" not in h5f or len(h5f["edges"]) == 0:
            return []

        # special case in which there are populations but not the one expected
        if name not in h5f["edges"]:
            return [
                BluepySnapValidationError.fatal(f"population '{name}' not found in {edges_file}")
            ]

        population = h5f[f"edges/{name}"]

        if "0" in population:
            return _check_edge_population_data(population, nodes)

    return []


def validate_edges_dict(
    edges_dict: dict[str, Any],
    nodes: Iterable[dict[str, Any]],
    skip_slow: bool,
    ignore_datatype_errors: bool,
    ignore_edge_properties: Iterable[str],
) -> ValidationErrors:
    """Validate an item in the "edges" list.

    Args:
        edges_dict: edges population, represented by an item of "edges" in ``config``
        nodes: "nodes" part of the resolved bluepysnap config
        skip_slow: skip slow tests
        ignore_datatype_errors: Don't check if datatypes are correct
        ignore_edge_properties: Edge properties to ignore when validating

    Returns:
        List of errors, empty if no errors
    """
    errors = []

    def _is_source_node_virtual(
        edges_dict: dict[str, Any], edge_population: str, nodes: Iterable[dict[str, Any]]
    ) -> bool:
        """Check if source node is virtual.

        The required attributes are different for edges with virtual source nodes.
        """
        with h5py.File(edges_dict["edges_file"], "r") as h5:
            source = h5.get(f"edges/{edge_population}/source_node_id")
            source_population = source.attrs.get("node_population") if source else None

        if source_population:
            nodes_dict = _find_nodes_population(source_population, nodes)
            if nodes_dict is not None:
                return nodes_dict["populations"][source_population].get("type") == "virtual"

        return False

    for name, population in edges_dict.get("populations", {}).items():
        pop_type = population.get("type", DEFAULT_EDGE_TYPE)
        edges_file = edges_dict["edges_file"]

        if Path(edges_file).is_file():
            virtual = False
            if pop_type == "chemical":
                virtual = _is_source_node_virtual(edges_dict, name, nodes)
            errors += schemas.validate_edges_schema(
                edges_file, pop_type, virtual, ignore_datatype_errors, ignore_edge_properties
            )
            if not skip_slow:
                errors += validate_edge_population(edges_file, name, nodes)
        else:
            errors.append(BluepySnapValidationError.fatal(f'Invalid "edges_file": {edges_file}'))

    return errors


def validate_nodes_dict(
    nodes_dict: dict[str, Any],
    components: dict[str, Any],
    ignore_datatype_errors: bool,
    ignore_node_properties: Iterable[str],
) -> ValidationErrors:
    """Validate an item in the "nodes" list.

    Args:
        nodes_dict: nodes population, represented by an item of "nodes" in ``config``
        components: "components" part of the ``config``
        ignore_datatype_errors: Don't check if datatypes are correct
        ignore_node_properties: Node properties to ignore when validating

    Returns:
        List of errors, empty if no errors
    """
    errors = []
    for pop_name, pop_dict in nodes_dict.get("populations", {}).items():
        population = {**components, **pop_dict}
        population["type"] = population.get("type", DEFAULT_NODE_TYPE)
        nodes_file = nodes_dict["nodes_file"]

        if Path(nodes_file).is_file():
            errors += schemas.validate_nodes_schema(
                nodes_file,
                population["type"],
                ignore_datatype_errors,
                population_name=pop_name,
                ignore_node_properties=ignore_node_properties,
            )
            errors += validate_node_population(
                nodes_file, population, pop_name, ignore_node_properties
            )
        else:
            errors.append(BluepySnapValidationError.fatal(f'Invalid "nodes_file": {nodes_file}'))

    return errors


def validate_networks(
    config: dict[str, Any],
    skip_slow: bool,
    ignore_datatype_errors: bool,
    ignore_edge_properties: Iterable[str],
    ignore_node_properties: Iterable[str],
) -> ValidationErrors:
    """Validate "networks" part of the config.

    Acts as a starting point of validation.
    """
    errors = []
    errors += _check_duplicate_populations(config["networks"], "nodes")
    errors += _check_duplicate_populations(config["networks"], "edges")

    components = config.get("components", {})
    nodes = config["networks"].get("nodes", [])

    for nodes_dict in nodes:
        if "nodes_file" in nodes_dict:
            errors += validate_nodes_dict(
                nodes_dict, components, ignore_datatype_errors, ignore_node_properties
            )
    for edges_dict in config["networks"].get("edges", []):
        if "edges_file" in edges_dict:
            errors += validate_edges_dict(
                edges_dict,
                nodes,
                skip_slow,
                ignore_datatype_errors,
                ignore_edge_properties,
            )

    return errors


def validate(
    config_file: str | os.PathLike[str],
    skip_slow: bool,
    only_errors: bool = False,
    print_errors: bool = True,
    ignore_datatype_errors: bool = False,
    ignore_edge_properties: Iterable[str] = (),
    ignore_node_properties: Iterable[str] = (),
) -> set[BluepySnapValidationError]:
    """Validates Sonata circuit.

    Args:
        config_file: path to Sonata circuit config file official checks.
        skip_slow: skip slow tests
        only_errors: only return/print fatal errors
        print_errors: print errors
        ignore_datatype_errors: Don't check if datatypes are correct
        ignore_edge_properties: Edge properties to ignore when validating
        ignore_node_properties: Node properties to ignore when validating. Ignoring
            'model_template' also skips the 'biophysical_neuron_models_dir' and
            'point_neuron_models_dir' existence checks.

    Returns:
        set of errors, empty if no errors
    """
    config = Parser.parse(load_json(config_file), str(Path(config_file).parent))
    errors = schemas.validate_circuit_schema(config_file, config, ignore_datatype_errors)

    if "networks" in config:
        errors += validate_networks(
            config,
            skip_slow,
            ignore_datatype_errors,
            ignore_edge_properties,
            ignore_node_properties,
        )

    if _check_partial_circuit_config(config):
        message = (
            "The Circuit config is partial. Validity cannot be established "
            "for partial configs as it depends on the intended use. "
        )
        L.warning(message)
        errors.append(BluepySnapValidationError.warning(message))
    if only_errors:
        errors = [e for e in errors if e.level == BluepySnapValidationError.FATAL]

    if print_errors:
        print_validation_errors(errors)

    return set(errors)
