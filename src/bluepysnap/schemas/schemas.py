"""Functions for schema based validation of circuit files."""

import os
from collections.abc import Iterable, Mapping
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

import h5py
import jsonschema
import numpy as np
import yaml
from referencing import Registry, Resource

from bluepysnap.exceptions import BluepySnapValidationError

DEFINITIONS = "definitions"


def _load_schema_file(*args: str) -> dict[str, Any]:
    """Load one of the predefined YAML schema files."""
    filename = str(Path(*args).with_suffix(".yaml"))
    filepath = files("bluepysnap.schemas") / filename
    if not filepath.is_file():
        raise FileNotFoundError(f"Schema file {filepath} not found")
    return yaml.safe_load(filepath.read_text())


def _parse_path(path: Iterable[str | int], join_str: str) -> str:
    error_path: list[str] = []

    for item in path:
        # show list index in the [0] format
        if isinstance(item, int):
            error_path[-1] += f"[{item}]"
        else:
            error_path.append(item)

    return join_str.join(error_path)


def _wrap_errors(
    filepath: str | os.PathLike[str],
    schema_errors: Iterable[jsonschema.ValidationError],
    join_str: str,
    ignore_datatype_errors: bool,
) -> list[BluepySnapValidationError]:
    """Handles parsing of schema errors into more meaningful messages.

    Also wraps all the warngings and errors to single Error instances.

    join_str allows showing circuit config paths as:
        path.to.the.error[1].cause
    and h5 dataset paths as:
        path/to/the/error/cause
    """
    # NOTE: would probably make more sense to have different parser for circuit,
    # as datatype and attributes only exists in the case of h5 files.

    warnings = []
    errors = []

    for e in schema_errors:
        # the schemas used here are dicts, while jsonschema also allows booleans
        schema = cast(Mapping[str, Any], e.schema)
        if not e.path:
            errors.append(e.message)
        elif e.path[-1] == "datatype":
            if not ignore_datatype_errors:
                path = _parse_path(list(e.path)[:-1], join_str)
                warnings.append(f"incorrect datatype '{e.instance}' for '{path}': {e.message}")
        else:
            if e.schema_path[-1] in schema.get("messages", {}):
                path = _parse_path(e.path, join_str)
                message = schema["messages"][e.schema_path[-1]]
                message = f"{path}: {message}"
            elif e.schema_path[-1] in ("maxProperties", "minProperties"):
                path = _parse_path(e.path, join_str)
                many_or_few = "many" if e.schema_path[-1] == "maxProperties" else "few"
                message = f"{path}: too {many_or_few} properties"
            elif e.path[-1] == "attributes":
                # Add special message in case of attribute missing
                path = _parse_path(list(e.path)[:-1], join_str)
                attributes = schema["required"]
                message = f"{path}: missing required attribute(s) {attributes}"
            elif "attributes" in schema.get("required", []):
                path = _parse_path(e.path, join_str)
                attributes = schema["properties"]["attributes"]["required"]
                message = f"{path}: missing required attribute(s) {attributes}"
            else:
                path = _parse_path(e.path, join_str)
                message = f"{path}: {e.message}"
            if message not in errors:
                errors.append(message)

    ret_errors = []

    if len(warnings) > 0:
        message = f"{filepath}:\n\t" + "\n\t".join(warnings)
        ret_errors.append(BluepySnapValidationError.warning(message))
    if len(errors) > 0:
        message = f"{filepath}:\n\t" + "\n\t".join(errors)
        ret_errors.append(BluepySnapValidationError.fatal(message))

    return ret_errors


def _validate_schema_for_dict(
    schema: dict[str, Any], dict_: dict[str, Any]
) -> Iterable[jsonschema.ValidationError]:
    """Run a schema validation for a dictionary."""
    validator = jsonschema.validators.Draft202012Validator(schema)

    return validator.iter_errors(dict_)


def _parse_schema(object_type: str, sub_type: str | None = None) -> dict[str, Any]:
    """Parses the schema from partial schemas for given object type.

    Args:
        object_type: Type of the object. Accepts "edge", "node", "circuit" and "simulation".
        sub_type: Sub type of object. E.g., "biophysical".

    Returns:
        Schema parsed as a dictionary.
    """
    if object_type == "circuit":
        return _load_schema_file(object_type)
    elif object_type == "simulation":
        schema = _load_schema_file(DEFINITIONS, "simulation_input")
        schema.update(_load_schema_file(object_type))
        return schema
    elif object_type not in ("edge", "node"):
        raise RuntimeError(f"Unknown object type: {object_type}")

    schema = _load_schema_file(DEFINITIONS, "datatypes")
    schema.update(_load_schema_file(DEFINITIONS, object_type))
    # sub_type is always given for edges and nodes
    schema.update(_load_schema_file(object_type, cast(str, sub_type)))

    return schema


def _get_h5_structure_as_dict(h5: h5py.File | h5py.Group) -> dict[str, Any]:
    """Recursively translates h5 file into a dictionary.

    For groups, the subgroups/datasets are translated as a subdictionary.
    Datatype of datasets is resolved and returned as {'datatype': <dtype>}.
    Attributes of either groups or datasets are returned as {'attributes': {<key>: <value>}}.

    Args:
        h5: h5 file or group to translate

    Returns:
        dictionary of the structure
    """
    properties: dict[str, Any] = {}

    def get_dataset_dtype(item: h5py.Dataset) -> str:
        if item.dtype.hasobject:
            return h5py.check_string_dtype(item.dtype).encoding

        return item.dtype.name

    for key, value in h5.items():
        if isinstance(value, h5py.Group):
            properties[key] = _get_h5_structure_as_dict(value)
        else:  # Dataset
            properties[key] = {"datatype": get_dataset_dtype(value)}

        attrs = dict(value.attrs.items())
        if attrs:
            properties[key]["attributes"] = attrs

    # Resolve enumerated properties' types to check their actual data type
    if "@library" in properties:
        for key, value in properties["@library"].items():
            properties[key] = value

    return properties


def validate_simulation_schema(
    path: str | os.PathLike[str], config: dict[str, Any], ignore_datatype_errors: bool
) -> list[BluepySnapValidationError]:
    """Validates a simulation config against a schema.

    Args:
        path: path to the config (for error messages)
        config: resolved bluepysnap config
        ignore_datatype_errors: Don't check if datatypes are correct

    Returns:
        List of errors, empty if no errors
    """
    errors = _validate_schema_for_dict(_parse_schema("simulation"), config)

    return _wrap_errors(path, errors, ".", ignore_datatype_errors)


def validate_circuit_schema(
    path: str | os.PathLike[str], config: dict[str, Any], ignore_datatype_errors: bool
) -> list[BluepySnapValidationError]:
    """Validates a circuit config against a schema.

    Args:
        path: path to the config (for error messages)
        config: resolved bluepysnap config
        ignore_datatype_errors: Don't check if datatypes are correct

    Returns:
        List of errors, empty if no errors
    """
    errors = _validate_schema_for_dict(_parse_schema("circuit"), config)

    return _wrap_errors(path, errors, ".", ignore_datatype_errors)


def validate_nodes_schema(
    path: str | os.PathLike[str],
    nodes_type: str,
    ignore_datatype_errors: bool,
    population_name: str | None = None,
    ignore_node_properties: Iterable[str] = (),
) -> list[BluepySnapValidationError]:
    """Validates a nodes file against a schema.

    Args:
        path: path to the nodes file
        nodes_type: node type (e.g., "biophysical")
        ignore_datatype_errors: Don't check if datatypes are correct
        population_name: if given, validate only this population against ``nodes_type``;
            other populations in the file are left untouched. If ``None``, every population in
            the file is validated against ``nodes_type``.
        ignore_node_properties: Node properties to ignore when validating

    Returns:
        List of errors, empty if no errors
    """
    with h5py.File(path) as h5:
        nodes_h5_dict = _get_h5_structure_as_dict(h5)

    if population_name is not None and "nodes" in nodes_h5_dict:
        populations = nodes_h5_dict["nodes"]
        if population_name in populations:
            nodes_h5_dict = {
                **nodes_h5_dict,
                "nodes": {population_name: populations[population_name]},
            }

    schema = _parse_schema("node", nodes_type)

    node_group = schema["properties"]["nodes"]["patternProperties"][""]["properties"]["0"]
    required = node_group.get("required", [])
    node_group["required"] = list(set(required) - set(ignore_node_properties))

    errors = _validate_schema_for_dict(schema, nodes_h5_dict)

    return _wrap_errors(path, errors, "/", ignore_datatype_errors)


def validate_edges_schema(
    path: str | os.PathLike[str],
    edges_type: str,
    virtual: bool,
    ignore_datatype_errors: bool,
    ignore_edge_properties: Iterable[str],
) -> list[BluepySnapValidationError]:
    """Validates an edges file against a schema.

    Args:
        path: path to the edges file
        edges_type: edge type (e.g., "chemical")
        virtual: whether this is a virtual edge population
        ignore_datatype_errors: Don't check if datatypes are correct
        ignore_edge_properties: Edge properties to ignore when validating

    Returns:
        List of errors, empty if no errors
    """
    if virtual:
        edges_type += "_virtual"

    with h5py.File(path) as h5:
        edges_h5_dict = _get_h5_structure_as_dict(h5)

    schema = _parse_schema("edge", edges_type)

    required = schema["properties"]["edges"]["patternProperties"][""]["properties"]["0"]["required"]
    schema["properties"]["edges"]["patternProperties"][""]["properties"]["0"]["required"] = list(
        set(required) - set(ignore_edge_properties)
    )
    errors = _validate_schema_for_dict(schema, edges_h5_dict)

    return _wrap_errors(path, errors, "/", ignore_datatype_errors)


def _resolve_types(registry: Registry, types: dict[str, Any]) -> dict[str, Any]:
    """Use jsonschema `registry` to resolve the `types` dict."""
    cache: dict[str, Any] = {}

    def _resolve_type(type_: str) -> Any:
        if type_ not in cache:
            resolved = registry.resolver().lookup(type_)
            if const := resolved.contents["properties"]["datatype"].get("const"):
                if hasattr(np, const):
                    cache[type_] = getattr(np, const)
                elif const == "utf-8":
                    cache[type_] = str
            elif enum := resolved.contents["properties"]["datatype"].get("enum"):
                cache[type_] = [_resolve_type(f"#/$typedefs/{v}") for v in enum]

        return cache[type_]

    return {k: _resolve_type(v["$ref"]) for k, v in types.items()}


def _get_jsonschema_registry(schema: dict[str, Any]) -> Registry:
    """Get registry for the given schema."""
    resource = Resource.from_contents(schema)
    registry = Registry().with_resource("", resource)
    return registry


def nodes_schema_types(nodes_type: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Get the datatypes of the attributes for nodes.

    Args:
        nodes_type: node type (e.g., "biophysical")

    Returns:
        two dicts name -> type of column, for the attributes and for the
        dynamics params
    """
    schema = _parse_schema("node", nodes_type)
    registry = _get_jsonschema_registry(schema)

    schema = schema["$node_file_defs"]["nodes_file_root"]["properties"]["nodes"]
    schema = schema["patternProperties"][""]["properties"]["0"]["properties"]
    dynamics_params = schema["dynamics_params"]["properties"]
    del schema["dynamics_params"]
    del schema["@library"]

    return _resolve_types(registry, schema), _resolve_types(registry, dynamics_params)


def edges_schema_types(edges_type: str, virtual: bool) -> dict[str, Any]:
    """Get the datatypes of the attributes for edges.

    Args:
        edges_type: edges type (e.g., "chemical")
        virtual: whether this is a virtual edge population

    Returns:
        name -> type of column
    """
    if virtual:
        edges_type += "_virtual"

    schema = _parse_schema("edge", edges_type)
    registry = _get_jsonschema_registry(schema)

    schema = schema["$edge_file_defs"]["edges_file_root"]["properties"]["edges"]
    schema = schema["patternProperties"][""]["properties"]["0"]["properties"]
    del schema["@library"]
    del schema["synapse_id"]

    return _resolve_types(registry, schema)
