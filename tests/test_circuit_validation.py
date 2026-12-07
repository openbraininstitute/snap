from unittest.mock import Mock, patch

import h5py
import numpy as np
import pytest
from utils import TEST_DATA_DIR, copy_test_data, edit_config

import bluepysnap.circuit_validation as test_module
from bluepysnap.exceptions import BluepySnapValidationError


@patch("bluepysnap.schemas.validate_nodes_schema")
@patch("bluepysnap.schemas.validate_edges_schema")
@patch("bluepysnap.schemas.validate_circuit_schema")
def validate_without_schema(s, *mocks, print_errors=False):
    # reset the mock return value to empty list
    for m in mocks:
        m.return_value = []
    return test_module.validate(s, skip_slow=False, print_errors=print_errors)


def test_error_comparison():
    err = BluepySnapValidationError.warning("hello")
    assert err != "hello"


def test_ok_circuit():
    errors = validate_without_schema(str(TEST_DATA_DIR / "circuit_config.json"))
    assert errors == set()

    with copy_test_data() as (_, config_copy_path):
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["node_types_file"] = None
        errors = validate_without_schema(str(config_copy_path))
        assert errors == set()


@patch("bluepysnap.schemas.validate_nodes_schema", Mock(return_value=[]))
@patch("bluepysnap.schemas.validate_edges_schema", Mock(return_value=[]))
@patch("bluepysnap.schemas.validate_circuit_schema", Mock(return_value=[]))
def test_skip_slow():
    with patch(f"{test_module.__name__}.validate_edge_population") as patched:
        errors = test_module.validate(
            str(TEST_DATA_DIR / "circuit_config.json"), skip_slow=True, print_errors=False
        )
        assert errors == set()
        patched.assert_not_called()


def test_only_errors():
    with patch(f"{test_module.__name__}.validate_networks") as patched:
        patched.return_value = [
            BluepySnapValidationError(BluepySnapValidationError.FATAL, "fatal_error"),
            BluepySnapValidationError(BluepySnapValidationError.WARNING, "a mere warning"),
            BluepySnapValidationError(BluepySnapValidationError.INFO, "utterly useful message"),
        ]

        errors = test_module.validate(
            str(TEST_DATA_DIR / "circuit_config.json"),
            skip_slow=True,
            only_errors=True,
        )
        assert len(errors) == 1
        assert list(errors)[0] == BluepySnapValidationError.fatal("fatal_error")


def test_print_errors(capsys):
    with copy_test_data() as (_, config_copy_path):
        with edit_config(config_copy_path) as config:
            del config["networks"]["nodes"]
        validate_without_schema(str(config_copy_path), print_errors=True)
    assert "No node population for" in capsys.readouterr().out


@pytest.mark.parametrize(
    "to_remove",
    (
        ["networks"],
        ["networks", "nodes", 0, "nodes_file"],
        ["networks", "edges"],
        ["networks", "edges", 0, "edges_file"],
        ["networks", "edges", 0, "populations"],
        ["networks", "edges", 0, "populations", "default"],
    ),
)
def test_missing_data_config_no_error(to_remove):
    with copy_test_data() as (_, config_copy_path):
        with edit_config(config_copy_path) as config:
            c = config
            for key in to_remove[:-1]:
                c = c[key]
            del c[to_remove[-1]]
        errors = validate_without_schema(str(config_copy_path))
        assert errors == set()


@pytest.mark.parametrize(
    "to_remove",
    (
        ["networks", "nodes"],
        ["networks", "nodes", 0, "populations"],
        ["networks", "nodes", 0, "populations", "default"],
    ),
)
def test_missing_data_config_no_population_for_edge(to_remove):
    with copy_test_data() as (_, config_copy_path):
        with edit_config(config_copy_path) as config:
            c = config
            for key in to_remove[:-1]:
                c = c[key]
            del c[to_remove[-1]]
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.fatal(
                'No node population for "/edges/default/source_node_id"',
            ),
            BluepySnapValidationError.fatal(
                'No node population for "/edges/default/target_node_id"',
            ),
            BluepySnapValidationError.fatal(
                'No node population for "/edges/default2/source_node_id"',
            ),
            BluepySnapValidationError.fatal(
                'No node population for "/edges/default2/target_node_id"',
            ),
        }


def test_nodes_population_not_found_in_h5():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        nodes_file = circuit_copy_path / "nodes.h5"
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["populations"]["fake_population"] = {}
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.fatal(
                f"population 'fake_population' not found in {nodes_file}",
            )
        }


def test_edges_population_not_found_in_h5():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        edges_file = circuit_copy_path / "edges.h5"
        with edit_config(config_copy_path) as config:
            config["networks"]["edges"][0]["populations"]["fake_population"] = {}
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.fatal(
                f"population 'fake_population' not found in {edges_file}",
            )
        }


def test_ok_node_population_type():
    with copy_test_data() as (_, config_copy_path):
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["populations"]["default"]["type"] = "biophysical"
        errors = validate_without_schema(str(config_copy_path))
        assert errors == set()


@pytest.mark.parametrize("model_type", ("virtual", "electrical", "fake_type"))
def test_ok_nonbio_type(model_type):
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["populations"]["default"]["type"] = model_type
        nodes_file = circuit_copy_path / "nodes.h5"
        with h5py.File(nodes_file, "r+") as h5f:
            h5f["nodes/default/0/model_type"][:] = model_type
        errors = validate_without_schema(str(config_copy_path))
        assert errors == set()


def test_ok_mixed_model_type_in_single_nodes_file():
    """A single nodes file may contain populations of different model_types (biophysical + virtual).

    Each population must be validated against the schema for its own model_type, so a valid
    biophysical population and a valid virtual population in the same file both pass without
    the required fields of one type being enforced on the other.
    """
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        # Turn 'default2' into a valid virtual population alongside biophysical 'default'
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["populations"]["default2"] = {"type": "virtual"}

        nodes_file = circuit_copy_path / "nodes.h5"
        virtual_only = ["orientation_w", "orientation_x", "orientation_y", "orientation_z"]
        with h5py.File(nodes_file, "r+") as h5f:
            h5f["nodes/default2/0/model_type"][:] = "virtual"
            for r in virtual_only:
                del h5f[f"nodes/default2/0/{r}"]

        errors = test_module.validate(
            str(config_copy_path), skip_slow=False, only_errors=False, print_errors=False
        )
        assert errors == set()


def test_errors_accumulate_across_populations_in_one_block():
    """Errors from every population in a node block must be reported, not just the last one.

    Guards against the schema-validation result overwriting (rather than extending) the error
    list while looping over the populations of a single node block. Uses the real schema
    validation (not the mocked one) so each call returns an independent list.
    """
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        # 'default' (first, biophysical) is made invalid; 'default2' is a valid virtual population.
        # The first population's error must survive even though the second validates cleanly.
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["populations"]["default2"] = {"type": "virtual"}

        nodes_file = circuit_copy_path / "nodes.h5"
        virtual_only = ["orientation_w", "orientation_x", "orientation_y", "orientation_z"]
        with h5py.File(nodes_file, "r+") as h5f:
            # Make 'default' invalid for the biophysical schema
            del h5f["nodes/default/0/orientation_w"]
            # Make 'default2' a valid virtual population
            h5f["nodes/default2/0/model_type"][:] = "virtual"
            for r in virtual_only:
                del h5f[f"nodes/default2/0/{r}"]

        errors = test_module.validate(
            str(config_copy_path), skip_slow=True, only_errors=True, print_errors=False
        )
        messages = "\n".join(str(e) for e in errors)
        assert "'orientation_w' is a required property" in messages
        assert "nodes/default/0" in messages


def test_population_type_mismatch():
    with copy_test_data() as (_, config_copy_path):
        fake_type = "fake_type"
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["populations"]["default"]["type"] = fake_type
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.fatal(
                (
                    "Population 'default' type mismatch: "
                    f"'biophysical' (nodes_file), '{fake_type}' (config)"
                ),
            )
        }


def test_ok_edge_population_type():
    with copy_test_data() as (_, config_copy_path):
        with edit_config(config_copy_path) as config:
            config["networks"]["edges"][0]["populations"]["default"]["type"] = "chemical"
        errors = validate_without_schema(str(config_copy_path))
        assert errors == set()


def test_invalid_edge_population_type():
    with copy_test_data() as (_, config_copy_path):
        fake_type = "fake_type"
        with edit_config(config_copy_path) as config:
            config["networks"]["edges"][0]["populations"]["default"]["type"] = fake_type
        errors = validate_without_schema(str(config_copy_path))
        assert errors == set()


def test_invalid_config_nodes_file():
    with copy_test_data() as (_, config_copy_path):
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["nodes_file"] = "/"
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {BluepySnapValidationError.fatal('Invalid "nodes_file": /')}


def test_invalid_config_edges_file():
    with copy_test_data() as (_, config_copy_path):
        with edit_config(config_copy_path) as config:
            config["networks"]["edges"][0]["edges_file"] = "/"
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {BluepySnapValidationError.fatal('Invalid "edges_file": /')}


@pytest.mark.parametrize(
    "to_remove",
    (
        "nodes",
        "nodes/default/0/mtype",
        "nodes/default/0/morphology",
        "nodes/default/0/model_template",
        "nodes/default/0/model_type",
        "nodes/default/0/dynamics_params",
        "nodes/default/0/layer",
        "nodes/default/0/x",
        "nodes/default/0/y",
        "nodes/default/0/z",
        "nodes/default/0/rotation_angle_xaxis",
        "nodes/default/0/rotation_angle_yaxis",
        "nodes/default/0/rotation_angle_zaxis",
    ),
)
def test_missing_data_nodes_h5_no_error(to_remove):
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        nodes_file = circuit_copy_path / "nodes.h5"
        with h5py.File(nodes_file, "r+") as h5f:
            del h5f[to_remove]
        errors = validate_without_schema(str(config_copy_path))
        assert errors == set()


def test_ok_node_ids_dataset():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        nodes_file = circuit_copy_path / "nodes.h5"
        with h5py.File(nodes_file, "r+") as h5f:
            h5f["nodes/default/node_id"] = list(range(len(h5f["nodes/default/node_type_id"])))
        errors = validate_without_schema(str(config_copy_path))
        assert errors == set()


def test_ok_bio_model_type_in_library():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        nodes_file = circuit_copy_path / "nodes.h5"
        with h5py.File(nodes_file, "r+") as h5f:
            data = h5f["nodes/default/0/model_type"][:]
            del h5f["nodes/default/0/model_type"]
            h5f.create_dataset("nodes/default/0/model_type", data=np.zeros_like(data, dtype=int))
            h5f.create_dataset(
                "nodes/default/0/@library/model_type",
                data=np.array(
                    [
                        "biophysical",
                    ],
                    dtype=h5py.string_dtype(),
                ),
            )
        errors = validate_without_schema(str(config_copy_path))
        assert errors == set()


def _make_structural_biophysical_circuit(circuit_copy_path, config_copy_path):
    """Make a biophysical circuit with no electrical cell models and a missing models directory."""
    with edit_config(config_copy_path) as config:
        config["components"]["biophysical_neuron_models_dir"] = "nonexistent_hoc_dir"

    nodes_file = circuit_copy_path / "nodes.h5"
    with h5py.File(nodes_file, "r+") as h5f:
        for pop in ("default", "default2"):
            for prop in ("model_template", "dynamics_params"):
                del h5f[f"nodes/{pop}/0/{prop}"]


def test_ignore_node_properties_structural_circuit_ok():
    """Ignoring the electrical node properties lets a structural circuit validate."""
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        _make_structural_biophysical_circuit(circuit_copy_path, config_copy_path)

        errors = test_module.validate(
            str(config_copy_path),
            skip_slow=True,
            only_errors=True,
            print_errors=False,
            ignore_node_properties=("model_template", "dynamics_params"),
        )
        assert errors == set()


def test_ignore_node_properties_default_is_strict():
    """Without the option, the structural circuit still fails."""
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        _make_structural_biophysical_circuit(circuit_copy_path, config_copy_path)

        errors = test_module.validate(
            str(config_copy_path), skip_slow=True, only_errors=True, print_errors=False
        )
        messages = "\n".join(str(e) for e in errors)
        assert "'model_template' is a required property" in messages
        assert "'dynamics_params' is a required property" in messages
        assert 'Invalid components "biophysical_neuron_models_dir"' in messages


def test_ignore_node_properties_models_dir_must_still_be_declared():
    """'biophysical_neuron_models_dir' must still be declared even when its existence is skipped."""
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        _make_structural_biophysical_circuit(circuit_copy_path, config_copy_path)
        with edit_config(config_copy_path) as config:
            del config["components"]["biophysical_neuron_models_dir"]

        errors = test_module.validate(
            str(config_copy_path),
            skip_slow=True,
            only_errors=True,
            print_errors=False,
            ignore_node_properties=("model_template", "dynamics_params"),
        )
        assert errors == {
            BluepySnapValidationError.fatal(
                "'biophysical_neuron_models_dir' not defined for population 'default'",
            ),
            BluepySnapValidationError.fatal(
                "'biophysical_neuron_models_dir' not defined for population 'default2'",
            ),
        }


def test_no_bio_component_dirs():
    dirs = ["morphologies_dir", "biophysical_neuron_models_dir"]
    with copy_test_data() as (_, config_copy_path):
        with edit_config(config_copy_path) as config:
            for dir_ in dirs:
                del config["components"][dir_]
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.fatal(
                "'biophysical_neuron_models_dir' not defined for population 'default'",
            ),
            BluepySnapValidationError.fatal(
                (
                    "at least one of 'morphologies_dir' or 'alternate_morphologies' "
                    "must to be defined for 'biophysical' population 'default'"
                ),
            ),
            BluepySnapValidationError.fatal(
                "'biophysical_neuron_models_dir' not defined for population 'default2'",
            ),
            BluepySnapValidationError.fatal(
                (
                    "at least one of 'morphologies_dir' or 'alternate_morphologies' "
                    "must to be defined for 'biophysical' population 'default2'"
                ),
            ),
        }


def test_container_bio_alternate_morphology_dir():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        component = "h5v1"
        fake_path = str(circuit_copy_path / "morphologies/container-morphs.h5")
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["populations"]["default"]["alternate_morphologies"] = {
                component: fake_path
            }
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {BluepySnapValidationError.fatal("Missing `morph-C` from container")}


def test_container_bio_nested_morphology_name_ok():
    """A morphology name may be a path into the container (e.g. "morphology/<id>").

    Some containers group morphologies under a subgroup rather than at the top level (e.g. spiny
    morphologies), and the nodes table then stores the morphology name as the full in-container
    path. Such names must resolve against the container instead of being reported as missing.
    """
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        container_path = circuit_copy_path / "morphologies/nested-morphs.h5"
        nodes_file = circuit_copy_path / "nodes.h5"

        with h5py.File(nodes_file, "r+") as h5f:
            names = set(h5f["nodes/default/0/morphology"].asstr()[:])
            # Store each morphology name as a path into the container's "morphology" group
            nested = {name: f"morphology/{name}" for name in names}
            morphology = h5f["nodes/default/0/morphology"]
            morphology[:] = [nested[m] for m in morphology.asstr()[:]]

        # Build a container that nests the morphologies one level down under "morphology/"
        with h5py.File(container_path, "w") as h5f:
            for name in names:
                h5f.create_group(f"morphology/{name}")

        with edit_config(config_copy_path) as config:
            # Only validate against the h5 container (not the swc morphologies_dir), and focus on
            # the single 'default' population.
            del config["components"]["morphologies_dir"]
            del config["networks"]["nodes"][0]["populations"]["default2"]
            config["networks"]["nodes"][0]["populations"]["default"]["alternate_morphologies"] = {
                "h5v1": str(container_path)
            }

        errors = validate_without_schema(str(config_copy_path))
        assert errors == set()


def test_container_bio_nested_morphology_name_missing():
    """A nested morphology name that is absent from the container is still reported missing."""
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        container_path = circuit_copy_path / "morphologies/nested-morphs.h5"
        nodes_file = circuit_copy_path / "nodes.h5"

        with h5py.File(nodes_file, "r+") as h5f:
            names = set(h5f["nodes/default/0/morphology"].asstr()[:])
            nested = {name: f"morphology/{name}" for name in names}
            morphology = h5f["nodes/default/0/morphology"]
            morphology[:] = [nested[m] for m in morphology.asstr()[:]]

        # Build a container with every morphology nested except one, which is left out
        missing_name = sorted(names)[0]
        with h5py.File(container_path, "w") as h5f:
            for name in names - {missing_name}:
                h5f.create_group(f"morphology/{name}")

        with edit_config(config_copy_path) as config:
            # Only validate against the h5 container (not the swc morphologies_dir), and focus on
            # the single 'default' population.
            del config["components"]["morphologies_dir"]
            del config["networks"]["nodes"][0]["populations"]["default2"]
            config["networks"]["nodes"][0]["populations"]["default"]["alternate_morphologies"] = {
                "h5v1": str(container_path)
            }

        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.fatal(f"Missing `morphology/{missing_name}` from container")
        }


@patch("bluepysnap.circuit_validation.MAX_MISSING_FILES_DISPLAY", 0)
def test_container_bio_alternate_morphology_dir_missing_many():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        component = "h5v1"
        fake_path = str(circuit_copy_path / "morphologies/container-morphs.h5")
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["populations"]["default"]["alternate_morphologies"] = {
                component: fake_path
            }
        errors = validate_without_schema(str(config_copy_path))
        msg = f"Missing at least 1 morphologies in the container: `{fake_path}`"
        assert errors == {BluepySnapValidationError.fatal(msg)}


def test_container_non_h5():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        component = "neurolucida-asc"
        fake_path = str(circuit_copy_path / "morphologies/container-morphs.h5")
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["populations"]["default"]["alternate_morphologies"] = {
                component: fake_path
            }
        errors = validate_without_schema(str(config_copy_path))
        msg = f"Morphology path `{fake_path}` is a file, but that is only suported for h5v1"
        assert errors == {BluepySnapValidationError.fatal(msg)}


def test_invalid_bio_alternate_morphology_dir():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        component = "neurolucida-asc"
        fake_path = str(circuit_copy_path / "fake/path")
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["populations"]["default"]["alternate_morphologies"] = {
                component: fake_path
            }
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.fatal(f'Invalid components "{component}": {fake_path}')
        }


@patch("bluepysnap.circuit_validation.MAX_MISSING_FILES_DISPLAY", 1)
def test_no_morph_files():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        nodes_file = circuit_copy_path / "nodes.h5"
        with h5py.File(nodes_file, "r+") as h5f:
            h5f["nodes/default/0/morphology"][0] = "noname"
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.warning(
                f"missing at least 1 files in group morphology: default/0[{nodes_file}]:\n\tnoname.swc\n",
            )
        }


def test_no_alternate_morph_files():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        nodes_file = str(circuit_copy_path / "nodes.h5")
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["populations"]["default"]["alternate_morphologies"] = {
                "neurolucida-asc": config["components"]["morphologies_dir"]
            }
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.warning(
                f"missing at least 1 files in group morphology: default/0[{nodes_file}]:\n\tmorph-A.asc\n",
            )
        }


@patch("bluepysnap.circuit_validation.MAX_MISSING_FILES_DISPLAY", 1)
def test_no_morph_library_files():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        nodes_file = circuit_copy_path / "nodes.h5"
        with h5py.File(nodes_file, "r+") as h5f:
            grp = h5f["nodes/default/0"]
            str_dtype = h5py.special_dtype(vlen=str)
            grp.create_dataset("@library/morphology", shape=(1,), dtype=str_dtype)
            grp["@library/morphology"][:] = "noname"
            shape = grp["morphology"].shape
            del grp["morphology"]
            grp.create_dataset("morphology", shape=shape, fillvalue=0, dtype=int)
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.warning(
                f"missing at least 1 files in group morphology: default/0[{nodes_file}]:\n\tnoname.swc\n",
            )
        }


def test_no_template_files():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        nodes_file = circuit_copy_path / "nodes.h5"
        with h5py.File(nodes_file, "r+") as h5f:
            h5f["nodes/default/0/model_template"][0] = "hoc:noname"
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.warning(
                f"missing at least 1 files in group model_template: default/0[{nodes_file}]:\n\tnoname.hoc\n",
            )
        }


@patch("bluepysnap.circuit_validation.MAX_MISSING_FILES_DISPLAY", 1)
def test_no_template_library_files():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        nodes_file = circuit_copy_path / "nodes.h5"
        with h5py.File(nodes_file, "r+") as h5f:
            grp = h5f["nodes/default/0"]
            str_dtype = h5py.special_dtype(vlen=str)
            grp.create_dataset("@library/model_template", shape=(1,), dtype=str_dtype)
            grp["@library/model_template"][:] = "hoc:noname"
            shape = grp["model_template"].shape
            del grp["model_template"]
            grp.create_dataset("model_template", shape=shape, fillvalue=0, dtype=int)
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.warning(
                f"missing at least 1 files in group model_template: default/0[{nodes_file}]:\n\tnoname.hoc\n",
            )
        }


def _make_point_population(circuit_copy_path, config_copy_path, model_type, model_template):
    """Make 'default' a point neuron population, with its template in 'point_neuron_models'."""
    with edit_config(config_copy_path) as config:
        # a relative path without "./" must resolve against the config's directory
        config["networks"]["nodes"][0]["populations"]["default"] = {
            "type": model_type,
            "point_neuron_models_dir": "point_neuron_models",
        }

    nodes_file = circuit_copy_path / "nodes.h5"
    with h5py.File(nodes_file, "r+") as h5f:
        h5f["nodes/default/0/model_type"][:] = model_type
        h5f["nodes/default/0/model_template"][:] = model_template

    name = model_template.split(":", 1)[-1]
    (circuit_copy_path / "point_neuron_models" / f"{name}.json").write_text("{}")
    return nodes_file


@pytest.mark.parametrize(
    ("model_type", "model_template"),
    (("nest_point", "iaf_psc_alpha"), ("brian2_point", "json:adex")),
)
def test_ok_point_neuron_template_files(model_type, model_template):
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        _make_point_population(circuit_copy_path, config_copy_path, model_type, model_template)
        errors = validate_without_schema(str(config_copy_path))
        assert errors == set()


@pytest.mark.parametrize(
    ("model_type", "model_template", "filename"),
    (
        ("nest_point", "iaf_psc_alpha", "iaf_psc_alpha.json"),
        ("brian2_point", "json:adex", "adex.json"),
    ),
)
def test_no_point_neuron_template_files(model_type, model_template, filename):
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        nodes_file = _make_point_population(
            circuit_copy_path, config_copy_path, model_type, model_template
        )
        (circuit_copy_path / "point_neuron_models" / filename).unlink()
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.warning(
                f"missing at least 1 files in group model_template: default/0[{nodes_file}]:\n\t{filename}\n",
            )
        }


def test_no_point_neuron_models_dir():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        _make_point_population(circuit_copy_path, config_copy_path, "nest_point", "iaf_psc_alpha")
        with edit_config(config_copy_path) as config:
            del config["networks"]["nodes"][0]["populations"]["default"]["point_neuron_models_dir"]
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.fatal(
                "'point_neuron_models_dir' not defined for population 'default'",
            )
        }


def test_point_neuron_models_dir_in_components():
    """'point_neuron_models_dir' may be set once under 'components'."""
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        _make_point_population(circuit_copy_path, config_copy_path, "nest_point", "iaf_psc_alpha")
        with edit_config(config_copy_path) as config:
            population = config["networks"]["nodes"][0]["populations"]["default"]
            config["components"]["point_neuron_models_dir"] = population.pop(
                "point_neuron_models_dir"
            )
        errors = validate_without_schema(str(config_copy_path))
        assert errors == set()


def test_invalid_point_neuron_models_dir():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        nodes_file = _make_point_population(
            circuit_copy_path, config_copy_path, "nest_point", "iaf_psc_alpha"
        )
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["populations"]["default"]["point_neuron_models_dir"] = (
                "nonexistent_dir"
            )
        errors = validate_without_schema(str(config_copy_path))
        models_dir = circuit_copy_path / "nonexistent_dir"
        assert errors == {
            BluepySnapValidationError.fatal(
                f'Invalid components "point_neuron_models_dir": {models_dir}',
            ),
            BluepySnapValidationError.warning(
                f"missing at least 1 files in group model_template: default/0[{nodes_file}]:\n\tiaf_psc_alpha.json\n",
            ),
        }


def test_ignore_node_properties_point_neuron_models_dir_not_checked():
    """Ignoring 'model_template' skips the directory and template checks, not the declaration."""
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        _make_point_population(circuit_copy_path, config_copy_path, "nest_point", "iaf_psc_alpha")
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"][0]["populations"]["default"]["point_neuron_models_dir"] = (
                "nonexistent_dir"
            )
        with (
            patch("bluepysnap.schemas.validate_nodes_schema", Mock(return_value=[])),
            patch("bluepysnap.schemas.validate_edges_schema", Mock(return_value=[])),
            patch("bluepysnap.schemas.validate_circuit_schema", Mock(return_value=[])),
        ):
            errors = test_module.validate(
                str(config_copy_path),
                skip_slow=False,
                print_errors=False,
                ignore_node_properties=("model_template",),
            )
        assert errors == set()


def test_library_without_dataset():
    """An '@library' entry without its dataset is a fatal error, not a crash."""
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        nodes_file = circuit_copy_path / "nodes.h5"
        with h5py.File(nodes_file, "r+") as h5f:
            grp = h5f["nodes/default/0"]
            grp.create_dataset(
                "@library/model_template", data=["hoc:small_bio-A"], dtype=h5py.string_dtype()
            )
            del grp["model_template"]
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.fatal(
                f"'/nodes/default/0/@library/model_template' has no 'model_template' dataset "
                f"in {nodes_file}",
            )
        }


@pytest.mark.parametrize(
    "to_remove",
    (
        "/edges",
        "/edges/default/edge_type_id",
        "/edges/default/source_node_id",
        "/edges/default/target_node_id",
        "/edges/default/0",
        "/edges/default/0/afferent_center_x",
        "/edges/default/0/afferent_center_y",
        "/edges/default/0/afferent_center_z",
        "/edges/default/0/afferent_section_id",
        "/edges/default/0/afferent_section_pos",
        "/edges/default/0/afferent_surface_x",
        "/edges/default/0/afferent_surface_y",
        "/edges/default/0/afferent_surface_z",
        "/edges/default/0/conductance",
        "/edges/default/0/delay",
        "/edges/default/0/dynamics_params",
        "/edges/default/0/dynamics_params/param1",
        "/edges/default/0/efferent_center_x",
        "/edges/default/0/efferent_center_y",
        "/edges/default/0/efferent_center_z",
        "/edges/default/0/efferent_section_id",
        "/edges/default/0/efferent_section_pos",
        "/edges/default/0/efferent_surface_x",
        "/edges/default/0/efferent_surface_y",
        "/edges/default/0/efferent_surface_z",
        "/edges/default/0/syn_weight",
    ),
)
def test_missing_data_edges_h5_no_error(to_remove):
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        edges_file = circuit_copy_path / "edges.h5"
        with h5py.File(edges_file, "r+") as h5f:
            del h5f[to_remove]
        errors = validate_without_schema(str(config_copy_path))
        assert errors == set()


def test_no_edge_indices():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        edges_file = circuit_copy_path / "edges.h5"
        with h5py.File(edges_file, "r+") as h5f:
            del h5f["edges/default/indices"]
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.warning(f'No "indices" in {edges_file}'),
        }


def test_no_edge_source_to_target():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        edges_file = circuit_copy_path / "edges.h5"
        with h5py.File(edges_file, "r+") as h5f:
            del h5f["edges/default/indices/source_to_target"]
            del h5f["edges/default/indices/target_to_source"]
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.warning(f'No "source_to_target" in {edges_file}'),
            BluepySnapValidationError.warning(f'No "target_to_source" in {edges_file}'),
        }


def test_no_edge_all_node_ids():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        nodes_file = circuit_copy_path / "nodes.h5"
        with h5py.File(nodes_file, "r+") as h5f:
            del h5f["nodes/default/0"]
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.fatal(
                "/edges/default/source_node_id does not have node ids in its node population",
            ),
            BluepySnapValidationError.fatal(
                "/edges/default/target_node_id does not have node ids in its node population",
            ),
            BluepySnapValidationError.fatal(
                "/edges/default2/source_node_id does not have node ids in its node population",
            ),
            BluepySnapValidationError.fatal(
                "/edges/default2/target_node_id does not have node ids in its node population",
            ),
        }


def test_invalid_edge_node_ids():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        edges_file = circuit_copy_path / "edges.h5"
        with h5py.File(edges_file, "r+") as h5f:
            h5f["edges/default/source_node_id"][0] = 99999
            h5f["edges/default/target_node_id"][0] = 99999
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.fatal(
                "/edges/default/source_node_id misses node ids in its node population: [99999]",
            ),
            BluepySnapValidationError.fatal(
                "/edges/default/target_node_id misses node ids in its node population: [99999]",
            ),
            BluepySnapValidationError.fatal(
                f"Population {edges_file} edges [99999] have node ids [0 1] instead of single id 2",
            ),
            BluepySnapValidationError.fatal(
                f"Population {edges_file} edges [99999] have node ids [0 1] instead of single id 0",
            ),
        }


def test_explicit_edges_no_node_population_attr():
    with copy_test_data() as (circuit_copy_path, config_copy_path):
        edges_file = circuit_copy_path / "edges.h5"
        with h5py.File(edges_file, "r+") as h5f:
            del h5f["edges/default/source_node_id"].attrs["node_population"]
        errors = validate_without_schema(str(config_copy_path))
        assert errors == set()


def test_no_duplicate_population_names():
    with copy_test_data() as (_, config_copy_path):
        with edit_config(config_copy_path) as config:
            config["networks"]["nodes"].append(config["networks"]["nodes"][0])
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.fatal(
                'Already have population "default" in config for type "nodes"',
            ),
            BluepySnapValidationError.fatal(
                'Already have population "default2" in config for type "nodes"',
            ),
        }


def test_partial_config_warning():
    with copy_test_data() as (_, config_copy_path):
        with edit_config(config_copy_path) as config:
            config["metadata"] = {"status": "partial"}
        errors = validate_without_schema(str(config_copy_path))
        assert errors == {
            BluepySnapValidationError.warning(
                (
                    "The Circuit config is partial. Validity cannot be established "
                    "for partial configs as it depends on the intended use. "
                ),
            ),
        }


def test_validate():
    res = test_module.validate(
        str(TEST_DATA_DIR / "circuit_config.json"), skip_slow=False, print_errors=False
    )
    assert res == set()

    with copy_test_data() as (circuit_copy_path, config_copy_path):
        edges_file = circuit_copy_path / "edges.h5"
        with h5py.File(edges_file, "r+") as h5f:
            del h5f["/edges/default/0/afferent_center_x"]

        res = test_module.validate(config_copy_path, skip_slow=True, print_errors=False)
        assert len(res) == 1

        res = test_module.validate(
            config_copy_path,
            skip_slow=True,
            print_errors=False,
            ignore_edge_properties=["afferent_center_x"],
        )
        assert len(res) == 0
