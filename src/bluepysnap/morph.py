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

"""Morphology access."""

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import morph_tool.transform as transformations
import morphio
import numpy as np

from bluepysnap.exceptions import BluepySnapError
from bluepysnap.morph_constants import EXTENSIONS_MAPPING
from bluepysnap.sonata_constants import Node
from bluepysnap.typing import NodeId
from bluepysnap.utils import is_node_id

if TYPE_CHECKING:
    from bluepysnap.nodes.node_population import NodePopulation


class MorphHelper:
    """Collection of morphology-related methods."""

    def __init__(
        self,
        morph_dir: str | None,
        population: "NodePopulation",
        alternate_morphologies: Mapping[str, str] | None = None,
    ) -> None:
        """Initializes a MorphHelper object from a directory path and a NodePopulation object.

        Args:
            morph_dir: Path to the directory containing the node morphologies.
            population: NodePopulation object used to query the nodes.
            alternate_morphologies: Dictionary containing paths to alternate morphologies.

        Returns:
            A MorphHelper object.
        """
        self._morph_dir = morph_dir or ""
        self._alternate_morphologies = alternate_morphologies or {}
        self._population = population

    def _get_morphology_base(self, extension: str) -> str:
        """Get morphology base path; this will be a directory unless it's a morphology container."""
        if extension == "swc":
            if not self._morph_dir:
                raise BluepySnapError("'morphologies_dir' is not defined in config")
            return self._morph_dir

        alternate_key = EXTENSIONS_MAPPING.get(extension)
        if not alternate_key:
            raise BluepySnapError(f"Unsupported extension: {extension}")

        morph_dir = self._alternate_morphologies.get(alternate_key)
        if not morph_dir:
            raise BluepySnapError(f"'{alternate_key}' is not defined in 'alternate_morphologies'")

        return morph_dir

    def get_morphology_dir(self, extension: str = "swc") -> str:
        """Return morphology directory based on a given extension."""
        morph_dir = self._get_morphology_base(extension)

        if extension == "h5" and Path(morph_dir).is_file():
            raise BluepySnapError(
                f"'{morph_dir}' is a morphology container, so a directory does not exist"
            )

        return morph_dir

    def get_name(self, node_id: NodeId) -> str:
        """Get the morphology name for a `node_id`."""
        if not is_node_id(node_id):
            raise BluepySnapError("node_id must be a int or a CircuitNodeId")

        name = self._population.get(node_id, Node.MORPHOLOGY)
        return name

    def get_filepath(self, node_id: NodeId, extension: str = "swc") -> Path:
        """Return path to SWC morphology file corresponding to `node_id`.

        Args:
            node_id: could be a int or CircuitNodeId.
            extension: expected filetype extension of the morph file.
        """
        name = self.get_name(node_id)

        return Path(self.get_morphology_dir(extension), f"{name}.{extension}")

    def get(
        self, node_id: NodeId, transform: bool = False, extension: str = "swc"
    ) -> morphio.Morphology:
        """Return MorphIO morphology object corresponding to `node_id`.

        Args:
            node_id: could be a single int or a CircuitNodeId.
            transform: If `transform` is True, rotate and translate morphology points
                according to `node_id` position in the circuit.
            extension: expected filetype extension of the morph file.
        """
        collection = morphio.Collection(
            self._get_morphology_base(extension),
            [
                f".{extension}",
            ],
        )
        name = self.get_name(node_id)
        result = collection.load(name, mutable=True)

        if transform:
            T = np.eye(4)
            T[:3, :3] = self._population.orientations(node_id)  # rotations
            T[:3, 3] = self._population.positions(node_id).to_numpy()  # translations
            transformations.transform(result, T)

        return result.as_immutable()
