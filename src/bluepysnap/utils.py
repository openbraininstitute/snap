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

"""Miscellaneous utilities."""

import json
import os
import warnings
from collections.abc import Collection, Iterable, Sequence
from typing import TYPE_CHECKING, Any, NoReturn, TypeAlias

import click
import numpy as np
import numpy.typing as npt

from bluepysnap.circuit_ids_types import IDS_DTYPE, CircuitEdgeId, CircuitNodeId
from bluepysnap.exceptions import (
    BluepySnapDeprecationError,
    BluepySnapDeprecationWarning,
    BluepySnapError,
    BluepySnapValidationError,
)
from bluepysnap.sonata_constants import DYNAMICS_PREFIX

if TYPE_CHECKING:
    import pandas as pd

# 1D sequence of floats, as passed by NodePopulation.orientations
_FloatArray: TypeAlias = "Sequence[float] | npt.NDArray[np.floating] | pd.Series"


class Deprecate:
    """Class for the deprecations in BluepySnap."""

    @staticmethod
    def fail(msg: str = "") -> NoReturn:
        """Raise a deprecation exception."""
        raise BluepySnapDeprecationError(msg)

    @staticmethod
    def warn(msg: str = "") -> None:
        """Issue a deprecation warning."""
        warnings.warn(msg, BluepySnapDeprecationWarning, stacklevel=2)


def load_json(filepath: str | os.PathLike[str]) -> Any:
    """Load JSON from file."""
    with open(filepath, encoding="utf-8") as f:
        return json.load(f)


def is_node_id(node_id: object) -> bool:
    """Check if node_id can be a valid node id.

    Returns:
        True if node_id is an int, np.integer or CircuitNodeId. False for anything else.
    """
    return isinstance(node_id, (int, np.integer, CircuitNodeId))


def is_iterable(v: object) -> bool:
    """Check if `v` is any iterable (strings are considered scalar and CircuitNode/EdgeId also)."""
    return isinstance(v, Iterable) and not isinstance(v, (str, CircuitNodeId, CircuitEdgeId))


def ensure_list(v: Any) -> list[Any]:
    """Convert iterable / wrap scalar into list (strings are considered scalar)."""
    if is_iterable(v):
        return list(v)
    else:
        return [v]


def ensure_ids(a: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """Convert a numpy array dtype into IDS_DTYPE.

    This function is here due to the https://github.com/numpy/numpy/issues/15084 numpy issue.
    It is quite unsafe to the use uint64 for the ids due to this problem where :
    numpy.uint64 + int --> float64
    numpy.uint64 += int --> float64

    This function needs to be used everywhere node_ids or edge_ids are returned.
    """
    return np.asarray(a, IDS_DTYPE)


def add_dynamic_prefix(properties: Iterable[str]) -> list[str]:
    """Add the dynamic prefix to a list of properties."""
    return [DYNAMICS_PREFIX + name for name in list(properties)]


def euler2mat(az: _FloatArray, ay: _FloatArray, ax: _FloatArray) -> list[npt.NDArray[np.float64]]:
    """Build 3x3 rotation matrices from az, ay, ax rotation angles (in that order).

    Args:
        az: rotation angles around Z (N angles; radians)
        ay: rotation angles around Y (N angles; radians)
        ax: rotation angles around X (N angles; radians)

    Returns:
        List with Nx3x3 rotation matrices corresponding to each of N angle triplets.

    See Also:
        https://en.wikipedia.org/wiki/Euler_angles#Rotation_matrix (R = X1 * Y2 * Z3)
    """
    if len(az) != len(ay) or len(az) != len(ax):
        raise BluepySnapError("All angles must have the same length.")
    # np.cos returns Any for a pd.Series, then np.array of Any is inferred as an array of bool
    az, ay, ax = (np.asarray(a, dtype=np.float64) for a in (az, ay, ax))
    c1, s1 = np.cos(ax), np.sin(ax)
    c2, s2 = np.cos(ay), np.sin(ay)
    c3, s3 = np.cos(az), np.sin(az)

    mm = np.array(
        [
            [c2 * c3, -c2 * s3, s2],
            [c1 * s3 + c3 * s1 * s2, c1 * c3 - s1 * s2 * s3, -c2 * s1],
            [s1 * s3 - c1 * c3 * s2, c3 * s1 + c1 * s2 * s3, c1 * c2],
        ]
    )

    return [mm[..., i] for i in range(len(az))]


def quaternion2mat(
    aqw: _FloatArray, aqx: _FloatArray, aqy: _FloatArray, aqz: _FloatArray
) -> list[npt.NDArray[np.float64]]:
    """Build 3x3 rotation matrices from quaternions.

    Args:
        aqw: w component of quaternions (N floats)
        aqx: x component of quaternions (N floats)
        aqy: y component of quaternions (N floats)
        aqz: z component of quaternions (N floats)

    Returns:
        List with Nx3x3 rotation matrices corresponding to each of N quaternions.

    See Also:
        https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation
    """

    def normalize_quaternions(qs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Normalize a bunch of quaternions along axis==1.

        Args:
            qs: quaternions (Nx4 array)

        Returns:
           numpy array of normalized quaternions
        """
        return qs / np.sqrt(np.einsum("...i,...i", qs, qs)).reshape(-1, 1)

    aq = np.dstack([np.asarray(aqw), np.asarray(aqx), np.asarray(aqy), np.asarray(aqz)])[0]
    aq = normalize_quaternions(aq)

    w = aq[:, 0]
    x = aq[:, 1]
    y = aq[:, 2]
    z = aq[:, 3]

    mm = np.array(
        [
            [w * w + x * x - y * y - z * z, 2 * x * y - 2 * w * z, 2 * w * y + 2 * x * z],
            [2 * w * z + 2 * x * y, w * w - x * x + y * y - z * z, 2 * y * z - 2 * w * x],
            [2 * x * z - 2 * w * y, 2 * w * x + 2 * y * z, w * w - x * x - y * y + z * z],
        ]
    )

    return [mm[..., i] for i in range(len(aq))]


def print_validation_errors(errors: Collection[BluepySnapValidationError]) -> None:
    """Some fancy errors printing."""
    colors = {
        BluepySnapValidationError.WARNING: "yellow",
        BluepySnapValidationError.FATAL: "red",
        BluepySnapValidationError.INFO: "green",
    }

    if not errors:
        print(click.style("No Error: Success.", fg=colors[BluepySnapValidationError.INFO]))

    for error in errors:
        print(click.style(error.level + ": ", fg=colors[error.level]) + str(error))
