import asyncio
import math

import numpy as np

from map.cartographer.occupancy import INITIAL_PROBABILITY, OccupancyGrid
from map.room import Room
from realityapi_pb2 import Transform2, Vector2
from common.transform2 import compose_transform2

class Submap:
    def __init__(self, initial_pose: Transform2):
        # Copy the pose so changes to the caller's message cannot change it.
        self.initial_pose = Transform2()
        self.initial_pose.CopyFrom(initial_pose)

        # A separate grid for this submap; no file is loaded or saved.
        self.occupancy = OccupancyGrid()

        self.scan_count = 0
        self.finished = False

        # Filled after the submap is finished and precomputation succeeds.
        self.max_grids: list[np.ndarray] | None = None
        self.grid_origin: tuple[int, int] | None = None

        # define lidar_offset for turtlebot, can be changed for other devices
        self.lidar_offset = Transform2(
            position=Vector2(x=-0.040, y=0.0),
            rotation=math.pi / 2,
        )

    def add_scan(self, corrected_pose: Transform2, server_points: np.ndarray) -> None:
        """Insert one corrected scan into the occupancy grid."""
        if self.finished:
            raise RuntimeError("Cannot add a scan to a finished submap")

        points = np.asarray(server_points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
            raise ValueError("server_points must have shape (N, 2), with N > 0")
        if not np.isfinite(points).all():
            raise ValueError("server_points must contain finite values")

        lidar_origin = compose_transform2(corrected_pose, self.lidar_offset)
        self.occupancy.update(lidar_origin, points)

        self.scan_count += 1

    async def finish(self, levels: int) -> None:
        """Stop accepting scans and build the max grids in a worker thread."""
        if self.finished:
            raise RuntimeError("Submap is already finished")
        if levels < 1:
            raise ValueError("levels must be at least 1")
        if not self.occupancy.cells:
            raise ValueError("Cannot finish a submap with no observed cells")

        self.finished = True

        # The submap is finished, so its cells must not change in the worker.
        self.grid_origin, self.max_grids = await asyncio.to_thread(
            _prepare_grids, self.occupancy.cells, levels
        )


def _prepare_grids(cells, levels: int) -> tuple[tuple[int, int], list[np.ndarray]]:
    """Convert sparse cells to a dense grid, then build its max grids."""
    indices = np.array(list(cells), dtype=int)
    low = indices.min(axis=0)
    high = indices.max(axis=0)
    grid = np.full(tuple(high - low + 1), INITIAL_PROBABILITY, dtype=float)
    for (x, z), cell in cells.items():
        grid[x - low[0], z - low[1]] = cell.p_occupied
    origin = (int(low[0]), int(low[1]))
    return origin, _build_max_grids(grid, levels)

def _build_max_grids(grid: np.ndarray, levels: int) -> list[np.ndarray]:
    """Build a max-value grid for each branch-and-bound level."""
    grids = [grid]

    for level in range(1, levels):
        previous = grids[-1]
        shift = 2 ** (level - 1)

        # Unknown cells beyond the grid use the occupancy prior.
        padded = np.pad(
            previous,
            ((0, shift), (0, shift)),
            constant_values=INITIAL_PROBABILITY,
        )
        rows, columns = previous.shape

        grids.append(
            np.maximum.reduce([
                padded[:rows, :columns],
                padded[shift:shift + rows, :columns],
                padded[:rows, shift:shift + columns],
                padded[shift:shift + rows, shift:shift + columns],
            ])
        )

    return grids