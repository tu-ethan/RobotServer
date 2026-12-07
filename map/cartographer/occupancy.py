"""Sparse, center-weighted occupancy grid for a local submap.

Coordinates and LiDAR endpoints must share the same 2D frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from map.tunable import TunableParameter
from realityapi_pb2 import Transform2

INITIAL_PROBABILITY = 0.5
FREE_SCAN_PROBABILITY = 0.2
OCCUPIED_SCAN_PROBABILITY = 0.8
LOG_ODDS_BOUNDS = (-3.5, 3.5)
# Stored p is rounded to this many decimals.
PROBABILITY_DECIMALS = 2
# Skip the sigmoid (exp) that refreshes p_occupied until log-odds has moved this
# far since the last refresh. At p=0.5, |dp/dL| peaks at 0.25, so |ΔL| < 0.02
# cannot change a value rounded to 0.01. Measured from the last refresh, not per
# update, so many tiny updates still refresh p once they add up.
LOG_ODDS_P_REFRESH_THRESHOLD = 0.02

CellIndex = tuple[int, int]

def clamp_log_odds(value: float) -> float:
    low, high = LOG_ODDS_BOUNDS
    return max(low, min(high, value))


def log_odds(probability: float) -> float:
    return clamp_log_odds(math.log(probability / (1.0 - probability)))


def probability_from_log_odds(log_odds_value: float) -> float:
    """Convert log-odds to probability, rounded to PROBABILITY_DECIMALS."""
    return round(1.0 / (1.0 + math.exp(-log_odds_value)), PROBABILITY_DECIMALS)


def p_from_log_odds(value: float) -> float:
    return probability_from_log_odds(clamp_log_odds(value))


def center_weight(offset: float, cell_size: float, b: float | None = None) -> float:
    """How strongly a ray feature counts, from cell-center distance.

    1 when the hit or line passes through the cell center; 0 at a cell corner
    (half-diagonal away). ``b`` controls the fade curve; b=1 is linear in the
    normalized offset (default tunable is 0.5).
    """
    if cell_size <= 0.0:
        return 0.0
    if b is None:
        b = OccupancyGrid.CENTER_WEIGHT_B
    # Unit-cell form passes through (0, 1) and (sqrt(0.5), 0); scale offset by
    # cell_size so the zero stays at this cell's half-diagonal.
    t = math.sqrt(2.0) * offset / cell_size
    if t <= 0.0:
        return 1.0
    if t >= 1.0:
        return 0.0
    return (1.0 - t**b) ** (1.0 / b)


def point_to_segment_distance(
    point_x: float,
    point_z: float,
    start_x: float,
    start_z: float,
    end_x: float,
    end_z: float,
) -> float:
    """Shortest distance from a point to a line segment in the XZ plane."""
    delta_x = end_x - start_x
    delta_z = end_z - start_z
    length_sq = delta_x * delta_x + delta_z * delta_z
    if length_sq == 0.0:
        return math.hypot(point_x - start_x, point_z - start_z)
    t = ((point_x - start_x) * delta_x + (point_z - start_z) * delta_z) / length_sq
    t = max(0.0, min(1.0, t))
    closest_x = start_x + t * delta_x
    closest_z = start_z + t * delta_z
    return math.hypot(point_x - closest_x, point_z - closest_z)


FREE_SCAN_ODDS = log_odds(FREE_SCAN_PROBABILITY)
OCCUPIED_SCAN_ODDS = log_odds(OCCUPIED_SCAN_PROBABILITY)


def keep_nearest(offsets: dict[CellIndex, float], cell: CellIndex, offset: float) -> None:
    """Keep the smallest center-offset seen for this cell in the current scan."""
    previous = offsets.get(cell)
    if previous is None or offset < previous:
        offsets[cell] = offset


@dataclass
class GridCell:
    x: int
    z: int
    p_occupied: float = INITIAL_PROBABILITY

    def __post_init__(self) -> None:
        self.p_initial = self.p_occupied
        self.l_initial = log_odds(self.p_initial)
        self.l_occupied = self.l_initial
        # l_occupied when p_occupied was last recomputed (skip-exp optimization only).
        self.l_at_last_p_refresh = self.l_occupied

    def update(self, l_scan: float, weight: float, gamma: float) -> bool:
        """Update log-odds; refresh rounded p only once L has drifted enough since the last refresh.

        weight scales how much of l_scan is applied (1 at cell center, 0 at the edge).
        Returns True when p_occupied changed.
        """
        self.l_occupied = clamp_log_odds(
            self.l_initial
            + weight * (l_scan - self.l_initial)
            + gamma * (self.l_occupied - self.l_initial)
        )
        if abs(self.l_occupied - self.l_at_last_p_refresh) < LOG_ODDS_P_REFRESH_THRESHOLD:
            return False

        new_probability = probability_from_log_odds(self.l_occupied)
        # Move the anchor even if rounded p is unchanged, so drift is measured from here.
        self.l_at_last_p_refresh = self.l_occupied
        if new_probability == self.p_occupied:
            return False
        self.p_occupied = new_probability
        return True

class OccupancyGrid:
    GAMMA = TunableParameter(
        0.95, minimum=0.0, maximum=1.0, step=0.01, label="Occupancy gamma",
    )
    CENTER_WEIGHT_B = TunableParameter(
        0.5, minimum=0.01, maximum=4.0, step=0.01, label="Occupancy center-weight b",
    )

    def __init__(self, cell_size: float = 0.05) -> None:
        """Create an unbounded grid; untouched cells have probability 0.5."""
        if not math.isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be finite and positive")
        self.cell_size = cell_size
        self.cells: dict[CellIndex, GridCell] = {}

    def world_to_cell(self, x: float, z: float) -> CellIndex:
        return (math.floor(x / self.cell_size), math.floor(z / self.cell_size))

    def cell_center(self, cell: CellIndex) -> tuple[float, float]:
        return ((cell[0] + 0.5) * self.cell_size, (cell[1] + 0.5) * self.cell_size)

    @staticmethod
    def cast_ray(start: CellIndex, end: CellIndex) -> list[CellIndex]:
        """Bresenham cells from start to end, including both ends."""
        x, z = start
        end_x, end_z = end
        delta_x = abs(end_x - x)
        delta_z = abs(end_z - z)
        step_x = 1 if x < end_x else -1
        step_z = 1 if z < end_z else -1
        error = delta_x - delta_z

        cells: list[CellIndex] = []
        while True:
            cells.append((x, z))
            if x == end_x and z == end_z:
                break

            doubled_error = 2 * error
            if doubled_error > -delta_z:
                error -= delta_z
                x += step_x
            if doubled_error < delta_x:
                error += delta_x
                z += step_z

        return cells

    def _apply_evidence(
        self,
        offsets: dict[CellIndex, float],
        l_scan: float,
        gamma: float,
    ) -> None:
        """Update cells using center-offset weights for this scan's evidence."""
        for cell, offset in offsets.items():
            weight = center_weight(offset, self.cell_size)
            if weight <= 0.0:
                continue
            if cell not in self.cells:
                self.cells[cell] = GridCell(*cell)
            self.cells[cell].update(l_scan, weight, gamma)

    def update(
        self,
        lidar_pose: Transform2,
        corrected_points: np.ndarray,
    ) -> None:
        """Incorporate server-frame LiDAR hits, an (N, 2) X/Z array, into this submap grid.

        Each hit walks Bresenham to its cell. Free cells store the distance from
        the continuous ray to the cell center; the hit cell stores the distance
        from the hit to the cell center. Across rays the nearest offset wins.
        Occupied overrides free.
        """
        points = np.asarray(corrected_points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("corrected_points must have shape (N, 2)")
        if not np.isfinite(points).all():
            raise ValueError("corrected_points must be finite")
        if not math.isfinite(lidar_pose.position.x) or not math.isfinite(lidar_pose.position.y):
            raise ValueError("lidar pose position must be finite")
        gamma = self.GAMMA
        # Transform2: Vector2.y carries the server's Z.
        robot_x, robot_z = lidar_pose.position.x, lidar_pose.position.y
        robot_cell = self.world_to_cell(robot_x, robot_z)

        free_offsets: dict[CellIndex, float] = {}
        occupied_offsets: dict[CellIndex, float] = {}

        for hit_x, hit_z in points:
            hit_x = float(hit_x)
            hit_z = float(hit_z)
            hit_cell = self.world_to_cell(hit_x, hit_z)

            for cell in self.cast_ray(robot_cell, hit_cell):
                center_x, center_z = self.cell_center(cell)
                if cell == hit_cell:
                    offset = math.hypot(hit_x - center_x, hit_z - center_z)
                    keep_nearest(occupied_offsets, cell, offset)
                else:
                    offset = point_to_segment_distance(
                        center_x, center_z, robot_x, robot_z, hit_x, hit_z,
                    )
                    keep_nearest(free_offsets, cell, offset)

        for cell in occupied_offsets:
            free_offsets.pop(cell, None)

        self._apply_evidence(free_offsets, FREE_SCAN_ODDS, gamma)
        self._apply_evidence(occupied_offsets, OCCUPIED_SCAN_ODDS, gamma)

    def probability(self, cell: CellIndex) -> float:
        """Return the occupancy probability, or the prior for an unknown cell."""
        observed = self.cells.get(cell)
        return observed.p_occupied if observed is not None else INITIAL_PROBABILITY
