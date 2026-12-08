from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from realityapi_pb2 import Transform2
from cartographer.submap import Submap2D


class ConstraintTag(Enum):
    INTRA_SUBMAP = 0  # Stiff local edge from Local SLAM
    INTER_SUBMAP = 1  # Loop-closure edge from Global SLAM

@dataclass
class TrajectoryNode2D:
    node_id: tuple[int, int]     # (trajectory_id, node_index)
    global_pose: Transform2          # Optimizable vertex pose in Global map frame
    filtered_scan: np.ndarray    # (N, 2) LiDAR hit points in node frame


@dataclass
class Constraint2D:
    submap_id: tuple[int, int]
    node_id: tuple[int, int]
    zbar_ij: Transform2            # Measured relative pose: T_submap_node
    translation_weight: float
    rotation_weight: float
    tag: ConstraintTag


@dataclass
class PoseGraph2D:
    # Segregated tables: {trajectory_id: {index: Data}}
    submap_data: dict[int, dict[int, Submap2D]] = field(default_factory=lambda: {0: {}})
    trajectory_nodes: dict[int, dict[int, TrajectoryNode2D]] = field(default_factory=lambda: {0: {}})
    constraints: list[Constraint2D] = field(default_factory=list)
