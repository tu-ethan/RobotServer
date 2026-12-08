from cartographer.models import PoseGraph2D, TrajectoryNode2D, Constraint2D, ConstraintTag
from cartographer.submap import Submap2D
from common.transform2 import compose_transform2, invert_transform2

class GlobalSLAM:
    def __init__(self):
        self.graph = PoseGraph2D()

def node_to_submap_constraint(self, node: TrajectoryNode2D, submap: Submap2D):
    """Updates graph with node and submap constraint"""
    constraint = Constraint2D(
        submap_id = submap.submap_id,
        node_id = node.node_id,
        zbar_ij = compose_transform2(invert_transform2(submap.origin_pose), node.global_pose),
        translation_weight=1.0,
        rotation_weight=1.0,
        tag=ConstraintTag.INTRA_SUBMAP
    )

    self.graph.constraints.append(constraint)

def handle_trajectory_node(self, node: TrajectoryNode2D) -> None:
    trajectory_id, node_index = node.node_id

    # Create the trajectory's node dictionary if needed.
    nodes = self.graph.trajectory_nodes.setdefault(trajectory_id, {})

    if node_index in nodes:
        raise ValueError(f"Trajectory node {node.node_id} already exists")

    nodes[node_index] = node

def handle_new_submap(self, submap: Submap2D) -> None:
    trajectory_id, submap_index = submap.submap_id

    # Create the trajectory's dictionary if it doesn't exist yet.
    submaps = self.graph.submap_data.setdefault(trajectory_id, {})

    if submap_index in submaps:
        raise ValueError(f"Submap {submap.submap_id} already exists")

    submaps[submap_index] = submap
