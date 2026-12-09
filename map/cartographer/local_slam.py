import numpy as np
import asyncio
import logging
import math

from common.transform2 import apply_transform2, compose_transform2, invert_transform2, make_transform2, pose_change
from map.algorithms.ceres_scan_matcher import match_scan
from realityapi_pb2 import Transform2
from map.cartographer.submap import Submap2D
from map.cartographer.global_slam import GlobalSLAM
from cartographer.models import TrajectoryNode2D

class LocalSLAM:
    def __init__(self, global_slam):
        # all local scans should reference the same global_slam object
        self.global_slam = global_slam

        self.active_submaps = []
        self.finished_submaps = []
        self.finishing_submaps = []
        self.finish_tasks = set()
        self.last_inserted_pose: Transform2 | None = None

        # Correction from the reported-pose frame to the corrected frame.
        self.correction = make_transform2(0.0, 0.0, 0.0)

        self.scans_per_submap = 50

        # tracks the number of submaps we have
        self.submap_index = 0
        # tracks the number of trajectoryNodes
        self.trajectory_index = 0

    def motion_filter(self, corrected_pose: Transform2) -> bool:
        """Returns true if the scan has moved greater a meanginful distance"""

        # paramters
        distance_threshold = 0.05 # (in meters)
        rotation_threshold = math.radians(5)

        if self.last_inserted_pose is not None:
            distance, rotation = pose_change(self.last_inserted_pose, corrected_pose)
            return distance > distance_threshold or rotation > rotation_threshold
        
        # if no scans, the robots pose is meaningful
        return True

    def handle_new_scan(self, raw_transform: Transform2, body_scan: np.ndarray):
        """Match a scan, then insert its corrected points into active submaps."""
        # run ceres with downsampled_points for faster matching
        downsampled_points = self._voxel_downsample_2d(body_scan)
        corrected_pose = self.handle_scan_matching(raw_transform, downsampled_points)

        # if robot did not travel meaningful distance, do not process scan
        if not self.motion_filter(corrected_pose):
            return corrected_pose
        
        if not self.active_submaps:
            self.new_submap(corrected_pose)

        node = TrajectoryNode2D(
            node_id=(0, self.trajectory_index),
            global_pose=corrected_pose,
            filtered_scan=downsampled_points,
        )

        self.global_slam.handle_trajectory_node(node)
        self.trajectory_index += 1
        
        # adding scan to each active submap
        for submap in self.active_submaps:
            # use local points
            submap.add_scan(corrected_pose, body_scan)

            # connect trajectory node to active submap
            self.global_slam.node_to_submap_constraint(node, submap)

        # updates last pose
        self.last_inserted_pose = Transform2()
        self.last_inserted_pose.CopyFrom(corrected_pose)

        self.check_submap_status(corrected_pose)
        return corrected_pose

    def handle_scan_matching(self, raw_transform: Transform2, downsampled_points: np.ndarray) -> tuple[Transform2, np.ndarray]:
        """Match robot-frame points against the oldest active submap, returns robots corrected_pose"""
        points = np.asarray(downsampled_points, dtype=float)

        if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0 or not np.isfinite(points).all():
            raise ValueError("body_scan must be a nonempty finite (N, 2) array")
        
        predicted_pose = compose_transform2(self.correction, raw_transform)
        if not self.active_submaps:
            return predicted_pose

        # use the oldest active grid (has most scans) for ceres
        grid = self.active_submaps[0].occupancy
        probabilities = {index: cell.p_occupied for index, cell in grid.cells.items()}

        corrected_pose = match_scan(probabilities, grid.cell_size, downsampled_points, predicted_pose)

        # update correction: correction @ raw_transform == corrected_pose
        self.correction = compose_transform2(corrected_pose, invert_transform2(raw_transform))
        return corrected_pose

    def _voxel_downsample_2d(self, points: np.ndarray, voxel_size: float = 0.05) -> np.ndarray:
        """Keep one representative point per 2D voxel cell."""
        if len(points) == 0:
            return points
        voxel_indices = np.floor(points / voxel_size).astype(np.int32)
        _, unique_idx = np.unique(voxel_indices, axis=0, return_index=True)
        return points[np.sort(unique_idx)]

    def check_submap_status(self, corrected_pose: Transform2) -> None:
        """Schedule finished submaps and create the next overlapping submap."""
        for submap in self.active_submaps[:]:
            if submap.scan_count >= self.scans_per_submap:
                loop = asyncio.get_running_loop()
                task = loop.create_task(self._finish_submap(submap))
                self.finish_tasks.add(task)
                task.add_done_callback(self._finish_task_done)
                self.active_submaps.remove(submap)
                self.finishing_submaps.append(submap)

        if self.active_submaps:
            newest = self.active_submaps[-1]
            if newest.scan_count == self.scans_per_submap // 2:
                self.new_submap(corrected_pose)

    def new_submap(self, corrected_pose: Transform2):
        global_pose_copy = Transform2()
        global_pose_copy.CopyFrom(corrected_pose)
        new_submap = Submap2D(submap_id=(0, self.submap_index), corrected_pose =corrected_pose, global_pose=global_pose_copy)
        self.active_submaps.append(new_submap)
        self.global_slam.handle_new_submap(new_submap) # adds submap to the graph
        self.submap_index += 1

    async def _finish_submap(self, submap: Submap2D) -> None:
        await submap.finish(levels=7)
        self.finishing_submaps.remove(submap)
        self.finished_submaps.append(submap)


    def _finish_task_done(self, task: asyncio.Task) -> None:
        self.finish_tasks.discard(task)
        try:
            task.result()
        except asyncio.CancelledError:
            logging.warning("Submap grid building was cancelled")
        except Exception:
            logging.exception("Submap grid building failed")
