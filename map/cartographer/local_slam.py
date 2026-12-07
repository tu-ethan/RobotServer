import numpy as np
import asyncio
import logging
import math

from common.transform2 import apply_transform2, compose_transform2, invert_transform2, make_transform2, pose_change
from map.algorithms.ceres_scan_matcher import match_scan
from realityapi_pb2 import Transform2
from map.cartographer.submap import Submap2D

class LocalSLAM:
    def __init__(self):
        self.active_submaps = []
        self.finished_submaps = []
        self.finishing_submaps = []
        self.finish_tasks = set()
        self.last_inserted_pose: Transform2 | None = None

        # Correction from the reported-pose frame to the corrected frame.
        self.correction = make_transform2(0.0, 0.0, 0.0)

        self.scans_per_submap = 50

    def handle_new_scan(self, raw_transform: Transform2, body_scan: np.ndarray):
        """Match a scan, then insert its corrected points into active submaps."""
        corrected_pose, corrected_scan = self.handle_scan_matching(raw_transform, body_scan)

        # motion filter
        if self.last_inserted_pose is not None:
            distance, rotation = pose_change(self.last_inserted_pose, corrected_pose)
            
            if distance < 0.05 and rotation < math.radians(5):
                return corrected_pose, corrected_scan
        
        if not self.active_submaps:
            self.active_submaps.append(
                Submap2D(submap_id=(0, )corrected_pose))

        # adding scan to each active submap
        for submap in self.active_submaps:
            submap.add_scan(corrected_pose, corrected_scan)

        # updates last pose
        self.last_inserted_pose = Transform2()
        self.last_inserted_pose.CopyFrom(corrected_pose)

        self.check_submap_status(corrected_pose)
        return corrected_pose, corrected_scan

    def handle_scan_matching(self, raw_transform: Transform2, body_scan: np.ndarray) -> tuple[Transform2, np.ndarray]:
        """Match robot-frame points against the oldest active submap."""
        points = np.asarray(body_scan, dtype=float)

        if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0 or not np.isfinite(points).all():
            raise ValueError("body_scan must be a nonempty finite (N, 2) array")
        
        predicted_pose = compose_transform2(self.correction, raw_transform)

        if not self.active_submaps:
            return predicted_pose, apply_transform2(predicted_pose, points)

        # use the oldest active grid (has most scans) for ceres
        grid = self.active_submaps[0].occupancy
        probabilities = {index: cell.p_occupied for index, cell in grid.cells.items()}
        corrected_pose = match_scan(probabilities, grid.cell_size, points, predicted_pose)
        # correction @ raw_transform == corrected_pose
        self.correction = compose_transform2(corrected_pose, invert_transform2(raw_transform))
        return corrected_pose, apply_transform2(corrected_pose, points)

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
                self.active_submaps.append(Submap2D(corrected_pose))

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
