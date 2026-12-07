"""Ceres 2D scan-to-grid matching; input scans are relative to the robot."""

import math

import numpy as np
import pyceres

from common.transform2 import make_transform2
from realityapi_pb2 import Transform2


class _ScanCost(pyceres.CostFunction):
    def __init__(self, cells, resolution, points, initial):
        super().__init__()
        self.cells = cells
        self.resolution = resolution
        self.points = points
        self.initial = initial.copy()
        self.set_num_residuals(len(points) + 3)
        self.set_parameter_block_sizes([3])

    def residual_vector(self, pose):
        x, z, heading = pose
        c, s = math.cos(heading), math.sin(heading)
        px, pz = self.points[:, 0], self.points[:, 1]
        # Cell values are defined at centers; interpolate for a smooth objective.
        gx = (x + c * px - s * pz) / self.resolution - 0.5
        gz = (z + s * px + c * pz) / self.resolution - 0.5
        ix, iz = np.floor(gx).astype(int), np.floor(gz).astype(int)
        fx, fz = gx - ix, gz - iz
        def values(dx, dz):
            return np.fromiter((self.cells.get((int(a + dx), int(b + dz)), 0.5)
                                for a, b in zip(ix, iz)), dtype=float, count=len(ix))
        probability = ((1-fx)*(1-fz)*values(0,0) + fx*(1-fz)*values(1,0)
                       + (1-fx)*fz*values(0,1) + fx*fz*values(1,1))
        angle_delta = math.atan2(math.sin(heading-self.initial[2]), math.cos(heading-self.initial[2]))
        # Priors reduce drift when the scan is locally ambiguous.
        prior = np.array([0.1*(x-self.initial[0]), 0.1*(z-self.initial[1]), 0.1*angle_delta])
        return np.concatenate(((1.0-probability) / math.sqrt(len(px)), prior))

    def Evaluate(self, parameters, residuals, jacobians):
        pose = np.asarray(parameters[0])
        residuals[:] = self.residual_vector(pose)
        if jacobians is not None and jacobians[0] is not None:
            jac = np.asarray(jacobians[0]).reshape(-1, 3)
            for column in range(3):
                step = 1e-5
                delta = np.zeros(3); delta[column] = step
                jac[:, column] = (self.residual_vector(pose + delta) - self.residual_vector(pose - delta)) / (2*step)
        return True


def match_scan(cells: dict[tuple[int, int], float], resolution: float,
               body_scan: np.ndarray, initial_pose: Transform2) -> Transform2:
    """Optimize a robot pose against a snapshot of occupancy probabilities."""
    points = np.asarray(body_scan, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0 or not np.isfinite(points).all():
        raise ValueError("body_scan must be a nonempty finite (N, 2) array")
    if not cells or not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("matching requires a nonempty grid and positive resolution")
    pose = np.array([initial_pose.position.x, initial_pose.position.y, initial_pose.rotation], dtype=float)
    if not np.isfinite(pose).all():
        raise ValueError("initial pose must be finite")
    cost = _ScanCost(dict(cells), resolution, points, pose)
    problem = pyceres.Problem()
    problem.add_residual_block(cost, None, [pose])
    options = pyceres.SolverOptions()
    options.max_num_iterations = 30
    summary = pyceres.SolverSummary()
    pyceres.solve(options, problem, summary)
    if not summary.IsSolutionUsable() or not np.isfinite(pose).all():
        raise RuntimeError("Ceres scan matching failed: " + summary.BriefReport())
    return make_transform2(*pose)
