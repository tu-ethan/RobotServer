"""Receive 2D device poses and scans for the future SLAM pipeline."""

from typing import Any

import numpy as np
from google.protobuf.json_format import ParseDict

from map.algorithms.lidar import scan_to_device_points
from map.device.device import Device, _message_dict
from map.wallgrid import WallGrid
from realityapi_pb2 import DeviceInfo, Lidar2, RawLidar2Scan, Response, Transform2, Vector2
from map.cartographer.global_slam import GlobalSLAM
from map.cartographer.local_slam import LocalSLAM


class Device2D(Device):
    def __init__(self, id: str, global_slam: GlobalSLAM, timestamp: float = 0.0) -> None:
        super().__init__(id, timestamp)
        self.local_slam = LocalSLAM(global_slam)
        self.transform2 = Transform2()
        self.lidar2 = Lidar2()
        self.has_pose = False
        self.body_scan: np.ndarray | None = None
        self.scan_rmses: list[float] = []

    @classmethod
    def from_dict(cls, data: dict[str, Any], **kwargs: Any) -> "Device2D":
        device = super().from_dict(data, **kwargs)
        if "transform2" in data:
            device.transform2 = ParseDict(data["transform2"], Transform2())
            device.has_pose = True
        device.lidar2 = ParseDict(data.get("lidar2", {}), Lidar2())
        return device

    def scan_to_body_points(self, raw_scan: RawLidar2Scan) -> np.ndarray:
        """Convert a scan to robot-frame points; subclasses supply sensor offsets."""
        return scan_to_device_points(raw_scan, Transform2(Vector2()))

    def handle_device_info(self, device_info: DeviceInfo) -> Response:
        """Receive the reported pose and retain the latest robot-frame scan."""
        self.heartbeat()
        if device_info.HasField("transform2"):
            self.transform2.CopyFrom(device_info.transform2)
            self.has_pose = True
        if device_info.HasField("raw_lidar2_scan"):
            # body_scan is lidar points relative to robot
            self.body_scan = self.scan_to_body_points(device_info.raw_lidar2_scan)

        
        return self.reply()

    def get_device_info(self) -> DeviceInfo:
        info = super().get_device_info()
        if self.has_pose:
            info.transform2.CopyFrom(self.transform2)
        info.lidar2.CopyFrom(self.lidar2)
        return info

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        if self.has_pose:
            result["transform2"] = _message_dict(self.transform2)
        result["lidar2"] = _message_dict(self.lidar2)
        return result

    def accumulated_points(self) -> None:
        return None

    def clear_scan(self) -> None:
        self.body_scan = None
        self.lidar2.Clear()
        self.scan_rmses.clear()
