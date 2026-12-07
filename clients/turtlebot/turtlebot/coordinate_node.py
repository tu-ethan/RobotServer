# FOR TESTING W/ KEYBOARD: ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p stamped:=true
# FOR POSE RESET: ros2 service call /reset_pose irobot_create_msgs/srv/ResetPose "{}"
import argparse
import sys
import time
from uuid import uuid4
import math

import rclpy
from rclpy.utilities import remove_ros_args
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from websockets.sync.client import connect

from init_turtlebot import create_turtlebot
from realityapi_pb2 import DeviceInfo, DeviceType, RawLidar2Scan, Response, ServerRequest, Transform3, Vector3

# Used when no server URI is passed on the command line.
SERVER_URI = "ws://0.0.0.0:65432"

# The server drops a device after 2 seconds of silence.
HEARTBEAT_INTERVAL = 1.0

class CoordinateNode(Node):
    """Stream odometry and raw lidar scans to the server."""

    def __init__(self, server_uri: str = SERVER_URI, device_id: str | None = None):
        super().__init__('coordinate_node')
        self.robot = create_turtlebot(device_id)
        self.get_logger().info(f'Device id {self.robot.id}')
        self.get_logger().info(f'Connecting to {server_uri}')
        self.ws = connect(server_uri)

        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.position_update_callback,
            qos_profile_sensor_data
        )

        self.scan_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.lidar_update_callback,
            qos_profile_sensor_data
        )

        self.create_timer(HEARTBEAT_INTERVAL, self.heartbeat_callback)
        self.get_logger().info('Waiting for odometry and lidar')

    def position_update_callback(self, data: Odometry):
        position = data.pose.pose.position

        # Yaw about ROS +z from the orientation quaternion.
        q = data.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        ros = Transform3(
            position=Vector3(x=position.x, y=position.y, z=position.z),
            rotation=Vector3(z=yaw),
        )
        self.robot.set_odometry(ros)

    def lidar_update_callback(self, data: LaserScan):
        if self.robot.odom is None:
            return  # no odometry yet to pair the scan with
        raw_scan = RawLidar2Scan(
            ranges=data.ranges,
            range_min=data.range_min,
            range_max=data.range_max,
            angle_min=data.angle_min,
            angle_increment=data.angle_increment,
        )
        self.post_device_info(raw_scan)

    def heartbeat_callback(self):
        self.send_request(ServerRequest(post_heartbeat=self.robot.id))

    def post_device_info(self, raw_scan: RawLidar2Scan | None = None, log=False) -> Response:
        """Send odometry in server axes and an optional raw scan."""
        info = DeviceInfo(id=self.robot.id, device_type=DeviceType.TURTLE, timestamp=time.time())

        # add the raw scan to packet
        if raw_scan is not None:
            info.raw_lidar2_scan.CopyFrom(raw_scan)
        # add robot's position in server coordinates to packet
        if self.robot.odom is not None:
            info.transform2.CopyFrom(self.robot.odom)

        return self.send_request(ServerRequest(post_device_info=info), log=log)

    def send_request(self, req: ServerRequest, log=False) -> Response:
        req.req_uuid = str(uuid4())
        started = time.perf_counter()
        self.ws.send(req.SerializeToString())
        reply = Response()
        reply.ParseFromString(self.ws.recv())
        latency_ms = (time.perf_counter() - started) * 1000
        if log:
            self.get_logger().info(f'>>> {self.describe(req)}')
            self.get_logger().info(f'<<< {reply.WhichOneof("data")} | {latency_ms:.1f} ms')
        if reply.req_uuid != req.req_uuid:
            self.get_logger().warning(
                f'response {reply.req_uuid} does not match request {req.req_uuid}')
        return reply

    def describe(self, req: ServerRequest) -> str:
        if req.HasField("post_heartbeat"):
            return f'heartbeat id {req.post_heartbeat}'
        info = req.post_device_info
        parts = []
        if info.HasField("transform2"):
            p = info.transform2.position
            parts.append(f'({p.x:.3f}, {p.y:.3f}) heading {info.transform2.rotation:.3f}')
        if info.HasField("raw_lidar2_scan"):
            parts.append(f'scan {len(info.raw_lidar2_scan.ranges)} ranges')
        return f'{" ".join(parts) or "empty"} id {info.id}'

    def destroy_node(self):
        self.ws.close()
        super().destroy_node()

def parse_args(args=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Stream TurtleBot odometry and lidar to the Reality API server.')
    parser.add_argument(
        'server_uri',
        nargs='?',
        default=SERVER_URI,
        help=f'websocket URI of the server (default: {SERVER_URI})',
    )
    parser.add_argument(
        '--id',
        dest='device_id',
        help='device id to register with; must differ between robots (default: hostname)',
    )
    # ROS arguments (--ros-args ...) are for rclpy, not this parser.
    return parser.parse_args(remove_ros_args(args if args is not None else sys.argv)[1:])


def main(args=None):
    options = parse_args(args)
    rclpy.init(args=args)
    node = CoordinateNode(options.server_uri, options.device_id)
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
