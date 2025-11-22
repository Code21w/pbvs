#!/usr/bin/env python3
"""
Mock service responder for PackeeVisionDetectProductsInCart.

This node exposes a service that accepts robot/order/product identifiers and
returns a configurable boolean + message pair (plus lightweight detection data).
It is useful when testing nodes that consume the Packee vision service without
requiring the real perception stack.
"""

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

import rclpy
from rclpy.node import Node

from shopee_interfaces.msg import BBox, DetectedProduct, Pose6D
from shopee_interfaces.srv import PackeeVisionDetectProductsInCart


class PointCloudDetectionError(RuntimeError):
    """Raised when a point cloud could not produce a valid pose."""


@dataclass
class PlyProperty:
    name: str
    dtype: str


@dataclass
class PlyHeader:
    fmt: str
    vertex_count: int
    properties: List[PlyProperty]


@dataclass
class PlyPointCloud:
    points: np.ndarray
    colors: np.ndarray


class PlySource:
    """Resolves PLY inputs from a single file or the latest file within a directory."""

    def __init__(self, path: str, pattern: str = '*.ply') -> None:
        self._path = Path(path).expanduser().resolve()
        self._pattern = pattern or '*.ply'

    def resolve(self) -> Path:
        if self._path.is_file():
            return self._path

        if self._path.is_dir():
            candidates = sorted(self._path.glob(self._pattern))
            if not candidates:
                raise PointCloudDetectionError(
                    f"No PLY files matching '{self._pattern}' in '{self._path}'.")
            return max(candidates, key=lambda candidate: candidate.stat().st_mtime)

        raise PointCloudDetectionError(f"PLY path '{self._path}' does not exist.")

    def describe(self) -> str:
        if self._path.is_file():
            return f"file://{self._path}"
        return f"latest '{self._pattern}' in {self._path}"


class PlyPointCloudLoader:
    """Minimal PLY parser that extracts XYZ positions and RGB colors."""

    _PLY_TO_NUMPY = {
        'char': 'i1',
        'uchar': 'u1',
        'int8': 'i1',
        'uint8': 'u1',
        'short': 'i2',
        'ushort': 'u2',
        'int16': 'i2',
        'uint16': 'u2',
        'int': 'i4',
        'uint': 'u4',
        'int32': 'i4',
        'uint32': 'u4',
        'float': 'f4',
        'float32': 'f4',
        'double': 'f8',
        'float64': 'f8',
    }
    _COLOR_ALIASES = {
        'diffuse_red': 'red',
        'diffuse_green': 'green',
        'diffuse_blue': 'blue',
        'r': 'red',
        'g': 'green',
        'b': 'blue',
    }

    def load(self, path: Path) -> PlyPointCloud:
        with path.open('rb') as stream:
            header = self._parse_header(stream)
            lookup = self._build_property_lookup(header.properties)
            points, colors = self._read_vertices(stream, header, lookup)
            return PlyPointCloud(points=points, colors=colors)

    def _parse_header(self, stream) -> PlyHeader:
        fmt: Optional[str] = None
        vertex_count: Optional[int] = None
        properties: List[PlyProperty] = []
        reading_vertex = False

        while True:
            raw_line = stream.readline()
            if not raw_line:
                raise PointCloudDetectionError("Unexpected end of file while reading PLY header.")
            line = raw_line.decode('ascii', errors='ignore').strip()
            if not line:
                continue
            if line.lower() == 'end_header':
                break

            tokens = line.split()
            keyword = tokens[0].lower()
            if keyword == 'format':
                fmt = tokens[1].lower()
            elif keyword == 'element':
                element_name = tokens[1].lower()
                count = int(tokens[2])
                if element_name == 'vertex':
                    vertex_count = count
                    properties = []
                    reading_vertex = True
                else:
                    reading_vertex = False
            elif keyword == 'property' and reading_vertex:
                if len(tokens) >= 3 and tokens[1].lower() == 'list':
                    raise PointCloudDetectionError(
                        'Unsupported list property inside vertex definition.')
                if len(tokens) < 3:
                    raise PointCloudDetectionError('Malformed property line in PLY header.')
                properties.append(PlyProperty(name=tokens[2], dtype=tokens[1].lower()))

        if fmt is None or vertex_count is None:
            raise PointCloudDetectionError('PLY header missing format or vertex count.')

        if not properties:
            raise PointCloudDetectionError('PLY file does not define any vertex properties.')

        return PlyHeader(fmt=fmt, vertex_count=vertex_count, properties=properties)

    def _build_property_lookup(self, properties: Sequence[PlyProperty]) -> dict:
        lookup = {}
        for index, prop in enumerate(properties):
            normalized = self._normalize_name(prop.name)
            lookup[normalized] = {'index': index, 'name': prop.name}
        return lookup

    def _normalize_name(self, name: str) -> str:
        lower = name.lower()
        return self._COLOR_ALIASES.get(lower, lower)

    def _read_vertices(self, stream, header: PlyHeader, lookup: dict) -> Tuple[np.ndarray, np.ndarray]:
        required = ['x', 'y', 'z', 'red', 'green', 'blue']
        for key in required:
            if key not in lookup:
                raise PointCloudDetectionError(
                    f"PLY file missing '{key}' vertex property.")

        if header.fmt == 'ascii':
            return self._read_ascii_vertices(stream, header, lookup)

        if header.fmt == 'binary_little_endian':
            return self._read_binary_vertices(stream, header, lookup, '<')

        if header.fmt == 'binary_big_endian':
            return self._read_binary_vertices(stream, header, lookup, '>')

        raise PointCloudDetectionError(f"Unsupported PLY format '{header.fmt}'.")

    def _read_ascii_vertices(self, stream, header: PlyHeader, lookup: dict
                             ) -> Tuple[np.ndarray, np.ndarray]:
        points = np.zeros((header.vertex_count, 3), dtype=np.float32)
        colors = np.zeros((header.vertex_count, 3), dtype=np.float32)
        row = 0
        expected_tokens = len(header.properties)

        while row < header.vertex_count:
            raw_line = stream.readline()
            if not raw_line:
                raise PointCloudDetectionError(
                    f"Expected {header.vertex_count} vertices, found {row}.")
            line = raw_line.decode('ascii', errors='ignore').strip()
            if not line:
                continue
            tokens = line.split()
            if len(tokens) < expected_tokens:
                raise PointCloudDetectionError(
                    f"Vertex line contains {len(tokens)} tokens, expected {expected_tokens}.")

            points[row, 0] = float(tokens[lookup['x']['index']])
            points[row, 1] = float(tokens[lookup['y']['index']])
            points[row, 2] = float(tokens[lookup['z']['index']])
            colors[row, 0] = float(tokens[lookup['red']['index']])
            colors[row, 1] = float(tokens[lookup['green']['index']])
            colors[row, 2] = float(tokens[lookup['blue']['index']])
            row += 1

        return points, colors

    def _read_binary_vertices(self, stream, header: PlyHeader, lookup: dict, byte_order: str
                              ) -> Tuple[np.ndarray, np.ndarray]:
        dtype = self._build_dtype(header.properties, byte_order)
        total_bytes = dtype.itemsize * header.vertex_count
        raw = stream.read(total_bytes)
        if len(raw) < total_bytes:
            raise PointCloudDetectionError(
                f"PLY vertex section truncated (expected {total_bytes} bytes, received {len(raw)}).")
        data = np.frombuffer(raw, dtype=dtype, count=header.vertex_count)
        points = np.column_stack([
            data[lookup['x']['name']].astype(np.float32, copy=False),
            data[lookup['y']['name']].astype(np.float32, copy=False),
            data[lookup['z']['name']].astype(np.float32, copy=False),
        ])
        colors = np.column_stack([
            data[lookup['red']['name']].astype(np.float32, copy=False),
            data[lookup['green']['name']].astype(np.float32, copy=False),
            data[lookup['blue']['name']].astype(np.float32, copy=False),
        ])
        return points, colors

    def _build_dtype(self, properties: Sequence[PlyProperty], byte_order: str) -> np.dtype:
        dtype_fields = []
        for prop in properties:
            base_type = self._PLY_TO_NUMPY.get(prop.dtype)
            if base_type is None:
                raise PointCloudDetectionError(
                    f"Unsupported PLY property type '{prop.dtype}'.")
            dtype_fields.append((prop.name, np.dtype(base_type).newbyteorder(byte_order)))
        return np.dtype(dtype_fields)


@dataclass
class PointCloudPose:
    pose: Pose6D
    info: str


class PointCloudObjectLocator:
    """Extracts a grasp pose from a color point cloud."""

    def __init__(self, *, source: PlySource, loader: PlyPointCloudLoader,
                 min_green: float, green_margin: float, min_points: int,
                 workspace_bounds: Optional[Sequence[float]], z_offset: float,
                 roll: float, pitch: float, yaw_offset: float,
                 frame_roll: float, frame_pitch: float, frame_yaw: float,
                 frame_translation: Optional[Sequence[float]]) -> None:
        self._source = source
        self._loader = loader
        self._min_green = min_green
        self._green_margin = green_margin
        self._min_points = min_points
        self._workspace = tuple(workspace_bounds) if workspace_bounds else None
        self._z_offset = z_offset
        self._roll = roll
        self._pitch = pitch
        self._yaw_offset = yaw_offset
        self._frame_rotation = self._build_rotation_matrix(
            frame_roll, frame_pitch, frame_yaw)
        self._frame_translation = (np.asarray(frame_translation, dtype=np.float32)
                                   if frame_translation is not None else None)

    def describe(self) -> str:
        return self._source.describe()

    def locate_pose(self) -> PointCloudPose:
        ply_path = self._source.resolve()
        cloud = self._loader.load(ply_path)
        if cloud.points.size == 0:
            raise PointCloudDetectionError(f'No vertices in {ply_path}.')

        points = cloud.points.astype(np.float32, copy=False)
        transformed_points = self._apply_frame_transform(points)

        mask = np.isfinite(transformed_points).all(axis=1)
        if self._workspace:
            xmin, xmax, ymin, ymax, zmin, zmax = self._workspace
            mask &= (
                (transformed_points[:, 0] >= xmin) & (transformed_points[:, 0] <= xmax) &
                (transformed_points[:, 1] >= ymin) & (transformed_points[:, 1] <= ymax) &
                (transformed_points[:, 2] >= zmin) & (transformed_points[:, 2] <= zmax)
            )

        colors = cloud.colors.astype(np.float32, copy=False)
        greens = colors[:, 1]
        reds = colors[:, 0]
        blues = colors[:, 2]
        mask &= (
            (greens >= self._min_green) &
            ((greens - reds) >= self._green_margin) &
            ((greens - blues) >= self._green_margin)
        )

        filtered_points = transformed_points[mask]
        if filtered_points.shape[0] < self._min_points:
            raise PointCloudDetectionError(
                f"Only {filtered_points.shape[0]} green points after filtering "
                f"(min required {self._min_points}).")

        centroid = filtered_points.mean(axis=0)
        centroid[2] += self._z_offset

        yaw = self._compute_yaw(filtered_points[:, :2])
        pose = Pose6D()
        pose.x, pose.y, pose.z = centroid.tolist()
        pose.rx = self._roll
        pose.ry = self._pitch
        pose.rz = self._normalize_angle(yaw + self._yaw_offset)
        info = (f"Detected {filtered_points.shape[0]} pts from {ply_path.name} "
                f"@ ({pose.x:.4f}, {pose.y:.4f}, {pose.z:.4f})")
        return PointCloudPose(pose=pose, info=info)

    def _compute_yaw(self, xy_points: np.ndarray) -> float:
        if xy_points.shape[0] < 3:
            return 0.0
        centered = xy_points - xy_points.mean(axis=0)
        covariance = np.cov(centered, rowvar=False)
        if not np.isfinite(covariance).all():
            return 0.0
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        principal = eigenvectors[:, int(np.argmax(eigenvalues))]
        return math.atan2(principal[1], principal[0])

    def _normalize_angle(self, angle: float) -> float:
        wrapped = (angle + math.pi) % (2 * math.pi) - math.pi
        return wrapped

    def _apply_frame_transform(self, points: np.ndarray) -> np.ndarray:
        transformed = points
        if self._frame_rotation is not None:
            transformed = transformed @ self._frame_rotation.T
        if self._frame_translation is not None:
            transformed = transformed + self._frame_translation
        return transformed

    def _build_rotation_matrix(self, roll: float, pitch: float, yaw: float
                               ) -> Optional[np.ndarray]:
        if abs(roll) < 1e-9 and abs(pitch) < 1e-9 and abs(yaw) < 1e-9:
            return None
        cx, sx = math.cos(roll), math.sin(roll)
        cy, sy = math.cos(pitch), math.sin(pitch)
        cz, sz = math.cos(yaw), math.sin(yaw)
        rx = np.array([[1, 0, 0],
                       [0, cx, -sx],
                       [0, sx, cx]], dtype=np.float32)
        ry = np.array([[cy, 0, sy],
                       [0, 1, 0],
                       [-sy, 0, cy]], dtype=np.float32)
        rz = np.array([[cz, -sz, 0],
                       [sz, cz, 0],
                       [0, 0, 1]], dtype=np.float32)
        # Apply roll, then pitch, then yaw (R = Rz * Ry * Rx).
        rotation = rz @ ry @ rx
        return rotation


class VisionDetectMock(Node):
    """Provides a simple mock response to PackeeVisionDetectProductsInCart requests."""

    def __init__(self, *, service_name: str, delay: float, valid_ids: Optional[List[int]],
                 success_message: str, failure_message: str, strict: bool,
                 point_locator: Optional[PointCloudObjectLocator] = None) -> None:
        super().__init__('vision_detect_mock')
        self._delay = delay
        self._valid_ids = set(valid_ids or [])
        self._success_message = success_message
        self._failure_message = failure_message
        self._strict = strict
        self._point_locator = point_locator
        self._default_confidence = 1.0
        self._default_arm_side = 'left'
        # Update these coordinates as needed; the mock cycles through them per request.
        self._pose_sequence = [   
            {'x': 0.081, 'y': -0.186, 'z': 0.035, 'rx': 0.0, 'ry': 1.5707, 'rz': 0.0},  # 사과
            {'x': 0.081, 'y': -0.1181, 'z': 0.03, 'rx': 0.0, 'ry': 1.5707, 'rz': 0.0},  #이클립스
            {'x': 0.114, 'y': -0.067, 'z': 0.03, 'rx': 0.0, 'ry': 1.5707, 'rz': 0.0},  # 와사비
            {'x': 0.155, 'y': -0.15, 'z': 0.045, 'rx': 0.0, 'ry': 1.5707, 'rz': -1.5707},  #두유
        ]
        self._pose_index = 0

        self._service = self.create_service(
            PackeeVisionDetectProductsInCart,
            service_name,
            self._handle_request,
        )

        if self._valid_ids:
            self.get_logger().info(
                f"Vision mock ready on '{service_name}'. "
                f"Valid product_ids={sorted(self._valid_ids)} (strict={self._strict}).")
        else:
            self.get_logger().info(
                f"Vision mock ready on '{service_name}'. "
                f"Accepting any product_id (strict={self._strict}).")
        if self._point_locator:
            self.get_logger().info(
                f"Point cloud locator enabled ({self._point_locator.describe()}).")

    def _handle_request(self, request: PackeeVisionDetectProductsInCart.Request,
                        response: PackeeVisionDetectProductsInCart.Response
                        ) -> PackeeVisionDetectProductsInCart.Response:
        self.get_logger().info(
            f"Request received: robot_id={request.robot_id} "
            f"order_id={request.order_id} expected_product_id={request.expected_product_id}")

        if self._delay > 0:
            time.sleep(self._delay)

        success, message = self._evaluate_request(request.expected_product_id)

        response.success = success
        response.message = message
        if success:
            try:
                product = self._make_detected_product(request.expected_product_id)
            except PointCloudDetectionError as exc:
                response.success = False
                response.message = f"Point cloud detection failed: {exc}"
                response.total_detected = 0
                response.products = []
                self.get_logger().warning(response.message)
                return response
            response.total_detected = 1
            response.products = [product]
        else:
            response.total_detected = 0
            response.products = []

        self.get_logger().info(
            f"Responding success={response.success} total_detected={response.total_detected} "
            f"message='{response.message}'")
        return response

    def _evaluate_request(self, product_id: int) -> Tuple[bool, str]:
        if not self._valid_ids:
            return True, self._success_message.format(product_id=product_id)

        is_valid = product_id in self._valid_ids
        if is_valid:
            return True, self._success_message.format(product_id=product_id)

        if self._strict:
            return False, self._failure_message.format(product_id=product_id)

        return False, self._failure_message.format(product_id=product_id)

    def _make_detected_product(self, product_id: int) -> DetectedProduct:
        pose = self._compute_pose()
        product = DetectedProduct()
        product.product_id = product_id
        product.confidence = self._default_confidence
        product.bbox = BBox()
        product.bbox_number = 0
        product.pose = pose
        product.arm_side = self._default_arm_side
        return product

    def _compute_pose(self) -> Pose6D:
        if self._point_locator:
            pose_info = self._point_locator.locate_pose()
            self.get_logger().info(pose_info.info)
            return pose_info.pose
        return self._next_pose()

    def _next_pose(self) -> Pose6D:
        pose = Pose6D()
        if not self._pose_sequence:
            return pose

        coordinates = self._pose_sequence[self._pose_index]
        pose.x = coordinates['x']
        pose.y = coordinates['y']
        pose.z = coordinates['z']
        pose.rx = coordinates['rx']
        pose.ry = coordinates['ry']
        pose.rz = coordinates['rz']

        # Advance until we reach the last configured pose; no wrap-around.
        if self._pose_index < len(self._pose_sequence) - 1:
            self._pose_index += 1

        return pose


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mock PackeeVisionDetectProductsInCart service responder.")
    parser.add_argument(
        '--service-name', type=str, default='packee_vision_detect_products_in_cart',
        help='Service name to advertise.')
    parser.add_argument(
        '--delay', type=float, default=0.0, help='Artificial processing delay (seconds).')
    parser.add_argument(
        '--valid-ids', type=int, nargs='*', default=None,
        help='Optional list of product_ids that should return success.')
    parser.add_argument(
        '--success-message', type=str, default='Product {product_id} verified.',
        help='Message template for successful responses.')
    parser.add_argument(
        '--failure-message', type=str, default='Product {product_id} not recognised.',
        help='Message template for failed responses.')
    parser.add_argument(
        '--strict', action='store_true',
        help='When set, product_ids not in --valid-ids always fail. '
             'Otherwise they return success=False but include failure message.')
    parser.add_argument(
        '--ply-path', type=str, default=None,
        help='Path to a PLY file or directory containing RGB-D captures. '
             'When omitted, static poses are replayed.')
    parser.add_argument(
        '--ply-pattern', type=str, default='*.ply',
        help='Glob used to pick the latest capture when --ply-path points to a directory.')
    parser.add_argument(
        '--min-green', type=float, default=90.0,
        help='Minimum green intensity (0-255) required when classifying points as part of the target object.')
    parser.add_argument(
        '--green-margin', type=float, default=25.0,
        help='Minimum difference between the green channel and each of red/blue.')
    parser.add_argument(
        '--min-points', type=int, default=400,
        help='Minimum number of filtered green points required to accept the detection.')
    parser.add_argument(
        '--workspace', type=float, nargs=6, metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX', 'ZMIN', 'ZMAX'),
        help='Optional workspace bounds (meters) applied before color filtering to remove stray points.')
    parser.add_argument(
        '--z-offset', type=float, default=0.0,
        help='Offset (meters) added to the detected centroid along the Z axis.')
    parser.add_argument(
        '--approach-roll', type=float, default=0.0,
        help='Roll (rad) assigned to the published pose.')
    parser.add_argument(
        '--approach-pitch', type=float, default=math.pi / 2,
        help='Pitch (rad) assigned to the published pose, pi/2 keeps the gripper vertical.')
    parser.add_argument(
        '--yaw-offset', type=float, default=0.0,
        help='Extra yaw (rad) applied after estimating the object heading from the point cloud.')
    # Default roll/yaw reorient a forward-facing sensor so the mock sees top-down.
    parser.add_argument(
        '--sensor-frame-roll', type=float, default=math.pi,
        help='Roll (rad) applied to the PLY points before filtering to align the sensor frame with world.')
    parser.add_argument(
        '--sensor-frame-pitch', type=float, default=0.0,
        help='Pitch (rad) applied to the PLY points before filtering to align the sensor frame with world.')
    parser.add_argument(
        '--sensor-frame-yaw', type=float, default=math.pi / 2,
        help='Yaw (rad) applied to the PLY points before filtering to align the sensor frame with world.')
    parser.add_argument(
        '--sensor-frame-xyz', type=float, nargs=3, metavar=('TX', 'TY', 'TZ'),
        help='Optional translation (meters) applied after the sensor frame rotations.')
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    point_locator: Optional[PointCloudObjectLocator] = None
    if args.ply_path:
        workspace = tuple(args.workspace) if args.workspace else None
        ply_source = PlySource(args.ply_path, args.ply_pattern)
        loader = PlyPointCloudLoader()
        point_locator = PointCloudObjectLocator(
            source=ply_source,
            loader=loader,
            min_green=args.min_green,
            green_margin=args.green_margin,
            min_points=args.min_points,
            workspace_bounds=workspace,
            z_offset=args.z_offset,
            roll=args.approach_roll,
            pitch=args.approach_pitch,
            yaw_offset=args.yaw_offset,
            frame_roll=args.sensor_frame_roll,
            frame_pitch=args.sensor_frame_pitch,
            frame_yaw=args.sensor_frame_yaw,
            frame_translation=args.sensor_frame_xyz,
        )

    rclpy.init(args=argv)
    node = VisionDetectMock(
        service_name=args.service_name,
        delay=args.delay,
        valid_ids=args.valid_ids,
        success_message=args.success_message,
        failure_message=args.failure_message,
        strict=args.strict,
        point_locator=point_locator,
    )

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main(sys.argv[1:])
