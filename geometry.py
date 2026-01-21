"""
几何变换和投影模块

处理坐标变换、投影、旋转等几何计算
"""

import numpy as np
import cv2
import open3d as o3d
from typing import Tuple, Optional, Any, Dict
from pyquaternion import Quaternion
from scipy.spatial.transform import Rotation as R

from .config import Config


class GeometryHandler:
    """几何处理器"""
    
    def __init__(self, config: Config, data_loader):
        """
        初始化几何处理器
        
        Args:
            config: 配置对象
            data_loader: 数据加载器
        """
        self.config = config
        self.data_loader = data_loader
    
    @staticmethod
    def to_homo_coord(points: np.ndarray) -> np.ndarray:
        """转换为齐次坐标"""
        if points.shape[1] >= 4:
            return points[:, :4]
        return np.hstack([points, np.ones((points.shape[0], 1))])
    
    @staticmethod
    def to_matrix4x4(rotation: np.ndarray, 
                     translation: Optional[np.ndarray] = None) -> np.ndarray:
        """
        构造4x4变换矩阵
        
        Args:
            rotation: 旋转矩阵或四元数
            translation: 平移向量
            
        Returns:
            4x4变换矩阵
        """
        # 处理旋转
        if rotation.shape == (3,):
            rotation = R.from_euler("xyz", rotation, degrees=True).as_matrix()
        elif rotation.shape == (4,):
            rotation = Quaternion(rotation).rotation_matrix
        
        # 构造变换矩阵
        transformation_matrix = np.eye(4)
        transformation_matrix[:3, :3] = rotation
        
        if translation is not None:
            transformation_matrix[:3, 3] = translation
        
        return transformation_matrix
    
    @staticmethod
    def _parse_rotation(rotation_value: Optional[Any]) -> np.ndarray:
        """解析旋转参数"""
        if rotation_value is None:
            return np.eye(3)
        
        rotation_array = np.array(rotation_value, dtype=float).squeeze()
        
        if rotation_array.size == 4:  # 四元数
            rotation_array = rotation_array.reshape(4)
            quaternion = Quaternion(rotation_array)
            return quaternion.rotation_matrix
        elif rotation_array.size == 16:  # 4x4矩阵
            return rotation_array.reshape(4, 4)[:3, :3]
        elif rotation_array.size == 9:  # 3x3矩阵
            return rotation_array.reshape(3, 3)
        elif rotation_array.shape == (3, 3):
            return rotation_array
        
        return np.eye(3)
    
    @staticmethod
    def _parse_translation(translation_value: Optional[Any]) -> np.ndarray:
        """解析平移参数"""
        if translation_value is None:
            return np.zeros(3)
        
        translation_array = np.array(translation_value, dtype=float).reshape(-1)
        if translation_array.size >= 3:
            return translation_array[:3]
        
        return np.zeros(3)
    
    def get_ego_to_world_transform(self, timestamp: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取ego到世界坐标系的变换
        
        Args:
            timestamp: 时间戳
            
        Returns:
            (旋转矩阵, 平移向量)
        """
        pose_data = self.data_loader.get_pose_data()
        pose_entry = pose_data.get(str(timestamp))
        
        if pose_entry is None:
            return np.eye(3), np.zeros(3)
        
        rotation_value = None
        translation_value = None
        
        if isinstance(pose_entry, dict):
            rotation_value = (
                pose_entry.get("rotation") or
                pose_entry.get("ego2global_rotation") or
                pose_entry.get("ego2world_rotation") or
                pose_entry.get("rotation_quaternion")
            )
            translation_value = (
                pose_entry.get("translation") or
                pose_entry.get("ego2global_translation") or
                pose_entry.get("ego2world_translation")
            )
        elif isinstance(pose_entry, (list, tuple)) and len(pose_entry) >= 2:
            rotation_value, translation_value = pose_entry[0], pose_entry[1]
        
        rotation_matrix = self._parse_rotation(rotation_value)
        translation = self._parse_translation(translation_value)
        
        return rotation_matrix, translation
    
    def get_world_to_ego_transform(self, timestamp: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取世界到ego坐标系的变换
        
        Args:
            timestamp: 时间戳
            
        Returns:
            (旋转矩阵, 平移向量)
        """
        rotation_matrix, translation = self.get_ego_to_world_transform(timestamp)
        rotation_inv = rotation_matrix.T
        translation_inv = -rotation_inv @ translation
        return rotation_inv, translation_inv
    
    def get_calibration(self, sensor_name: str) -> Dict[str, np.ndarray]:
        """
        获取传感器标定参数
        
        Args:
            sensor_name: 传感器名称
            
        Returns:
            标定参数字典
        """
        calibrations = self.data_loader.get_calibrations()
        
        if "lidar" in sensor_name.lower():
            lidar_calib = calibrations.get("lidar", {})
            lidar2ego = lidar_calib.get("lidar2ego", {})
            
            return {
                "lidar2ego_rotation": np.array(lidar2ego.get("rotation", np.eye(3))),
                "lidar2ego_translation": np.array(lidar2ego.get("translation", np.zeros(3))),
            }
        
        if "cam" in sensor_name.lower():
            cam_calib = calibrations.get(sensor_name, {})
            
            # 解析相机到ego的变换
            cam2ego = cam_calib.get("cam2ego", {})
            rotation_raw = cam2ego.get("rotation", np.eye(3))
            translation_raw = cam2ego.get("translation", np.zeros(3))
            
            cam_rotation = self._parse_rotation(rotation_raw)
            cam_translation = self._parse_translation(translation_raw)
            
            # 获取相机内参
            camera_intrinsic = np.array(cam_calib.get("camera_intrinsic", np.eye(3)))
            
            # 获取畸变系数
            distortion_coeffs = cam_calib.get("distortion_coeffs")
            if distortion_coeffs is not None:
                distortion_coeffs = np.array(distortion_coeffs)
            
            return {
                "cam2ego_rotation": cam_rotation,
                "cam2ego_translation": cam_translation,
                "camera_intrinsic": camera_intrinsic,
                "distortion_coeffs": distortion_coeffs,
            }
        
        return {}
    
    @staticmethod
    def transform_points(points: np.ndarray, 
                        rotation: np.ndarray, 
                        translation: np.ndarray) -> np.ndarray:
        """
        变换点云
        
        Args:
            points: 点云数据 (N, 3)
            rotation: 旋转矩阵 (3, 3)
            translation: 平移向量 (3,)
            
        Returns:
            变换后的点云
        """
        if points is None or points.size == 0:
            return np.empty((0, 3), dtype=float)
        
        return (rotation @ points.T).T + translation
    
    def points_in_range(self, points: np.ndarray) -> np.ndarray:
        """
        筛选在指定范围内的点
        
        Args:
            points: 点云数据
            
        Returns:
            筛选后的点云
        """
        x_min, y_min, z_min, x_max, y_max, z_max = self.config.point_range
        valid_mask = (
            (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
            (points[:, 1] >= y_min) & (points[:, 1] <= y_max) &
            (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
        )
        return points[valid_mask]
    
    @staticmethod
    def remove_ego_points(points: np.ndarray) -> np.ndarray:
        """
        移除ego车辆的点
        
        Args:
            points: 点云数据
            
        Returns:
            移除ego点后的点云
        """
        # ego车辆的大概范围
        x_min, y_min, x_max, y_max = -1, -1, 3, 1
        mask = (
            (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
            (points[:, 1] >= y_min) & (points[:, 1] <= y_max)
        )
        points_filtered = points[~mask]
        return points_filtered[:, :3]
    
    @staticmethod
    def filter_points_in_mask(points2d: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        筛选在mask内的2D点
        
        Args:
            points2d: 2D点坐标 (N, 2)
            mask: 二值mask (H, W)
            
        Returns:
            布尔mask，标识哪些点在mask内
        """
        if points2d.size == 0:
            return np.array([], dtype=bool)
        
        # 确保坐标在图像范围内
        valid_coords = (
            (points2d[:, 0] >= 0) & (points2d[:, 0] < mask.shape[1]) &
            (points2d[:, 1] >= 0) & (points2d[:, 1] < mask.shape[0])
        )
        
        # 初始化结果
        in_mask = np.zeros(len(points2d), dtype=bool)
        
        # 检查有效坐标的点是否在mask内
        if np.any(valid_coords):
            valid_points = points2d[valid_coords]
            x_coords = valid_points[:, 0].astype(int)
            y_coords = valid_points[:, 1].astype(int)
            
            # 获取这些点在mask中的值
            mask_values = mask[y_coords, x_coords]
            in_mask[valid_coords] = mask_values > 0
        
        return in_mask
    
    def projection(self,
                   points_3d: np.ndarray,
                   image_shape: Optional[np.ndarray] = None,
                   camera_matrix: Optional[np.ndarray] = None,
                   distortion_coeffs: Optional[np.ndarray] = None,
                   camera_to_ego_rotation: Optional[np.ndarray] = None,
                   camera_to_ego_translation: Optional[np.ndarray] = None,
                   lidar_to_ego_rotation: Optional[np.ndarray] = None,
                   lidar_to_ego_translation: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        将3D点投影到图像平面
        
        Args:
            points_3d: 3D点云 (N, 3)
            image_shape: 图像尺寸 [width, height]
            camera_matrix: 相机内参矩阵
            distortion_coeffs: 畸变系数
            camera_to_ego_rotation: 相机到ego的旋转
            camera_to_ego_translation: 相机到ego的平移
            lidar_to_ego_rotation: lidar到ego的旋转
            lidar_to_ego_translation: lidar到ego的平移
            
        Returns:
            (投影点坐标, 有效点mask)
        """
        if points_3d.size == 0:
            return np.empty((0, 2)), np.empty(0, dtype=bool)
        
        # 确保是3D点
        points_3d = points_3d[:, :3]
        points_homo = np.hstack((points_3d, np.ones((points_3d.shape[0], 1))))
        
        # 设置默认变换
        if camera_to_ego_rotation is None:
            camera_to_ego_rotation = np.eye(3)
        if camera_to_ego_translation is None:
            camera_to_ego_translation = np.zeros(3)
        if lidar_to_ego_rotation is None:
            lidar_to_ego_rotation = np.eye(3)
        if lidar_to_ego_translation is None:
            lidar_to_ego_translation = np.zeros(3)
        
        # 构造变换矩阵
        camera_to_ego = self.to_matrix4x4(camera_to_ego_rotation, camera_to_ego_translation)
        lidar_to_ego = self.to_matrix4x4(lidar_to_ego_rotation, lidar_to_ego_translation)
        
        # 计算总变换：lidar -> ego -> camera
        ego_to_camera = np.linalg.inv(camera_to_ego)
        transform = ego_to_camera @ lidar_to_ego
        
        # 变换到相机坐标系
        points_on_cam_coord = points_homo @ transform.T
        points_xyz = points_on_cam_coord[:, :3]
        
        # 使用默认相机矩阵
        if camera_matrix is None:
            camera_matrix = np.eye(3)
        
        # 投影到图像平面
        if distortion_coeffs is not None:
            try:
                points_on_image, _ = cv2.projectPoints(
                    points_xyz, np.eye(3), np.zeros((3, 1)), 
                    camera_matrix, distortion_coeffs
                )
                points_on_image = points_on_image.squeeze(axis=1)
            except cv2.error as e:
                print(f"警告：OpenCV投影失败: {e}，使用简单投影")
                points_on_image = (camera_matrix @ points_xyz.T).T
        else:
            points_on_image = (camera_matrix @ points_xyz.T).T
        
        # 处理深度
        depth = points_xyz[:, 2:3]
        valid_depth_mask = depth.flatten() > 1e-3  # 至少1mm深度
        
        if distortion_coeffs is None:
            # 透视除法
            depth_safe = np.where(depth > 1e-3, depth, 1e-3)
            points_on_image[:, 0:2] /= depth_safe
        
        # 筛选有效点
        if image_shape is not None:
            valid_mask = (
                (points_xyz[:, 2] > 0) &  # 在相机前方
                (points_on_image[:, 0] > 0) & (points_on_image[:, 0] < image_shape[0]) &  # x范围
                (points_on_image[:, 1] > 0) & (points_on_image[:, 1] < image_shape[1])    # y范围
            )
            points_on_image = points_on_image[valid_mask]
        else:
            valid_mask = np.ones(points_xyz.shape[0], dtype=bool)
        
        return points_on_image, valid_mask
    
    @staticmethod
    def calculate_overlap_ratio(points1: np.ndarray, points2: np.ndarray, 
                               overlap_threshold: float = 0.1) -> float:
        """
        通过计算点云在对方包络框内的数量来判断重叠率
        
        Args:
            points1: 第一个点云
            points2: 第二个点云  
            overlap_threshold: 重叠阈值，用于判断是否重叠
            
        Returns:
            重叠率 (0.0-1.0)，基于点包含数量计算
        """
        if len(points1) == 0 or len(points2) == 0:
            return 0.0
        
        try:
            # 1. 计算点云1的3D包络框
            bbox1 = GeometryHandler._calculate_3d_bbox(points1)
            
            # 2. 计算点云2中落在点云1包络框内的点数量
            points_inside_bbox1 = GeometryHandler._count_points_inside_obb(points2, bbox1)
            overlap_ratio_2_in_1 = points_inside_bbox1 / len(points2)
            
            # 3. 为了对称性，也计算反方向
            bbox2 = GeometryHandler._calculate_3d_bbox(points2)
            points_inside_bbox2 = GeometryHandler._count_points_inside_obb(points1, bbox2)
            overlap_ratio_1_in_2 = points_inside_bbox2 / len(points1)
            
            # 4. 取最大重叠率作为结果（表示更显著的重叠）
            final_overlap_ratio = max(overlap_ratio_2_in_1, overlap_ratio_1_in_2)
            
            return float(final_overlap_ratio)
            
        except Exception as e:
            print(f"重叠率计算失败: {e}")
            return 0.0
    
    
    @staticmethod
    def _calculate_3d_bbox(points: np.ndarray) -> Dict[str, np.ndarray]:
        """
        使用Open3D计算点云的3D有向边界框(OBB)
        
        Args:
            points: 点云数据 (N, 3)
            
        Returns:
            边界框字典，包含中心、尺寸、旋转矩阵和轴对齐边界框
        """
        points_3d = points[:, :3]
        
        if len(points_3d) < 3:
            # 点太少时回退到AABB
            min_coords = np.min(points_3d, axis=0)
            max_coords = np.max(points_3d, axis=0)
            center = (min_coords + max_coords) / 2
            dimensions = max_coords - min_coords
            
            return {
                'center': center,
                'dimensions': dimensions,
                'rotation': np.eye(3),
                'min': min_coords,
                'max': max_coords,
                'is_obb': False
            }
        
        try:
            # 使用Open3D计算有向边界框
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points_3d)
            
            # 获取有向边界框
            obb = pcd.get_oriented_bounding_box()
            
            # 提取OBB参数
            center = np.array(obb.center)
            extent = np.array(obb.extent)  # 尺寸
            rotation = np.array(obb.R)     # 旋转矩阵
            
            # 计算AABB用于兼容性
            aabb_min = np.min(points_3d, axis=0)
            aabb_max = np.max(points_3d, axis=0)
            
            return {
                'center': center,
                'dimensions': extent,
                'rotation': rotation,
                'min': aabb_min,  # 保留AABB用于简单IOU计算
                'max': aabb_max,
                'is_obb': True,
                'o3d_obb': obb  # 保留Open3D对象用于高级操作
            }
            
        except Exception as e:
            print(f"Open3D OBB计算失败，回退到AABB: {e}")
            # 回退到轴对齐边界框
            min_coords = np.min(points_3d, axis=0)
            max_coords = np.max(points_3d, axis=0)
            center = (min_coords + max_coords) / 2
            dimensions = max_coords - min_coords
            
            return {
                'center': center,
                'dimensions': dimensions,
                'rotation': np.eye(3),
                'min': min_coords,
                'max': max_coords,
                'is_obb': False
            }
    
    @staticmethod
    def _count_points_inside_obb(points: np.ndarray, bbox: Dict[str, np.ndarray]) -> int:
        """
        计算有多少个点在OBB内部，优先使用Open3D方法
        """
        try:
            # 如果有Open3D OBB对象，使用其内置方法
            if 'o3d_obb' in bbox and bbox.get('is_obb', False):
                obb = bbox['o3d_obb']
                # 创建点云对象
                pcd_query = o3d.geometry.PointCloud()
                pcd_query.points = o3d.utility.Vector3dVector(points[:, :3])
                
                # 使用Open3D的点包含检测
                indices = obb.get_point_indices_within_bounding_box(pcd_query.points)
                return len(indices)
        except Exception:
            pass
        
        # 回退到手动计算
        center = bbox['center']
        dimensions = bbox['dimensions']
        rotation = bbox['rotation']
        
        # 将点转换到OBB的局部坐标系
        centered_points = points[:, :3] - center
        local_points = centered_points @ rotation  # rotation的逆 = rotation.T
        
        # 检查每个点是否在边界框内
        half_dims = dimensions / 2
        inside_mask = (
            (np.abs(local_points[:, 0]) <= half_dims[0]) &
            (np.abs(local_points[:, 1]) <= half_dims[1]) &
            (np.abs(local_points[:, 2]) <= half_dims[2])
        )
        
        return int(np.sum(inside_mask))
