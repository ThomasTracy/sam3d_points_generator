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
    
    def get_lidar_to_ego_transform(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取lidar_front到ego坐标系的变换
        
        Returns:
            (rotation, translation): 旋转矩阵(3x3)和平移向量(3,)
        """
        calibrations = self.data_loader.get_calibrations()
        extrinsics = calibrations.get('extrinsic_transforms', {})
        
        # 获取变换链: lidar_front → imu_front → base(ego)
        lidar_front_to_imu_front = np.array(extrinsics.get('lidar_front_to_imu_front', np.eye(4)))
        imu_front_to_base = np.array(extrinsics.get('imu_front_to_base', np.eye(4)))
        
        # 组合变换
        lidar_to_ego = imu_front_to_base @ lidar_front_to_imu_front
        
        rotation = lidar_to_ego[:3, :3]
        translation = lidar_to_ego[:3, 3]
        
        return rotation, translation
    
    def get_calibration(self, sensor_name: str) -> Dict[str, np.ndarray]:
        """
        获取传感器标定参数（从lidar.yaml格式）
        
        Args:
            sensor_name: 传感器名称 (CAM_FRONT, CAM_LEFT, CAM_RIGHT, CAM_BACK)
            
        Returns:
            标定参数字典
        """
        calibrations = self.data_loader.get_calibrations()
        
        # 相机名称映射 (CAM_FRONT -> camera_front)
        camera_name_mapping = {
            'CAM_FRONT': 'camera_front',
            'CAM_LEFT': 'camera_left',
            'CAM_RIGHT': 'camera_right',
            'CAM_BACK': 'camera_back'
        }
        
        # 相机到lidar变换的映射
        camera_to_lidar_mapping = {
            'CAM_FRONT': 'camera_front_to_lidar_front',
            'CAM_LEFT': 'camera_left_to_lidar_front',
            'CAM_RIGHT': 'camera_right_to_lidar_front',
            'CAM_BACK': 'camera_back_to_lidar_front'
        }
        
        if "cam" in sensor_name.lower() or sensor_name.upper() in camera_name_mapping:
            # 获取相机内参
            camera_key = camera_name_mapping.get(sensor_name.upper(), sensor_name.lower())
            intrinsics = calibrations.get('intrinsics', {})
            camera_intrinsic = intrinsics.get(camera_key, {})
            
            if not camera_intrinsic:
                print(f"警告: 未找到相机 {sensor_name} 的内参信息")
                return {}
            
            # 读取K和D（鱼眼相机畸变参数）
            camera_matrix = np.array(camera_intrinsic.get('K', np.eye(3)))
            distortion_coeffs = np.array(camera_intrinsic.get('D', [])).flatten()
            
            # 获取相机到lidar的变换（注意：这里的lidar是front lidar）
            extrinsics = calibrations.get('extrinsic_transforms', {})
            camera_to_lidar_key = camera_to_lidar_mapping.get(sensor_name.upper(), 
                                                               f"{camera_key}_to_lidar_front")
            camera_to_lidar = np.array(extrinsics.get(camera_to_lidar_key, np.eye(4)))
            
            # 计算 camera_to_ego 变换链: camera → lidar_front → imu_front → base(ego)
            lidar_front_to_imu_front = np.array(extrinsics.get('lidar_front_to_imu_front', np.eye(4)))
            imu_front_to_base = np.array(extrinsics.get('imu_front_to_base', np.eye(4)))
            
            # 组合变换: camera_to_ego = imu_front_to_base @ lidar_front_to_imu_front @ camera_to_lidar
            lidar_front_to_ego = imu_front_to_base @ lidar_front_to_imu_front
            camera_to_ego = imu_front_to_base @ lidar_front_to_imu_front @ camera_to_lidar
            cam2ego_rotation = camera_to_ego[:3, :3]
            cam2ego_translation = camera_to_ego[:3, 3]
            
            # 从4x4变换矩阵中提取旋转和平移
            # 注意：这是camera到lidar的变换，需要求逆得到lidar到camera
            lidar_to_camera = np.linalg.inv(camera_to_lidar)
            rotation = lidar_to_camera[:3, :3]
            translation = lidar_to_camera[:3, 3]
            
            # 检查是否是鱼眼相机
            is_fisheye = len(distortion_coeffs) == 4
            
            return {
                "camera_matrix": camera_matrix,
                "camera_intrinsic": camera_matrix,  # 兼容旧代码
                "distortion_coeffs": distortion_coeffs,
                "lidar2cam_rotation": rotation,
                "lidar2cam_translation": translation,
                "camera_to_lidar": camera_to_lidar,  # 保留原始变换
                "camera_to_ego": camera_to_ego,  # 4x4变换矩阵
                "cam2ego_rotation": cam2ego_rotation,  # 兼容旧代码
                "cam2ego_translation": cam2ego_translation,  # 兼容旧代码
                "lidar_front_to_ego": lidar_front_to_ego,  # 4x4变换矩阵
                "is_fisheye": is_fisheye,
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
        x_min, y_min, x_max, y_max = -1, -1, 1, 1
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
    
    def projection(self, points_3d, 
                        image_shape=None,
                        camera_matrix=None,
                        distortion_coeffs=None,
                        camera_to_ego=None):
        """
        鱼眼相机投影方法
        使用 cv2.fisheye 模块处理鱼眼相机的畸变模型
        
        Args:
            points_3d: 3D点云 (N, 3) 或 (N, 4), ego坐标系下
            image_shape: 图像尺寸 [width, height]
            camera_matrix: 相机内参矩阵 (3, 3)
            distortion_coeffs: 鱼眼相机畸变系数 (4,) [k1, k2, k3, k4]
            camera_to_ego: 相机到ego的变换矩阵 (4, 4)
            
        Returns:
            points_on_image: 投影后的2D点 (M, 2)
            valid_mask: 有效点的mask (N,)
        """
        points_3d = points_3d[:, :3]
        points_homo = np.hstack((points_3d, np.ones((points_3d.shape[0], 1))))
        
        # 处理默认参数
        if camera_to_ego is None:
            camera_to_ego = np.eye(4)

        # 获取ego到lidar_front的变换
        lidar_to_ego_rotation, lidar_to_ego_translation = self.get_lidar_to_ego_transform()
        lidar_to_ego = np.eye(4)
        lidar_to_ego[:3, :3] = lidar_to_ego_rotation
        lidar_to_ego[:3, 3] = lidar_to_ego_translation
        
        # ego到lidar_front: 求逆
        ego_to_lidar = np.linalg.inv(lidar_to_ego)
        
        # ego到camera: 求逆
        ego_to_camera = np.linalg.inv(camera_to_ego)
        
        
        # 应用变换: ego坐标系 -> camera坐标系
        points_on_cam_coord = points_homo @ ego_to_camera.T
        points_xyz = points_on_cam_coord[:, :3]

        # 使用鱼眼相机模型投影
        if distortion_coeffs is not None and len(distortion_coeffs) == 4:
            # 鱼眼相机投影
            # cv2.fisheye.projectPoints 需要输入 (N, 1, 3) 的点
            points_xyz_reshaped = points_xyz.reshape(-1, 1, 3).astype(np.float64)
            
            # 鱼眼相机畸变系数需要 (4, 1) 的形状
            distortion_coeffs_fisheye = np.array(distortion_coeffs).reshape(4, 1).astype(np.float64)
            camera_matrix_fisheye = camera_matrix.astype(np.float64)
            
            # 使用 cv2.fisheye.projectPoints
            projected, _ = cv2.fisheye.projectPoints(
                points_xyz_reshaped,
                np.zeros(3),  # rvec (旋转向量，这里为0因为点已经在相机坐标系)
                np.zeros(3),  # tvec (平移向量，这里为0)
                camera_matrix_fisheye,
                distortion_coeffs_fisheye
            )
            
            # 转换输出形状 (N, 1, 2) -> (N, 2)
            points_on_image = projected.reshape(-1, 2)
        else:
            # 无畸变或非鱼眼畸变，使用标准针孔模型
            points_on_image = (camera_matrix @ points_xyz.T).T
            points_on_image[:, 0] /= (points_on_image[:, 2] + 1e-6)
            points_on_image[:, 1] /= (points_on_image[:, 2] + 1e-6)
            points_on_image = points_on_image[:, :2]

        # 筛选有效点，在相机前方，在图像内
        if image_shape is not None:
            valid_mask = (points_xyz[:, 2] > 0) & \
                        (points_on_image[:, 0] >= 0) & (points_on_image[:, 0] < image_shape[0]) & \
                        (points_on_image[:, 1] >= 0) & (points_on_image[:, 1] < image_shape[1])
            points_on_image = points_on_image[valid_mask]
        else:
            valid_mask = points_xyz[:, 2] > 0
            points_on_image = points_on_image[valid_mask]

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
