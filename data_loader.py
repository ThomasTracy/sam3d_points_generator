"""
数据加载和管理模块

负责加载pose、calibration、点云、图像等数据
"""

import json
import yaml
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Optional, Any

from .config import Config
from .utils import load_json


class DataLoader:
    """数据加载器"""
    
    def __init__(self, config: Config):
        """
        初始化数据加载器
        
        Args:
            config: 配置对象
        """
        self.config = config
        self.pose_data: Dict[str, Any] = {}
        self.calibrations: Dict[str, Any] = {}
        self.timestamps: List[str] = []
        self.camera_frame_maps: Dict[str, Dict[str, Any]] = {}
        
        self._load_basic_data()
    
    def _load_basic_data(self) -> None:
        """加载基础数据（pose, calibration, timestamps）"""
        # 加载pose数据
        pose_file = self.config.root_dir / "pose" / "pose.json"
        self.pose_data = load_json(str(pose_file))
        
        # 加载标定数据
        calib_file = self.config.root_dir / "calibration" / "lidar.yaml"
        with open(str(calib_file), 'r') as f:
            self.calibrations = yaml.safe_load(f)
        
        # 获取时间戳列表
        self.timestamps = self._get_timestamps()
        
        # 准备相机帧映射
        self._prepare_camera_frame_maps()
        
        print(f"数据加载完成 - 找到 {len(self.timestamps)} 个时间戳")
    
    def _get_timestamps(self) -> List[str]:
        """从lidar目录获取时间戳列表"""
        lidar_dir = self.config.root_dir / "lidar"
        timestamps: List[str] = []
        
        if lidar_dir.exists():
            for file in lidar_dir.glob("*.bin"):
                timestamps.append(file.stem)
        
        timestamps.sort()
        return timestamps
    
    def _prepare_camera_frame_maps(self) -> None:
        """准备相机帧映射关系"""
        camera_root = self.config.root_dir / "camera"
        
        for camera_name in self.config.camera_names:
            frame_map: Dict[str, Any] = {
                "timestamps": [],
                "frame_to_timestamp": {},
                "timestamp_to_frame": {},
            }
            
            image_dir = camera_root / camera_name
            if not image_dir.exists():
                self.camera_frame_maps[camera_name] = frame_map
                continue
            
            # 获取所有图像文件
            image_files = sorted([
                file for file in image_dir.iterdir() 
                if file.suffix.lower() in self.config.supported_image_formats
            ])
            
            # 建立映射关系
            for idx, image_file in enumerate(image_files):
                timestamp = image_file.stem
                frame_map["timestamps"].append(timestamp)
                frame_map["frame_to_timestamp"][idx] = timestamp
                frame_map["timestamp_to_frame"][timestamp] = idx
            
            self.camera_frame_maps[camera_name] = frame_map
    
    def load_point_cloud(self, timestamp: str) -> np.ndarray:
        """
        加载指定时间戳的点云数据
        
        Args:
            timestamp: 时间戳
            
        Returns:
            点云数据，形状为 (N, 4) [x, y, z, intensity]
        """
        lidar_file = self.config.root_dir / "lidar" / f"{timestamp}.bin"
        
        if not lidar_file.exists():
            print(f"点云文件不存在: {lidar_file}")
            return np.empty((0, 4), dtype=np.float32)
        
        try:
            points = np.fromfile(str(lidar_file), dtype=np.float32)
            if points.size == 0:
                return np.empty((0, 4), dtype=np.float32)
            return points.reshape(-1, 4)
        except Exception as e:
            print(f"加载点云失败 {lidar_file}: {e}")
            return np.empty((0, 4), dtype=np.float32)
    
    def load_image(self, camera_name: str, timestamp: str) -> Optional[np.ndarray]:
        """
        加载指定相机和时间戳的图像
        
        Args:
            camera_name: 相机名称
            timestamp: 时间戳
            
        Returns:
            图像数据 (H, W, 3) RGB格式，如果加载失败返回None
        """
        camera_dir = self.config.root_dir / "camera" / camera_name
        
        # 尝试不同的图像格式
        for ext in self.config.supported_image_formats:
            img_file = camera_dir / f"{timestamp}{ext}"
            if img_file.exists():
                try:
                    image = cv2.imread(str(img_file))
                    if image is None:
                        continue
                    # 转换为RGB格式
                    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                except Exception as e:
                    print(f"加载图像失败 {img_file}: {e}")
                    continue
        
        print(f"找不到图像文件: {camera_name}/{timestamp}")
        return None
    
    def get_camera_frame_map(self, camera_name: str) -> Dict[str, Any]:
        """
        获取指定相机的帧映射关系
        
        Args:
            camera_name: 相机名称
            
        Returns:
            帧映射字典
        """
        return self.camera_frame_maps.get(camera_name, {
            "timestamps": [],
            "frame_to_timestamp": {},
            "timestamp_to_frame": {},
        })
    
    def get_timestamps(self) -> List[str]:
        """获取时间戳列表"""
        return self.timestamps.copy()
    
    def get_pose_data(self) -> Dict[str, Any]:
        """获取pose数据"""
        return self.pose_data
    
    def get_calibrations(self) -> Dict[str, Any]:
        """获取标定数据"""
        return self.calibrations