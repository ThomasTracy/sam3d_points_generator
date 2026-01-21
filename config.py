"""
配置和常量管理模块

包含所有配置参数、常量定义和验证逻辑
"""

from typing import Dict, List, Optional
from pathlib import Path
import os


class Config:
    """配置管理类"""
    
    # 默认参数
    DEFAULT_THRESHOLD = 10
    DEFAULT_TRACK_MIN_VALID_MASKS = 1
    DEFAULT_POINT_RANGE = [-10, -15, -1, 20, 15, 2]
    DEFAULT_VOXEL_SIZE = 0.1  # 体素降采样大小
    DEFAULT_DEBUG_MODE = False  # 默认非debug模式
    
    # 相机名称
    CAMERA_NAMES = [
        "CAM_BACK",
        "CAM_BACK_RIGHT",
        "CAM_FRONT_LEFT", 
        "CAM_BACK_LEFT",
        "CAM_FRONT",
        "CAM_FRONT_RIGHT",
    ]
    # CAMERA_NAMES = [
    #     "CAM_FRONT_LEFT"
    # ]
    
    # 类别ID映射
    CATEGORY_ID_MAPPING = {
        "vehicle": 1,
        "people": 2,
    }
    
    # 必需的目录结构
    REQUIRED_DIRECTORIES = [
        "pose", 
        "calibration", 
        "lidar", 
        "camera", 
        "mask_dynamic_tracking"
    ]
    
    # 支持的图像格式
    SUPPORTED_IMAGE_FORMATS = {".jpg", ".jpeg", ".png"}
    
    # 推理配置
    INFERENCE_TAG = "hf"
    
    def __init__(self, 
                 root_dir: str, 
                 threshold: int = None,
                 track_min_valid_masks: int = None,
                 point_range: List[float] = None,
                 voxel_size: float = None,
                 debug_mode: bool = None):
        """
        初始化配置
        
        Args:
            root_dir: 根目录路径
            threshold: 点云阈值
            track_min_valid_masks: 轨迹最少有效mask数量
            point_range: 点云范围
            voxel_size: 体素降采样大小
            debug_mode: debug模式
        """
        self.root_dir = Path(root_dir)
        self.threshold = threshold or self.DEFAULT_THRESHOLD
        self.track_min_valid_masks = track_min_valid_masks or self.DEFAULT_TRACK_MIN_VALID_MASKS
        self.point_range = point_range or self.DEFAULT_POINT_RANGE.copy()
        self.voxel_size = voxel_size or self.DEFAULT_VOXEL_SIZE
        self.debug_mode = debug_mode if debug_mode is not None else self.DEFAULT_DEBUG_MODE
        
        # 推理配置 - 相对于项目根目录
        project_root = Path(__file__).parent.parent  # points_generator的父目录
        self.config_path = str(project_root / f"checkpoints/{self.INFERENCE_TAG}/pipeline.yaml")
        
        # 加载时间戳
        self.timestamps = self._load_timestamps()
        
        # 验证配置
        self._validate()
    
    def _validate(self) -> None:
        """验证配置和数据目录结构"""
        # 检查根目录
        if not self.root_dir.exists():
            raise FileNotFoundError(f"根目录不存在: {self.root_dir}")
        
        # 检查必需目录
        missing_dirs = []
        for dir_name in self.REQUIRED_DIRECTORIES:
            dir_path = self.root_dir / dir_name
            if not dir_path.exists():
                missing_dirs.append(str(dir_path))
        
        if missing_dirs:
            print(f"警告：缺少目录: {', '.join(missing_dirs)}")
        
        # 检查必需文件
        pose_file = self.root_dir / "pose" / "pose.json"
        calib_file = self.root_dir / "calibration" / "calibration.json"
        
        if not pose_file.exists():
            raise FileNotFoundError(f"缺少必需的pose文件: {pose_file}")
        if not calib_file.exists():
            raise FileNotFoundError(f"缺少必需的标定文件: {calib_file}")
        
        # 验证参数
        if self.threshold <= 0:
            raise ValueError(f"点云阈值必须大于0，当前值: {self.threshold}")
        if self.track_min_valid_masks < 1:
            raise ValueError(f"轨迹最少有效mask数量必须至少1，当前值: {self.track_min_valid_masks}")
        
        # 检查推理配置文件
        if not Path(self.config_path).exists():
            print(f"警告：推理配置文件不存在: {self.config_path}")
            print("这可能会导致推理功能无法正常工作")
        
        print(f"配置验证成功 - 点云阈值: {self.threshold}, 最少有效mask: {self.track_min_valid_masks}, 体素大小: {self.voxel_size}")
    
    def _load_timestamps(self) -> List[str]:
        """加载时间戳列表"""
        lidar_dir = self.root_dir / "lidar"
        timestamps = []
        if lidar_dir.exists():
            for file in lidar_dir.glob("*.bin"):
                timestamps.append(file.stem)
        timestamps.sort()
        return timestamps
    
    def _load_timestamps(self) -> List[str]:
        """加载时间戳列表"""
        lidar_dir = self.root_dir / "lidar"
        timestamps: List[str] = []
        if lidar_dir.exists():
            for file in lidar_dir.glob("*.bin"):
                timestamps.append(file.stem)
        timestamps.sort()
        return timestamps
        print(f"推理配置路径: {self.config_path}")
    
    def get_class_id_from_category(self, category: str) -> int:
        """通过category获取class_id"""
        if category is None:
            return 0
        category_lower = category.lower().strip()
        return self.CATEGORY_ID_MAPPING.get(category_lower, 0)
    
    @property
    def camera_names(self) -> List[str]:
        """获取相机名称列表"""
        return self.CAMERA_NAMES.copy()
    
    @property
    def required_directories(self) -> List[str]:
        """获取必需目录列表"""
        return self.REQUIRED_DIRECTORIES.copy()
    
    @property
    def supported_image_formats(self) -> set:
        """获取支持的图像格式"""
        return self.SUPPORTED_IMAGE_FORMATS.copy()