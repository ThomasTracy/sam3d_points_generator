"""
Points Generator - 重构后的动态点云生成器

这是一个重构后的模块化点云生成系统，将原始的generate_dynamic_with_tracking.py
分解为多个独立的功能模块，提高代码的可维护性和可扩展性。

模块结构：
- config.py: 配置和常量管理
- utils.py: 通用工具函数
- data_loader.py: 数据加载和管理
- geometry.py: 几何变换和投影
- tracking.py: 轨迹跟踪数据处理
- point_cloud.py: 点云处理和生成
- main.py: 主程序入口
"""

from .config import Config
from .data_loader import DataLoader
from .geometry import GeometryHandler
from .tracking import TrackingManager
from .point_cloud import PointCloudProcessor
from .main import DynamicPointsGenerator

__all__ = [
    'Config',
    'DataLoader', 
    'GeometryHandler',
    'TrackingManager',
    'PointCloudProcessor',
    'DynamicPointsGenerator'
]

__version__ = "1.0.0"