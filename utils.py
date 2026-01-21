"""
通用工具函数模块

包含文件I/O、格式转换、图像处理等工具函数
"""

import json
import numpy as np
import cv2
from typing import Any, Optional
from pathlib import Path


def convert_numpy_types(obj: Any) -> Any:
    """递归转换numpy类型为python原生类型，用于JSON序列化"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    return obj


def save_to_pcd(points: np.ndarray, pcd_file_path: str, dimension: int = 3) -> None:
    """
    保存点云到PCD格式文件
    
    Args:
        points: 点云数据，形状为 (N, dimension)
        pcd_file_path: 保存路径
        dimension: 点的维度，默认为3（x, y, z）
    """
    points = points.reshape(-1, dimension)
    num_points = points.shape[0]
    
    header = (
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        f"WIDTH {num_points}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {num_points}\n"
        "DATA binary\n"
    )
    
    with open(pcd_file_path, "wb") as f:
        f.write(header.encode("utf-8"))
        if num_points > 0:
            points[:, :3].astype(np.float32).tofile(f)


def save_overlay_image(image: np.ndarray, 
                      mask: np.ndarray, 
                      points2d: Optional[np.ndarray], 
                      save_path: str) -> None:
    """
    保存叠加了mask和2D点的图像
    
    Args:
        image: 原始图像 (H, W, 3)
        mask: 二值mask (H, W)
        points2d: 2D点坐标 (N, 2)，可选
        save_path: 保存路径
    """
    overlay_image = image.copy()
    
    # 添加半透明mask
    mask_colored = np.zeros_like(overlay_image)
    mask_colored[mask > 0] = [0, 255, 0]  # 绿色mask
    alpha = 0.3
    overlay_result = overlay_image * (1 - alpha) + mask_colored * alpha
    overlay_result = np.clip(overlay_result, 0, 255).astype(np.uint8)
    
    # 添加2D点
    if points2d is not None and len(points2d) > 0:
        for point in points2d:
            px = int(point[0])
            py = int(point[1])
            if 0 <= px < overlay_result.shape[1] and 0 <= py < overlay_result.shape[0]:
                cv2.circle(overlay_result, (px, py), radius=2, color=(255, 0, 0), thickness=-1)
    
    # 保存图像（转换为BGR格式）
    cv2.imwrite(save_path, cv2.cvtColor(overlay_result, cv2.COLOR_RGB2BGR))


def save_points_binary(points: np.ndarray, file_path: str) -> None:
    """
    保存点云到二进制文件
    
    Args:
        points: 点云数据
        file_path: 保存路径
    """
    with open(file_path, "wb") as f:
        points.astype(np.float32).tofile(f)


def load_points_binary(file_path: str, dimension: int = 3) -> np.ndarray:
    """
    从二进制文件加载点云
    
    Args:
        file_path: 文件路径
        dimension: 点的维度
        
    Returns:
        点云数据
    """
    try:
        points = np.fromfile(file_path, dtype=np.float32)
        if points.size == 0:
            return np.empty((0, dimension), dtype=np.float32)
        return points.reshape(-1, dimension)
    except Exception as e:
        print(f"加载点云文件失败 {file_path}: {e}")
        return np.empty((0, dimension), dtype=np.float32)


def save_json(data: Any, file_path: str, indent: int = 4) -> None:
    """
    保存数据到JSON文件，自动处理numpy类型转换
    
    Args:
        data: 要保存的数据
        file_path: 保存路径
        indent: JSON缩进
    """
    converted_data = convert_numpy_types(data)
    with open(file_path, 'w') as f:
        json.dump(converted_data, f, indent=indent)


def load_json(file_path: str) -> Any:
    """
    从JSON文件加载数据
    
    Args:
        file_path: 文件路径
        
    Returns:
        加载的数据
    """
    with open(file_path, 'r') as f:
        return json.load(f)


def ensure_directory(dir_path: str) -> None:
    """确保目录存在，如果不存在则创建"""
    Path(dir_path).mkdir(parents=True, exist_ok=True)


def linear_interpolate(xs: np.ndarray, ys: np.ndarray, target: float) -> float:
    """线性插值"""
    return float(np.interp(target, xs, ys))