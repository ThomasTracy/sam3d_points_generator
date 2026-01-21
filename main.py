"""
主程序模块

整合所有模块，提供统一的处理接口
"""

import os
import sys
import time
import numpy as np
from pathlib import Path
from typing import Dict, Any

# 设置环境变量避免Qt GUI错误
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

from .config import Config
from .data_loader import DataLoader
from .geometry import GeometryHandler
from .tracking import TrackingManager
from .point_cloud import PointCloudProcessor


class DynamicPointsGenerator:
    """动态点云生成器主类"""
    
    def __init__(self, root_dir: str, threshold: int = 10, track_min_valid_masks: int = 1, 
                 debug_mode: bool = False):
        """
        初始化动态点云生成器
        
        Args:
            root_dir: 数据根目录
            threshold: 点云数量阈值
            track_min_valid_masks: 轨迹最少有效mask数量
            debug_mode: 是否启用debug模式
        """
        # 初始化配置
        self.config = Config(
            root_dir=root_dir,
            threshold=threshold,
            track_min_valid_masks=track_min_valid_masks,
            debug_mode=debug_mode
        )
        
        # 初始化各个模块
        self.data_loader = DataLoader(self.config)
        self.geometry = GeometryHandler(self.config, self.data_loader)
        self.tracking = TrackingManager(self.config, self.data_loader)
        self.point_cloud = PointCloudProcessor(
            self.config, self.data_loader, self.geometry, self.tracking
        )
        
        # 统计信息
        self.stats = {
            "total_frames_processed": 0,
            "frames_with_valid_masks": 0,
            "successful_frames": 0,
            "failed_frames": 0,
        }
        
        print("============================= 数据准备完成 =============================")
    
    def process_single_frame(self, timestamp: str) -> bool:
        """
        处理单个时间戳的数据
        
        Args:
            timestamp: 时间戳
            
        Returns:
            是否处理成功
        """
        try:
            # 处理帧数据，获取有效mask
            valid_masks = self.point_cloud.process_frame(timestamp)
            
            self.stats["total_frames_processed"] += 1
            
            if valid_masks:
                self.stats["frames_with_valid_masks"] += 1
                print(f"时间戳 {timestamp} 处理完成，找到 {len(valid_masks)} 个相机的有效mask")
                
                # 生成动态点云
                print(f"生成动态点云: {timestamp}")
                self.point_cloud.generate_dynamic_points(timestamp, valid_masks)
                
                self.stats["successful_frames"] += 1
                return True
            else:
                # 没有有效mask不算错误
                print(f"时间戳 {timestamp} 没有找到有效mask")
                return True
                
        except Exception as e:
            self.stats["failed_frames"] += 1
            print(f"处理时间戳 {timestamp} 时出错: {e}")
            return False
    
    def process_all_frames(self) -> None:
        """处理所有帧"""
        timestamps = self.data_loader.get_timestamps()
        print(f"开始处理 {len(timestamps)} 帧...")
        
        # 重置统计
        self.stats.update({
            "total_frames_processed": 0,
            "frames_with_valid_masks": 0, 
            "successful_frames": 0,
            "failed_frames": 0,
        })
        
        if self.config.debug_mode:
            print("============================= DEBUG模式 =============================")
            print("从已保存的文件加载数据...")
            self._load_existing_data()
        else:
            # 正常模式：处理每一帧
            for timestamp in timestamps:
                # 可以在这里添加特定时间戳的过滤逻辑
                # if timestamp == "1532402927647951":
                #     print("messi")
                
                self.process_single_frame(timestamp)
        
        # 完成轨迹补全
        self.point_cloud.complete_tracks()
        
        # 打印统计信息
        self.print_statistics()
    
    def print_statistics(self) -> None:
        """打印处理统计信息"""
        print("\n" + "="*50)
        print("处理统计信息")
        print("="*50)
        
        # 帧处理统计
        total_timestamps = len(self.config.timestamps)
        print(f"帧总数: {total_timestamps}")
        print(f"处理的帧数: {self.stats.get('total_frames_processed', 0)}")
        print(f"成功处理的帧数: {self.stats.get('successful_frames', 0)}")
        print(f"包含有效mask的帧数: {self.stats.get('frames_with_valid_masks', 0)}")
        print(f"处理失败的帧数: {self.stats.get('failed_frames', 0)}")
        
        # 轨迹统计
        track_stats = self.tracking.get_track_statistics()
        print(f"\n轨迹统计:")
        print(f"轨迹总数: {track_stats['total_tracks']}")
        print(f"有效轨迹数: {track_stats['valid_tracks']}")
        print(f"完成补全的轨迹数: {track_stats['completed_tracks']}")
        
        # 各相机详细统计
        print("\n各相机轨迹统计:")
        for camera_name, camera_stats in track_stats["camera_stats"].items():
            print(f"  {camera_name}: {camera_stats['total']} 总轨迹, "
                  f"{camera_stats['valid']} 有效轨迹, "
                  f"{camera_stats['completed']} 完成轨迹")
        
        print("="*50)
    
    def _load_existing_data(self) -> None:
        """从debug模式下从已保存的文件加载数据填充track_records"""
        dynamic_points_dir = self.config.root_dir / "dynamic_points"
        
        if not dynamic_points_dir.exists():
            print(f"错误：找不到dynamic_points目录: {dynamic_points_dir}")
            return
        
        loaded_count = 0
        
        # 遍历所有时间戳目录
        for timestamp_dir in dynamic_points_dir.iterdir():
            if not timestamp_dir.is_dir():
                continue
                
            timestamp = timestamp_dir.name
            
            # 遍历所有相机目录
            for camera_dir in timestamp_dir.iterdir():
                if not camera_dir.is_dir():
                    continue
                    
                camera_name = camera_dir.name
                
                # 遍历所有track目录
                for track_dir in camera_dir.iterdir():
                    if not track_dir.is_dir():
                        continue
                        
                    try:
                        track_id = int(track_dir.name)
                    except ValueError:
                        continue
                    
                    # 加载这个track的数据
                    if self._load_track_data(camera_name, track_id, timestamp, track_dir):
                        loaded_count += 1
        
        print(f"DEBUG模式数据加载完成，共加载 {loaded_count} 个track数据")
        
        # 更新统计
        timestamps = list(dynamic_points_dir.iterdir())
        self.stats["total_frames_processed"] = len(timestamps)
        self.stats["successful_frames"] = len(timestamps)
        self.stats["frames_with_valid_masks"] = len(timestamps)
    
    def _load_track_data(self, camera_name: str, track_id: int, timestamp: str, 
                        track_dir: Path) -> bool:
        """加载单个track的数据"""
        try:
            # 检查必要的文件是否存在
            required_files = {
                "dense_points_processed.bin": "dense_points_processed.bin",
                "dense_points_processed.pcd": "dense_points_processed.pcd",
                "real_dynamic_points.bin": "real_dynamic_points.bin",
                "mask.png": "mask.png"
            }
            
            # 先检查是否有插值帧文件
            is_interpolated = (track_dir / "dense_points_processed_fulfilled.bin").exists()
            
            if is_interpolated:
                dense_points_file = "dense_points_processed_fulfilled.bin"
            else:
                dense_points_file = "dense_points_processed.bin"
            
            if not (track_dir / dense_points_file).exists():
                return False
                
            # 加载点云数据
            from .utils import load_points_binary
            dense_points = load_points_binary(str(track_dir / dense_points_file))
            
            # 加载真实点云（如果存在）
            real_points = None
            if (track_dir / "real_dynamic_points.bin").exists():
                real_points = load_points_binary(str(track_dir / "real_dynamic_points.bin"))
            
            # 加载mask（如果存在）
            mask = None
            mask_files = list(track_dir.glob("mask_*.npy"))
            if mask_files:
                mask = np.load(str(mask_files[0]))
            
            # 获取类别id（从文件名推断）
            class_id = 1  # 默认值
            for mask_file in mask_files:
                try:
                    class_id = int(mask_file.stem.split('_')[-1])
                    break
                except (ValueError, IndexError):
                    continue
            
            # 获取类别名
            category = self._get_category_from_class_id(class_id)
            
            # 初始化track record
            entry = {
                "track_id": track_id,
                "category": category,
                "sub_category": None,
                "frame_index": int(timestamp) if timestamp.isdigit() else 0
            }
            
            record = self.tracking.initialize_track_record(camera_name, track_id, entry)
            
            # 填充数据
            record["all_frames"].add(timestamp)
            if mask is not None:
                record["masks"][timestamp] = mask
            record["frame_indices"][timestamp] = entry["frame_index"]
            
            # 根据是否为插值帧决定存储位置
            frame_data = {
                "dense_points_processed": dense_points,
                "class_id": class_id,
                "num_points": len(real_points) if real_points is not None else 0,
                "mask": mask,
            }
            
            if is_interpolated:
                frame_data["is_interpolated"] = True
                frame_data["interpolation_method"] = "trajectory_completion"
            
            if real_points is not None:
                frame_data["points_real"] = real_points
                
            record["valid_frames"][timestamp] = frame_data
            
            # 更新最佳帧（选择点数最多的帧）
            current_best = record.get("best_frame")
            if current_best is None:
                record["best_frame"] = timestamp
            else:
                current_points = record["valid_frames"].get(current_best, {}).get("num_points", 0)
                if frame_data["num_points"] > current_points:
                    record["best_frame"] = timestamp
            
            return True
            
        except Exception as e:
            print(f"加载track数据失败 {camera_name}/{track_id}/{timestamp}: {e}")
            return False
    
    def _get_category_from_class_id(self, class_id: int) -> str:
        """从类别ID获取类别名"""
        for category, cid in self.config.CATEGORY_ID_MAPPING.items():
            if cid == class_id:
                return category
        return "unknown"
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        track_stats = self.tracking.get_track_statistics()
        
        return {
            "frame_stats": self.stats.copy(),
            "track_stats": track_stats,
            "timestamps_count": len(self.data_loader.get_timestamps()),
        }
    
    def get_config(self) -> Config:
        """获取配置对象"""
        return self.config
    
    def get_tracking_manager(self) -> TrackingManager:
        """获取轨迹管理器"""
        return self.tracking
    
    def get_data_loader(self) -> DataLoader:
        """获取数据加载器"""
        return self.data_loader


def main(root_dirs: list = None, threshold: int = 10, track_min_valid_masks: int = 3, 
         debug_mode: bool = False) -> None:
    """
    主函数
    
    Args:
        root_dirs: 数据根目录列表，如果为None则使用默认路径
        threshold: 点云数量阈值
        track_min_valid_masks: 轨迹最少有效mask数量
        debug_mode: 是否启用debug模式
    """
    # 记录开始时间
    start_time = time.time()
    
    if root_dirs is None:
        root_dirs = ["/home/robot/data/vis_all"]
    
    if isinstance(root_dirs, str):
        root_dirs = [root_dirs]
    
    # 处理每个clip目录
    for root_dir in root_dirs:
        root_path = Path(root_dir)
        if not root_path.exists():
            print(f"警告：目录不存在 {root_dir}")
            continue
        
        # 如果是包含多个clip的目录
        clip_dirs = []
        for item in root_path.iterdir():
            if item.is_dir():
                # 检查是否包含必要的子目录
                required_dirs = ["pose", "calibration", "lidar"]
                if all((item / dir_name).exists() for dir_name in required_dirs):
                    clip_dirs.append(str(item))
        
        if clip_dirs:
            # 处理多个clip
            for clip_dir in clip_dirs:
                print(f"\n处理clip: {clip_dir}")
                try:
                    generator = DynamicPointsGenerator(
                        clip_dir, threshold, track_min_valid_masks, debug_mode
                    )
                    generator.process_all_frames()
                    print(f"完成clip处理: {Path(clip_dir).name}")
                except Exception as e:
                    print(f"处理clip {clip_dir} 时出错: {e}")
        else:
            # 单个clip目录
            print(f"\n处理单个目录: {root_dir}")
            try:
                generator = DynamicPointsGenerator(
                    root_dir, threshold, track_min_valid_masks, debug_mode
                )
                generator.process_all_frames()
                print(f"完成目录处理: {Path(root_dir).name}")
            except Exception as e:
                print(f"处理目录 {root_dir} 时出错: {e}")
    
    # 计算并显示总耗时
    end_time = time.time()
    total_duration = end_time - start_time
    
    print("\n所有处理完成！")
    print(f"总耗时: {total_duration:.2f} 秒 ({total_duration/60:.2f} 分钟)")


if __name__ == "__main__":
    main()


# 用法
# python points_generator/run_generator.py \
#     --root_dirs /path/clip1 /path/clip2 \
#     --threshold 15 \
#     --track_min_valid_masks 3 \
#     --verbose