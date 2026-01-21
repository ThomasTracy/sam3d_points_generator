"""
轨迹跟踪数据处理模块

处理跟踪数据的加载、管理和分析
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import defaultdict

from .config import Config


class TrackingManager:
    """轨迹管理器"""
    
    def __init__(self, config: Config, data_loader):
        """
        初始化轨迹管理器
        
        Args:
            config: 配置对象
            data_loader: 数据加载器
        """
        self.config = config
        self.data_loader = data_loader
        
        # 跟踪数据存储
        self.camera_tracking_entries: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        self.track_records: Dict[str, Dict[int, Dict[str, Any]]] = {
            camera: {} for camera in self.config.camera_names
        }
        
        # 加载跟踪数据
        self._load_tracking_data()
    
    def _load_tracking_data(self) -> None:
        """加载跟踪数据"""
        tracking_root = self.config.root_dir / "mask_dynamic_tracking"
        
        for camera_name in self.config.camera_names:
            entries_by_timestamp: Dict[str, List[Dict[str, Any]]] = {}
            
            # 获取相机帧映射
            frame_map = self.data_loader.get_camera_frame_map(camera_name)
            frame_to_timestamp = frame_map.get("frame_to_timestamp", {})
            
            # 处理跟踪文件
            track_dir = tracking_root / camera_name
            if not track_dir.exists():
                self.camera_tracking_entries[camera_name] = entries_by_timestamp
                continue
            
            # 加载所有track文件
            for track_file in sorted(track_dir.glob("track_*.npz")):
                try:
                    with np.load(str(track_file), allow_pickle=True) as data:
                        if "tracklet" not in data:
                            continue
                        tracklet = data["tracklet"].item()
                except Exception as e:
                    print(f"加载跟踪文件失败 {track_file}: {e}")
                    continue
                
                # 提取跟踪信息
                track_id = int(tracklet.get("track_id", -1))
                if track_id < 0:
                    continue
                
                category = tracklet.get("category")
                sub_category = tracklet.get("sub_category")
                masks_dict = tracklet.get("masks", {})
                
                # 初始化轨迹记录
                record = self.track_records.setdefault(camera_name, {}).setdefault(
                    track_id,
                    {
                        "category": category,
                        "sub_category": sub_category,
                        "all_frames": set(),
                        "masks": {},
                        "frame_indices": {},
                        "candidate_valid_frames": {},
                        "valid_frames": {},
                        "invalid_frames": {},
                        "best_frame": None,
                    },
                )
                
                # 处理每个mask
                for key, mask in masks_dict.items():
                    # 解析帧索引
                    if isinstance(key, str) and key.startswith("t"):
                        try:
                            frame_index = int(key[1:])
                        except ValueError:
                            continue
                    else:
                        try:
                            frame_index = int(key)
                        except Exception:
                            continue
                    
                    # 获取对应的时间戳
                    timestamp = frame_to_timestamp.get(frame_index)
                    if timestamp is None:
                        continue
                    
                    # 处理mask数组
                    mask_array = np.array(mask)
                    if mask_array.ndim == 3:
                        mask_array = mask_array.squeeze()
                    mask_array = mask_array.astype(np.uint8)
                    
                    # 更新记录
                    record["all_frames"].add(timestamp)
                    record["masks"][timestamp] = mask_array
                    record["frame_indices"][timestamp] = frame_index
                    
                    # 创建跟踪条目
                    entry = {
                        "track_id": track_id,
                        "mask": mask_array,
                        "category": category,
                        "sub_category": sub_category,
                        "frame_index": frame_index,
                    }
                    
                    # 添加到对应时间戳
                    if timestamp not in entries_by_timestamp:
                        entries_by_timestamp[timestamp] = []
                    entries_by_timestamp[timestamp].append(entry)
            
            self.camera_tracking_entries[camera_name] = entries_by_timestamp
        
        print(f"跟踪数据加载完成")
        self._print_tracking_statistics()
    
    def _print_tracking_statistics(self) -> None:
        """打印跟踪统计信息"""
        total_tracks = 0
        total_detections = 0
        
        print("\n跟踪数据统计:")
        for camera_name in self.config.camera_names:
            entries = self.camera_tracking_entries.get(camera_name, {})
            camera_tracks = set()
            camera_detections = 0
            
            for timestamp, detections in entries.items():
                for detection in detections:
                    camera_tracks.add(detection["track_id"])
                    camera_detections += 1
            
            total_tracks += len(camera_tracks)
            total_detections += camera_detections
            
            print(f"  {camera_name}: {len(camera_tracks)} 轨迹, {camera_detections} 检测")
        
        print(f"总计: {total_tracks} 轨迹, {total_detections} 检测")
    
    def get_tracking_entries(self, camera_name: str, timestamp: str) -> List[Dict[str, Any]]:
        """
        获取指定相机和时间戳的跟踪条目
        
        Args:
            camera_name: 相机名称
            timestamp: 时间戳
            
        Returns:
            跟踪条目列表
        """
        return self.camera_tracking_entries.get(camera_name, {}).get(timestamp, [])
    
    def initialize_track_record(self, camera_name: str, track_id: int, entry: Dict[str, Any]) -> Dict[str, Any]:
        """
        初始化或获取轨迹记录
        
        Args:
            camera_name: 相机名称
            track_id: 轨迹ID
            entry: 跟踪条目
            
        Returns:
            轨迹记录
        """
        if camera_name not in self.track_records:
            self.track_records[camera_name] = {}
        
        if track_id not in self.track_records[camera_name]:
            self.track_records[camera_name][track_id] = {
                "category": entry.get("category"),
                "sub_category": entry.get("sub_category"),
                "all_frames": set(),
                "masks": {},
                "frame_indices": {},
                "candidate_valid_frames": {},
                "valid_frames": {},
                "invalid_frames": {},
                "best_frame": None,
                "completed_frames": set(),  # 添加原始代码中存在的字段
            }
        
        return self.track_records[camera_name][track_id]
    
    def get_track_record(self, camera_name: str, track_id: int) -> Optional[Dict[str, Any]]:
        """
        获取轨迹记录
        
        Args:
            camera_name: 相机名称
            track_id: 轨迹ID
            
        Returns:
            轨迹记录，如果不存在返回None
        """
        return self.track_records.get(camera_name, {}).get(track_id)
    
    def update_track_record(self, camera_name: str, track_id: int, 
                          timestamp: str, update_data: Dict[str, Any]) -> None:
        """
        更新轨迹记录
        
        Args:
            camera_name: 相机名称
            track_id: 轨迹ID
            timestamp: 时间戳
            update_data: 更新数据
        """
        record = self.get_track_record(camera_name, track_id)
        if record is None:
            return
        
        # 更新帧集合
        record["all_frames"].add(timestamp)
        
        # 更新具体数据
        for key, value in update_data.items():
            if key in record:
                if isinstance(record[key], dict):
                    record[key][timestamp] = value
                else:
                    record[key] = value
    
    def get_valid_tracks(self) -> Dict[str, List[int]]:
        """
        获取有效轨迹（满足最小有效mask数量要求）
        
        Returns:
            每个相机的有效轨迹ID列表
        """
        valid_tracks = {}
        
        for camera_name in self.config.camera_names:
            camera_valid_tracks = []
            tracks = self.track_records.get(camera_name, {})
            
            for track_id, record in tracks.items():
                valid_frames = record.get("valid_frames", {})
                if len(valid_frames) >= self.config.track_min_valid_masks:
                    camera_valid_tracks.append(track_id)
            
            valid_tracks[camera_name] = camera_valid_tracks
        
        return valid_tracks
    
    def get_track_statistics(self) -> Dict[str, Any]:
        """
        获取轨迹统计信息
        
        Returns:
            统计信息字典
        """
        stats = {
            "total_tracks": 0,
            "valid_tracks": 0,
            "completed_tracks": 0,
            "camera_stats": {}
        }
        
        valid_tracks = self.get_valid_tracks()
        
        for camera_name in self.config.camera_names:
            tracks = self.track_records.get(camera_name, {})
            camera_valid = len(valid_tracks.get(camera_name, []))
            camera_completed = sum(
                1 for record in tracks.values()
                if len(record.get("completed_frames", set())) > 0
            )
            
            stats["camera_stats"][camera_name] = {
                "total": len(tracks),
                "valid": camera_valid,
                "completed": camera_completed
            }
            
            stats["total_tracks"] += len(tracks)
            stats["valid_tracks"] += camera_valid
            stats["completed_tracks"] += camera_completed
        
        return stats
    
    def get_all_camera_tracks(self) -> Dict[str, Dict[int, Dict[str, Any]]]:
        """获取所有相机的轨迹记录"""
        return self.track_records
    
    def get_camera_tracks(self, camera_name: str) -> Dict[int, Dict[str, Any]]:
        """获取指定相机的轨迹记录"""
        return self.track_records.get(camera_name, {})