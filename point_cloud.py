"""
点云处理和生成模块

处理点云生成、配准、插值等核心算法
"""

import os
import sys
import logging
import numpy as np
import cv2
import open3d as o3d
from pathlib import Path

# 设置日志级别，隐藏INFO级别的日志
logging.getLogger('sam3d_objects').setLevel(logging.INFO)

# 如果使用loguru，也设置其日志级别
try:
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="INFO")
except ImportError:
    pass
from typing import Dict, List, Any, Optional, Tuple
from scipy.spatial.transform import Rotation as R, Slerp

# 导入推理模块（保持原有依赖）
import sys
from pathlib import Path

# 添加notebook路径到sys.path
current_dir = Path(__file__).parent.parent
notebook_path = current_dir / "notebook"
if str(notebook_path) not in sys.path:
    sys.path.append(str(notebook_path))

try:
    from inference import Inference  # noqa: E402
    from .pair_dynamic_points import align_two_point_clouds  # noqa: E402
except ImportError as e:
    print(f"警告：无法导入推理模块: {e}")
    print(f"请确保notebook目录存在并包含inference.py和pair_dynamic_points.py")
    # 创建占位符类以避免导入错误
    class Inference:
        def __init__(self, config_path, compile=False):
            self.config_path = config_path
            self.compile = compile
            print("使用占位符Inference类")
        
        def __call__(self, image, mask_binary, seed=42):
            print("占位符inference方法被调用")
            return None
    
    def align_two_point_clouds(image_shape, points_real, points_dense, calib_real, calib_dense):
        print("占位符align_two_point_clouds函数被调用")
        return None, None

from .config import Config
from .utils import (save_overlay_image, save_points_binary, save_to_pcd, 
                    save_json, ensure_directory, linear_interpolate)


class PointCloudProcessor:
    """点云处理器"""
    
    def __init__(self, config: Config, data_loader, geometry_handler, tracking_manager):
        """
        初始化点云处理器
        
        Args:
            config: 配置对象
            data_loader: 数据加载器
            geometry_handler: 几何处理器
            tracking_manager: 轨迹管理器
        """
        self.config = config
        self.data_loader = data_loader
        self.geometry = geometry_handler
        self.tracking = tracking_manager
        
        # 初始化推理引擎
        self.inference = Inference(config.config_path, compile=False)
        
        print("点云处理器初始化完成")
    
    def process_frame(self, timestamp: str) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
        """
        处理单帧数据
        
        Args:
            timestamp: 时间戳
            
        Returns:
            有效的mask数据
        """
        # 1. 加载和预处理点云（lidar_front坐标系）
        points = self.data_loader.load_point_cloud(timestamp)[:, :3]
        
        # 2. 将点云从lidar_front转换到ego坐标系
        # points_in_range和remove_ego_points需要在ego坐标系下执行
        lidar_to_ego_rotation, lidar_to_ego_translation = self.geometry.get_lidar_to_ego_transform()
        points_ego = self.geometry.transform_points(points, lidar_to_ego_rotation, lidar_to_ego_translation)
        
        # 3. 在ego坐标系下进行范围筛选和去除ego点
        points_in_range_ego = self.geometry.points_in_range(points_ego)
        points_without_ego = self.geometry.remove_ego_points(points_in_range_ego)
        
        # 4. 处理每个相机的数据（点云保持在ego坐标系，projection方法会处理坐标转换）
        valid_masks: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        
        for camera_name in self.config.camera_names:
            camera_masks = self._process_camera_frame(
                camera_name, timestamp, points_without_ego
            )
            if camera_masks:
                valid_masks[camera_name] = camera_masks
        
        # 5. 如果有有效的mask，保存full_points（保持与原始实现一致）
        if valid_masks:
            save_root_timestamp = self.config.root_dir / "dynamic_points" / timestamp
            ensure_directory(str(save_root_timestamp))
            
            full_points_save_path = save_root_timestamp / "full_points.bin"
            if not full_points_save_path.exists():
                save_points_binary(points_without_ego, str(full_points_save_path))
            
            full_points_save_path_pcd = save_root_timestamp / "full_points.pcd"
            if not full_points_save_path_pcd.exists():
                save_to_pcd(points_without_ego, str(full_points_save_path_pcd))
        
        return valid_masks
    
    def _process_camera_frame(self, camera_name: str, timestamp: str, 
                             points_without_ego: np.ndarray) -> Dict[str, List[Dict[str, Any]]]:
        """
        处理单个相机的帧数据
        
        Args:
            camera_name: 相机名称
            timestamp: 时间戳
            points_without_ego: 预处理后的点云（ego坐标系）
            
        Returns:
            有效的mask数据
        """
        # 获取跟踪条目
        mask_entries = self.tracking.get_tracking_entries(camera_name, timestamp)
        if not mask_entries:
            return {}
        
        # 加载图像
        image = self.data_loader.load_image(camera_name, timestamp)
        if image is None:
            return {}
        
        # 获取相机标定
        cam_calib = self.geometry.get_calibration(camera_name)
        camera_matrix = cam_calib.get("camera_matrix")
        distortion_coeffs = cam_calib.get("distortion_coeffs")
        lidar2cam_rotation = cam_calib.get("lidar2cam_rotation")
        lidar2cam_translation = cam_calib.get("lidar2cam_translation")
        camera_to_lidar = cam_calib.get("camera_to_lidar", np.eye(4))
        camera_to_ego = cam_calib.get("camera_to_ego", np.eye(4))
        is_fisheye = cam_calib.get("is_fisheye", True)
        
        # 投影点云到图像
        image_shape = np.array([image.shape[1], image.shape[0]])
        points2d, valid_mask = self.geometry.projection(
            points_without_ego,
            image_shape=image_shape,
            camera_matrix=camera_matrix,
            distortion_coeffs=distortion_coeffs,
            camera_to_ego=camera_to_ego,
        )
        
        # # 可视化投影点（在处理mask之前）
        # if len(points2d) > 0:
        #     vis_image = image.copy()
        #     # 将RGB转换为BGR用于OpenCV绘制
        #     vis_image = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
            
        #     # 在图像上绘制投影点
        #     for point in points2d:
        #         x, y = int(point[0]), int(point[1])
        #         # 绘制小圆点，绿色，半径2
        #         cv2.circle(vis_image, (x, y), 2, (0, 255, 0), -1)
            
        #     # 保存可视化结果
        #     vis_save_root = self.config.root_dir / "dynamic_points" / timestamp / camera_name
        #     ensure_directory(str(vis_save_root))
        #     vis_save_path = vis_save_root / "projection_visualization.png"
        #     cv2.imwrite(str(vis_save_path), vis_image)
        #     input("Press any key to continue...")
        
        valid_points = points_without_ego[valid_mask]
        valid_entries: List[Dict[str, Any]] = []
        
        # 处理每个mask
        for entry in mask_entries:
            # if entry['track_id'] != 0:
            #     continue
            # print("messi")
            processed_entry = self._process_mask_entry(
                entry, image, points2d, valid_points, camera_name, timestamp
            )
            if processed_entry:
                valid_entries.append(processed_entry)
        
        # 返回数据结构与原始实现保持一致
        if valid_entries:
            return {"valid_entries": valid_entries}
        else:
            return {}
    
    def _process_mask_entry(self, entry: Dict[str, Any], image: np.ndarray,
                           points2d: np.ndarray, valid_points: np.ndarray,
                           camera_name: str, timestamp: str) -> Optional[Dict[str, Any]]:
        """
        处理单个mask条目
        
        Args:
            entry: mask条目
            image: 图像数据
            points2d: 2D投影点
            valid_points: 有效3D点
            camera_name: 相机名称
            timestamp: 时间戳
            
        Returns:
            处理后的条目，如果不满足条件返回None
        """
        track_id = entry["track_id"]
        mask = entry["mask"]
        
        # 初始化轨迹记录, 如果不存在则创建，如果存在则更新
        record = self.tracking.initialize_track_record(camera_name, track_id, entry)
        
        # 更新基本信息
        record["all_frames"].add(timestamp)
        record["masks"][timestamp] = mask
        record["frame_indices"][timestamp] = entry.get("frame_index")
        
        # 筛选mask内的点
        in_mask = self.geometry.filter_points_in_mask(points2d, mask)
        points2d_in_mask = points2d[in_mask]
        valid_dynamic_points = valid_points[in_mask]
        num_points_in_mask = int(np.sum(in_mask))
        
        # 获取类别ID
        class_id = self.config.get_class_id_from_category(entry.get("category"))
        
        # 检查点数是否满足阈值
        if num_points_in_mask < self.config.threshold and num_points_in_mask > 0:
            # 记录无效帧（与原始实现一致）
            record["invalid_frames"][timestamp] = {
                "num_points": num_points_in_mask,
                "num_points": num_points_in_mask,
                "points2d_in_mask": points2d_in_mask,
                "class_id": class_id,
            }
            return None
        
        if num_points_in_mask == 0:
            return None
        
        # 保存候选帧数据
        record["candidate_valid_frames"][timestamp] = {
            "points_real": valid_dynamic_points,
            "num_points": num_points_in_mask,
            "points2d_in_mask": points2d_in_mask,
            "class_id": class_id,
        }
        
        # 保存文件
        self._save_frame_data(
            camera_name, track_id, timestamp, valid_dynamic_points,
            mask, image, points2d_in_mask, class_id
        )
        
        return {
            "instance_id": track_id,
            "mask": mask,
            "class_id": class_id,
            "points_real": valid_dynamic_points,
            "num_points": num_points_in_mask,
            "points2d": points2d_in_mask,
            "category": entry.get("category"),
            "sub_category": entry.get("sub_category"),
            "camera_name": camera_name,
            "timestamp": timestamp,
            "frame_index": entry.get("frame_index"),
        }
    
    def _save_frame_data(self, camera_name: str, track_id: int, timestamp: str,
                        points: np.ndarray, mask: np.ndarray, image: np.ndarray,
                        points2d: np.ndarray, class_id: int) -> None:
        """保存帧数据到文件"""
        save_root = self.config.root_dir / "dynamic_points" / timestamp / camera_name / str(track_id)
        ensure_directory(str(save_root))
        
        # 保存真实动态点
        save_points_binary(points, str(save_root / "real_dynamic_points.bin"))
        save_to_pcd(points, str(save_root / "real_dynamic_points.pcd"))
        
        # 保存mask
        mask_normalized = np.where(mask > 0, 255, 0).astype(np.uint8)
        cv2.imwrite(str(save_root / "mask.png"), mask_normalized)
        np.save(str(save_root / f"mask_{class_id}.npy"), mask)
        
        # 保存overlay图像
        save_overlay_image(image, mask, points2d, str(save_root / "image_mask_overlay.png"))
    
    def generate_dynamic_points(self, timestamp: str, 
                               valid_masks: Dict[str, Dict[str, List[Dict[str, Any]]]]) -> None:
        """
        生成动态点云
        
        Args:
            timestamp: 时间戳
            valid_masks: 有效的mask数据
        """
        for camera_name, data in valid_masks.items():
            entries = data.get("valid_entries", [])
            for entry in entries:
                    try:
                        self._generate_single_dynamic_points(
                            camera_name, timestamp, entry
                        )
                    except Exception as e:
                        print(f"生成动态点云失败 {camera_name}/{timestamp}/{entry['instance_id']}: {e}")
    
    def _generate_single_dynamic_points(self, camera_name: str, timestamp: str, 
                                       entry: Dict[str, Any]) -> None:
        """生成单个实例的动态点云"""
        instance_id = entry["instance_id"]
        mask = entry["mask"]
        class_id = entry["class_id"]
        points_real = entry["points_real"]
        num_points = entry["num_points"]
        
        # 加载图像
        image = self.data_loader.load_image(camera_name, timestamp)
        if image is None:
            print(f"无法加载图像: {camera_name}/{timestamp}")
            return False
        
        # 准备mask
        mask_binary = (mask > 0).astype(np.uint8)
        if mask_binary.sum() == 0:
            print(f"时间戳 {timestamp}, 相机 {camera_name}, 实例 {instance_id}: mask为空，跳过推理")
            return False
        
        # 使用推理模型生成稠密点云
        try:
            output = self.inference(image, mask_binary, seed=42)
            if output is None or "gs" not in output:
                print(f"时间戳 {timestamp}, 相机 {camera_name}, 实例 {instance_id}: SAM3D推理失败")
                return False
            
            points_dense = output["gs"].get_xyz.detach().cpu().numpy()
            
            # 验证生成的点云质量
            if len(points_dense) < 100:  # 密集点云应该有足够的点
                print(f"警告：时间戳 {timestamp}, 相机 {camera_name}, 实例 {instance_id}: 生成的点云过少 ({len(points_dense)} 点)")
            
        except Exception as e:
            print(f"时间戳 {timestamp}, 相机 {camera_name}, 实例 {instance_id}: SAM3D推理异常: {e}")
            return False
        
        if points_dense is None or len(points_dense) == 0:
            print(f"推理生成点云为空: {camera_name}/{timestamp}/{instance_id}")
            return False
        
        # 保存数据
        save_root = self.config.root_dir / "dynamic_points" / timestamp / camera_name / str(instance_id)
        ensure_directory(str(save_root))
        
        print(f"时间戳 {timestamp}, 相机 {camera_name}, track {instance_id}: 生成稠密点云成功")

        # 提取推理结果
        rotation = output.get("rotation").cpu().numpy().flatten()
        translation = output.get("translation").cpu().numpy().flatten()
        scale = output.get("scale").cpu().numpy().flatten()
        intrinsics = output.get("intrinsics")
        K = intrinsics.cpu().numpy()
        intrinsics_data = {
            "fx": float(K[0, 0]),
            "fy": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
        }
        
        # 获取相机标定
        cam_calib = self.geometry.get_calibration(camera_name)
        camera_matrix = cam_calib.get("camera_matrix")
        camera_to_ego_rotation = cam_calib.get("cam2ego_rotation")
        camera_to_ego_translation = cam_calib.get("cam2ego_translation")
        camera_to_ego = cam_calib.get("camera_to_ego", np.eye(4))
        distortion_coeffs = cam_calib.get("distortion_coeffs", None)
        
        # 保存标定信息
        calib_real = {
            "rotation": camera_to_ego_rotation,
            "translation": camera_to_ego_translation,
            "intrinsic": camera_matrix,
            "camera_to_ego": camera_to_ego,
            "distortion_coeffs": distortion_coeffs,
        }
        
        calib_dense = {
            "rotation": rotation,
            "translation": translation,
            "intrinsic": intrinsics_data,
            "scale": scale,
        }
        
        # 转换numpy类型以便JSON序列化
        def convert_numpy_types(obj):
            if isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(v) for v in obj]
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            else:
                return obj
        
        calib_dense_converted = convert_numpy_types(calib_dense)
        calib_real_converted = convert_numpy_types(calib_real)
        
        save_json(calib_dense_converted, str(save_root / "calib_dense.json"))
        save_json(calib_real_converted, str(save_root / "calib_real.json"))
        
        # 保存稠密点云
        save_points_binary(points_dense, str(save_root / "dense_dynamic_points.bin"))
        save_to_pcd(points_dense, str(save_root / "dense_dynamic_points.pcd"))
        
        # 保存PLY格式
        output["gs"].save_ply(str(save_root / "dense_dynamic_points.ply"))
        
        # 检查点云数量
        if len(points_real) < 3 or len(points_dense) < 3:
            print(f"点云数量不足进行配准: real={len(points_real)}, dense={len(points_dense)}")
            return False
        
        # 点云配准
        try:
            image = self.data_loader.load_image(camera_name, timestamp)
            if image is None:
                return False
                
            result = align_two_point_clouds(
                image.shape, points_real, points_dense, calib_real, calib_dense
            )
            
            if result is None or result[0] is None:
                print(f"点云配准失败: {camera_name}/{timestamp}/{instance_id}")
                return False
            
            # 解包配准结果，包含变换信息
            if len(result) == 3:
                dense_point_processed, points_camera_coord, alignment_info = result
            else:
                # 兼容旧版本
                dense_point_processed, points_camera_coord = result
                alignment_info = None
            
            # 如果有配准变换信息，更新calib_dense并重新保存
            if alignment_info is not None:
                calib_dense.update({
                    "alignment_rotation": alignment_info["rotation"],
                    "alignment_translation": alignment_info["translation"],
                    "alignment_scale": alignment_info["scale"],
                    "cam_to_ego_matrix": alignment_info["cam_to_ego"]
                })
                
                # 重新保存更新后的配准信息
                calib_dense_converted = convert_numpy_types(calib_dense)
                save_json(calib_dense_converted, str(save_root / "calib_dense.json"))
            
            # 对稠密点云进行体素降采样
            original_count = len(dense_point_processed)
            try:
                # 创建open3d点云对象
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(dense_point_processed)
                
                # 体素降采样
                pcd_downsampled = pcd.voxel_down_sample(voxel_size=self.config.voxel_size)
                dense_point_processed = np.asarray(pcd_downsampled.points)
                
                downsampled_count = len(dense_point_processed)
                print(f"体素降采样: {original_count} -> {downsampled_count} 点 (voxel_size={self.config.voxel_size})")
                
            except Exception as downsample_error:
                print(f"降采样失败，使用原始点云: {downsample_error}")
            
            # 保存相机坐标系点云
            save_to_pcd(points_camera_coord, str(save_root / "dense_points_camera_coord.pcd"))
            
            # dense_points_processed将在complete_tracks完成后统一保存
            
            # 更新轨迹记录
            record = self.tracking.get_track_record(camera_name, instance_id)
            if record:
                # 准备帧数据
                frame_record = {
                    "points_real": points_real.copy(),
                    "dense_points_processed": dense_point_processed.copy(),
                    "class_id": class_id,
                    "num_points": num_points,
                    "mask": mask,
                    "is_interpolated": False,  # 标记这是真实生成的帧，不是插值的
                }
                
                # 如果有配准信息，添加inliers数量
                if alignment_info is not None and "inliers" in alignment_info:
                    frame_record["alignment_inliers"] = len(alignment_info["inliers"])
                
                record["valid_frames"][timestamp] = frame_record
                
                # 从候选列表中删除
                record["candidate_valid_frames"].pop(timestamp, None)
                
                # 更新最佳帧
                best_frame = record.get("best_frame")
                if best_frame is None:
                    record["best_frame"] = timestamp
                else:
                    prev_points = record["valid_frames"].get(best_frame, {}).get("num_points", 0)
                    if num_points > prev_points:
                        record["best_frame"] = timestamp
                
            return True
        
        except Exception as e:
            print(f"点云配准异常: {camera_name}/{timestamp}/{instance_id}: {e}")

        return False
    
    def complete_tracks(self) -> None:
        """完成轨迹补全"""
        print("============================= 开始轨迹补全 =============================")
        completed_count = 0
        
        for camera_name in self.config.camera_names:
            tracks = self.tracking.get_camera_tracks(camera_name)
            
            for track_id, record in tracks.items():
                # if track_id != 8:
                #     continue
                # print("messi")
                try:
                    if self._complete_single_track(camera_name, track_id, record):
                        completed_count += 1
                except Exception as e:
                    print(f"轨迹补全失败 {camera_name}/{track_id}: {e}")
        
        print(f"轨迹补全完成，共完成 {completed_count} 个轨迹")
        
        # 清洗tracking数据，检测重叠
        self._clean_overlapping_tracks()
        
        # 统一保存所有轨迹的点云数据
        self._save_all_dense_points()
    
    def _clean_overlapping_tracks(self) -> None:
        """清洗tracking数据，检测相邻相机间tracks的dense points重叠"""
        print("============================= 开始tracking清洗 =============================")
        
        # 按timestamp收集所有相机的tracks数据
        timestamp_tracks = {}  # {timestamp: {camera_name: [(track_id, dense_points, category, is_interpolated, frame_data), ...]}}
        
        for camera_name in self.config.camera_names:
            tracks = self.tracking.get_camera_tracks(camera_name)
            
            for track_id, record in tracks.items():
                valid_frames = record.get("valid_frames", {})
                # 获取track的category信息
                track_category = record.get("category", "unknown")
                
                for timestamp, frame_data in valid_frames.items():
                    dense_points = frame_data.get("dense_points_processed")
                    if dense_points is None or len(dense_points) == 0:
                        continue
                    
                    is_interpolated = frame_data.get("is_interpolated", False)
                    alignment_inliers = frame_data.get("alignment_inliers", 0)
                    
                    # 初始化timestamp条目
                    if timestamp not in timestamp_tracks:
                        timestamp_tracks[timestamp] = {}
                    
                    # 初始化camera条目
                    if camera_name not in timestamp_tracks[timestamp]:
                        timestamp_tracks[timestamp][camera_name] = []
                    
                    timestamp_tracks[timestamp][camera_name].append((track_id, dense_points, track_category, is_interpolated, alignment_inliers))
        
        # 检测每个timestamp下不同相机间的重叠
        overlap_count = 0
        category_mismatch_count = 0
        to_delete = []  # 存储待删除的条目 [(camera_name, track_id, timestamp), ...]
        
        for timestamp, camera_tracks in timestamp_tracks.items():
            camera_names = list(camera_tracks.keys())
            # if timestamp != '1532402946297085':
            #     continue
            
            # 两两比较不同相机的tracks
            for i in range(len(camera_names)):
                for j in range(i + 1, len(camera_names)):
                    cam1_name = camera_names[i]
                    cam2_name = camera_names[j]

                    # if cam1_name != 'CAM_FRONT' or cam2_name != 'CAM_FRONT_LEFT':
                    #     continue
                    
                    cam1_tracks = camera_tracks[cam1_name]
                    cam2_tracks = camera_tracks[cam2_name]
                    
                    # 检查cam1和cam2之间每个track的重叠
                    for track1_id, points1, category1, is_interpolated1, alignment_inliers1 in cam1_tracks:
                        for track2_id, points2, category2, is_interpolated2, alignment_inliers2 in cam2_tracks:
                            # if track1_id != 0 or track2_id != 4:
                            #     continue
                            
                            # 检查category是否相同，只有相同category才计算重叠率
                            if category1 != category2:
                                category_mismatch_count += 1
                                continue
                            
                            # 计算3D IOU进行重叠检测
                            overlap_ratio = self.geometry.calculate_overlap_ratio(points1, points2)
                            
                            # 如果IOU超过阈值，输出log并处理重叠
                            if overlap_ratio > 0.3: 
                                print(f"⚠️  重叠检测: 时间戳 {timestamp} - {cam1_name}/track_{track1_id}({category1}, fulfilled:{is_interpolated1}) 与 {cam2_name}/track_{track2_id}({category2}, fulfilled:{is_interpolated2}) 重叠率: {overlap_ratio:.3f}")
                                overlap_count += 1
                                
                                # 判断两个track物体的dense_points是否是fulfilled的
                                if is_interpolated1 != is_interpolated2:
                                    # 一个是fulfilled，另一个不是，标记fulfilled的为待删除
                                    if is_interpolated1:
                                        # track1是fulfilled的，标记为待删除
                                        to_delete.append((cam1_name, track1_id, timestamp))
                                        print(f"    → 标记待删除: {cam1_name}/track_{track1_id}/{timestamp} (fulfilled)")
                                    elif is_interpolated2:
                                        # track2是fulfilled的，标记为待删除
                                        to_delete.append((cam2_name, track2_id, timestamp))
                                        print(f"    → 标记待删除: {cam2_name}/track_{track2_id}/{timestamp} (fulfilled)")
                                elif not is_interpolated1 and not is_interpolated2:
                                    # 两个都不是fulfilled的，比较alignment_inliers数量
                                    if alignment_inliers1 < alignment_inliers2:
                                        # track1的inliers较少，标记为待删除
                                        to_delete.append((cam1_name, track1_id, timestamp))
                                        print(f"    → 标记待删除: {cam1_name}/track_{track1_id}/{timestamp} (inliers: {alignment_inliers1} < {alignment_inliers2})")
                                    else:
                                        # track2的inliers较少或者相等的情况下，将track2标记为待删除
                                        to_delete.append((cam2_name, track2_id, timestamp))
                                        print(f"    → 标记待删除: {cam2_name}/track_{track2_id}/{timestamp} (inliers: {alignment_inliers2} < {alignment_inliers1})")
        
        # 统一删除所有待删除的条目
        deleted_count = 0
        if to_delete:
            print(f"\n开始删除 {len(to_delete)} 个重叠的fulfilled帧...")
            
            for camera_name, track_id, timestamp in to_delete:
                try:
                    tracks = self.tracking.get_camera_tracks(camera_name)
                    if track_id in tracks:
                        record = tracks[track_id]
                        valid_frames = record.get("valid_frames", {})
                        
                        if timestamp in valid_frames:
                            # 删除valid_frames中的条目
                            del valid_frames[timestamp]
                            deleted_count += 1
                            print(f"    ✓ 已删除: {camera_name}/track_{track_id}/{timestamp}")
                            
                            # 如果这个track的所有valid_frames都被删除了，也清理其他相关数据
                            if not valid_frames:
                                # 清理completed_frames
                                completed_frames = record.get("completed_frames", set())
                                completed_frames.discard(timestamp)
                                
                                print(f"    ⚠️  track {camera_name}/{track_id} 的所有valid_frames已被清空")
                        
                except Exception as e:
                    print(f"    ✗ 删除失败: {camera_name}/track_{track_id}/{timestamp}: {e}")
        
        print(f"\ntracking清洗完成:")
        print(f"  - 共发现 {overlap_count} 个重叠情况")
        print(f"  - 跳过了 {category_mismatch_count} 个不同category的比较")
        print(f"  - 成功删除了 {deleted_count} 个重叠的fulfilled帧")
    
    def _save_all_dense_points(self) -> None:
        """统一保存所有轨迹的稠密点云数据"""
        print("============================= 开始保存稠密点云 =============================")
        saved_count = 0
        
        for camera_name in self.config.camera_names:
            tracks = self.tracking.get_camera_tracks(camera_name)
            
            for track_id, record in tracks.items():
                valid_frames = record.get("valid_frames", {})
                
                for timestamp, frame_data in valid_frames.items():
                    dense_points = frame_data.get("dense_points_processed")
                    if dense_points is None:
                        continue
                    
                    # 确定保存路径
                    save_root = self.config.root_dir / "dynamic_points" / timestamp / camera_name / str(track_id)
                    ensure_directory(str(save_root))
                    
                    # 根据是否为插值帧决定文件名
                    is_interpolated = frame_data.get("is_interpolated", False)
                    if is_interpolated:
                        bin_filename = "dense_points_processed_fulfilled.bin"
                        pcd_filename = "dense_points_processed_fulfilled.pcd"
                    else:
                        bin_filename = "dense_points_processed.bin"
                        pcd_filename = "dense_points_processed.pcd"
                    
                    try:
                        # 保存为bin和pcd格式
                        dense_float32 = dense_points.astype(np.float32)
                        save_points_binary(dense_float32, str(save_root / bin_filename))
                        save_to_pcd(dense_float32, str(save_root / pcd_filename))
                        saved_count += 1
                        
                    except Exception as e:
                        print(f"保存点云失败 {camera_name}/{track_id}/{timestamp}: {e}")
        
        print(f"稠密点云保存完成，共保存 {saved_count} 个文件")
    
    def _complete_single_track(self, camera_name: str, track_id: int, 
                              record: Dict[str, Any]) -> bool:
        """完成单个轨迹的补全"""
        valid_frames = record.get("valid_frames", {})
        candidate_frames = record.get("candidate_valid_frames", {})
        invalid_frames = record.get("invalid_frames", {})
        
        # 检查是否有足够的有效帧
        if len(valid_frames) < self.config.track_min_valid_masks:
            return False
        
        # 收集需要补全的帧：包括invalid_frames和candidate_valid_frames
        frames_to_complete = {}
        
        # 添加invalid_frames中有点但点数不够的帧
        for timestamp, invalid_data in invalid_frames.items():
            if invalid_data.get("num_points", 0) > 0:  # 只补全有点但点数不够的帧
                frames_to_complete[timestamp] = invalid_data
        
        # 添加candidate_valid_frames中的帧（可能是推理失败的帧）
        for timestamp, candidate_data in candidate_frames.items():
            frames_to_complete[timestamp] = candidate_data
        
        # 如果没有需要补全的帧，直接返回
        if not frames_to_complete:
            return True
        
        # 获取模板帧（最佳帧）
        best_frame = record.get("best_frame")
        if best_frame is None or best_frame not in valid_frames:
            return False
        
        template_frame_data = valid_frames[best_frame]
        template_points = template_frame_data.get("dense_points_processed")
        
        if template_points is None or len(template_points) == 0:
            return False
        
        # 执行轨迹插值补全
        return self._interpolate_track(camera_name, track_id, record, template_points, frames_to_complete)
    
    def _interpolate_track(self, camera_name: str, track_id: int, 
                          record: Dict[str, Any], template_points: np.ndarray, 
                          frames_to_complete: Dict[str, Dict[str, Any]]) -> bool:
        """执行轨迹插值"""
        valid_frames = record.get("valid_frames", {})
        
        # 获取有效帧的时间戳和帧索引
        valid_timestamps = list(valid_frames.keys())
        frame_indices = []
        centers = []
        orientations = []
        
        for ts in valid_timestamps:
            frame_idx = record.get("frame_indices", {}).get(ts)
            if frame_idx is None:
                try:
                    frame_idx = float(int(ts))
                except (TypeError, ValueError):
                    continue
            
            points = valid_frames[ts].get("dense_points_processed")
            if points is None or len(points) == 0:
                continue
            
            # 将ego坐标系的点转换到世界坐标系
            rotation_ego_to_world, translation_ego_to_world = self.geometry.get_ego_to_world_transform(ts)
            world_points = self.geometry.transform_points(points, rotation_ego_to_world, translation_ego_to_world)
            
            # 保存世界坐标系下的点云为pcd文件
            world_points_save_root = self.config.root_dir / "dynamic_points" / ts / camera_name / str(track_id)
            ensure_directory(str(world_points_save_root))
            world_points_pcd_path = world_points_save_root / "dense_points_in_world.pcd"
            if not world_points_pcd_path.exists():
                save_to_pcd(world_points, str(world_points_pcd_path))
            
            frame_indices.append(frame_idx)
            centers.append(world_points.mean(axis=0))  # 在世界坐标系下计算center
            
            # 优先使用配准变换计算方向，失败则回退到PCA方法
            orientation = self._compute_orientation_from_alignment(camera_name, ts, track_id)
            if orientation is None:
                # 回退到PCA方法
                orientation = self._compute_orientation(world_points)
            orientations.append(orientation)
        
        if len(frame_indices) < 2:
            return False
        
        # 转换为numpy数组
        frame_indices = np.array(frame_indices)
        centers = np.array(centers)
        orientations = np.array(orientations)
        
        # 创建旋转插值器
        try:
            rotations = R.from_matrix(orientations)
            slerp = Slerp(frame_indices, rotations) if len(frame_indices) > 1 else None
        except Exception:
            slerp = None
        
        # 计算模板偏移
        best_frame = record.get("best_frame")
        best_points_ego = valid_frames[best_frame]["dense_points_processed"]
        
        # 将模板点云也转换到世界坐标系
        rotation_ego_to_world_best, translation_ego_to_world_best = self.geometry.get_ego_to_world_transform(best_frame)
        best_points_world = self.geometry.transform_points(best_points_ego, rotation_ego_to_world_best, translation_ego_to_world_best)
        best_center_world = best_points_world.mean(axis=0)
        
        template_offsets = best_points_world - best_center_world  # 世界坐标系下的模板偏移
        # 优先使用配准变换计算best frame的方向
        best_orientation = self._compute_orientation_from_alignment(camera_name, best_frame, track_id)
        if best_orientation is None:
            # 回退到PCA方法
            best_orientation = self._compute_orientation(best_points_world)  # 世界坐标系下的方向
        
        # 为每个需要补全的帧生成点云
        for timestamp, frame_data in frames_to_complete.items():
            try:
                self._generate_interpolated_frame(
                    camera_name, track_id, timestamp, frame_data,
                    frame_indices, centers, orientations, slerp,
                    template_offsets, best_orientation, record
                )
            except Exception as e:
                print(f"插值帧生成失败 {camera_name}/{track_id}/{timestamp}: {e}")
        
        return True
    
    def _generate_interpolated_frame(self, camera_name: str, track_id: int, timestamp: str,
                                   frame_data: Dict[str, Any], frame_indices: np.ndarray,
                                   centers: np.ndarray, orientations: np.ndarray, slerp,
                                   template_offsets: np.ndarray, best_orientation: np.ndarray,
                                   record: Dict[str, Any]) -> None:
        """生成插值帧"""
        # 获取目标帧索引
        frame_idx_target = record.get("frame_indices", {}).get(timestamp)
        if frame_idx_target is None:
            try:
                frame_idx_target = float(int(timestamp))
            except (TypeError, ValueError):
                return
        
        # 插值计算中心和方向
        if frame_idx_target <= frame_indices[0]:
            # 在第一帧之前，使用外推
            center_target = centers[0]
            rotation_target_matrix = orientations[0]
            if len(frame_indices) > 1:
                velocity = (centers[1] - centers[0]) / (frame_indices[1] - frame_indices[0])
                dt = frame_idx_target - frame_indices[0]
                center_target = centers[0] + velocity * dt
        elif frame_idx_target >= frame_indices[-1]:
            # 在最后一帧之后，使用外推
            center_target = centers[-1]
            rotation_target_matrix = orientations[-1]
            if len(frame_indices) > 1:
                velocity = (centers[-1] - centers[-2]) / (frame_indices[-1] - frame_indices[-2])
                dt = frame_idx_target - frame_indices[-1]
                center_target = centers[-1] + velocity * dt
        else:
            # 在范围内，使用插值
            try:
                center_target = np.array([
                    linear_interpolate(frame_indices, centers[:, axis], frame_idx_target)
                    for axis in range(3)
                ])
                rotation_target_matrix = slerp([frame_idx_target])[0].as_matrix() if slerp else orientations[0]
            except Exception as e:
                print(f"插值计算失败: {e}，使用最近邻")
                nearest_idx = np.argmin(np.abs(frame_indices - frame_idx_target))
                center_target = centers[nearest_idx]
                rotation_target_matrix = orientations[nearest_idx]
        
        # 变换模板点云
        relative_rotation = rotation_target_matrix @ best_orientation.T
        world_dense_target = (relative_rotation @ template_offsets.T).T + center_target
        
        # 保存插值生成的世界坐标系点云
        world_interpolated_save_root = self.config.root_dir / "dynamic_points" / timestamp / camera_name / str(track_id)
        ensure_directory(str(world_interpolated_save_root))
        world_interpolated_pcd_path = world_interpolated_save_root / "dense_points_fulfilled_in_world.pcd"
        save_to_pcd(world_dense_target, str(world_interpolated_pcd_path))
        
        # 转换到ego坐标系
        rotation_world_to_ego, translation_world_to_ego = self.geometry.get_world_to_ego_transform(timestamp)
        dense_ego = self.geometry.transform_points(
            world_dense_target, rotation_world_to_ego, translation_world_to_ego
        )
        
        # 保存插值结果
        self._save_interpolated_frame(
            camera_name, track_id, timestamp, dense_ego, 
            frame_data, record
        )
    
    def _save_interpolated_frame(self, camera_name: str, track_id: int, timestamp: str,
                               dense_ego: np.ndarray, frame_data: Dict[str, Any],
                               record: Dict[str, Any]) -> None:
        """保存插值帧"""
        save_root = self.config.root_dir / "dynamic_points" / timestamp / camera_name / str(track_id)
        ensure_directory(str(save_root))
        
        # 获取mask和其他信息
        mask = frame_data.get("mask") or record.get("masks", {}).get(timestamp)
        class_id = self.config.get_class_id_from_category(record.get("category"))
        points2d_in_mask = frame_data.get("points2d_in_mask")
        
        if mask is not None:
            # 保存mask
            mask_normalized = np.where(mask > 0, 255, 0).astype(np.uint8)
            if not os.path.exists(str(save_root / "mask.png")):
                cv2.imwrite(str(save_root / "mask.png"), mask_normalized)
                np.save(str(save_root / f"mask_{class_id}.npy"), mask)
            
            # 保存overlay图像
            if not os.path.exists(str(save_root / "image_mask_overlay.png")):
                image = self.data_loader.load_image(camera_name, timestamp)
                if image is not None:
                    save_overlay_image(image, mask, points2d_in_mask, str(save_root / "image_mask_overlay.png"))
        
        # 点云数据将在complete_tracks完成后统一保存
        dense_float32 = dense_ego.astype(np.float32)
        
        # 更新记录 - 将插值生成的帧存储到valid_frames中，但添加标记区分
        # 保留原始的num_points信息（mask内的点数，而不是插值生成的稠密点云总数）
        original_num_points = frame_data.get("num_points", 0)  # 这是原始的num_points_in_mask
        
        record.setdefault("completed_frames", set()).add(timestamp)
        record["valid_frames"][timestamp] = {
            "dense_points_processed": dense_float32,
            "class_id": class_id,
            "num_points": original_num_points,  # 使用原始的num_points_in_mask
            "mask": mask,
            "is_interpolated": True,  # 标记这是插值生成的帧
        }
        
        # 清理候选帧记录
        record.get("candidate_valid_frames", {}).pop(timestamp, None)
        record.get("invalid_frames", {}).pop(timestamp, None)
    
    def _compute_orientation_from_alignment(self, camera_name: str, timestamp: str, 
                                          instance_id: int) -> Optional[np.ndarray]:
        """基于配准变换信息计算世界坐标系下的orientation"""
        try:
            # 加载配准变换信息
            save_root = self.config.root_dir / "dynamic_points" / timestamp / camera_name / str(instance_id)
            calib_dense_path = save_root / "calib_dense.json"
            
            if not calib_dense_path.exists():
                return None
                
            import json
            with open(calib_dense_path, 'r') as f:
                calib_dense = json.load(f)
            
            # 检查是否有配准变换信息
            if "alignment_rotation" not in calib_dense:
                return None
            
            # 获取配准变换矩阵
            alignment_rotation = np.array(calib_dense["alignment_rotation"])
            
            # 获取相机标定信息
            cam_calib = self.geometry.get_calibration(camera_name)
            cam_to_ego_rotation = self.geometry._parse_rotation(cam_calib.get("cam2ego_rotation"))
            
            # 获取ego到世界坐标系的变换
            ego_to_world_rotation, _ = self.geometry.get_ego_to_world_transform(timestamp)
            
            # 计算世界坐标系下的orientation
            # 变换链: alignment -> camera -> ego -> world
            orientation_world = ego_to_world_rotation @ cam_to_ego_rotation @ alignment_rotation
            
            # 确保是右手坐标系
            if np.linalg.det(orientation_world) < 0:
                orientation_world[:, -1] *= -1
                
            return orientation_world
            
        except Exception as e:
            print(f"从配准变换计算orientation失败: {e}")
            return None
    
    def _compute_orientation(self, world_points: np.ndarray, 
                           reference_orientation: Optional[np.ndarray] = None) -> np.ndarray:
        """计算点云的主方向（PCA方法，作为fallback）"""
        if world_points is None or world_points.shape[0] < 3:
            return np.eye(3) if reference_orientation is None else reference_orientation
        
        # 中心化点云
        centered = world_points - world_points.mean(axis=0)
        
        # 计算协方差矩阵
        cov = centered.T @ centered
        if np.allclose(cov, 0, atol=1e-8):
            return np.eye(3) if reference_orientation is None else reference_orientation
        
        # 特征值分解
        try:
            eigen_values, eigen_vectors = np.linalg.eigh(cov)
        except np.linalg.LinAlgError:
            print("警告：协方差矩阵特征值分解失败，使用默认方向")
            return np.eye(3) if reference_orientation is None else reference_orientation
        
        # 按特征值大小排序
        order = np.argsort(eigen_values)[::-1]
        orientation = eigen_vectors[:, order]
        
        # 确保是右手坐标系
        if np.linalg.det(orientation) < 0:
            orientation[:, -1] *= -1
        
        return orientation