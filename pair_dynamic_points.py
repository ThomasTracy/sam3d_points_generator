import numpy as np
import cv2
from PIL import Image
import json
from scipy.spatial.transform import Rotation
from pyquaternion import Quaternion
from scipy.spatial.transform import Rotation as R
from .ransac_umeyama import *

import random


def load_pointcloud_bin(path, dim):
    """加载 .bin 格式点云"""
    points = np.fromfile(path, dtype=np.float32).reshape(-1, dim)
    return points

def to_matrix4x4(rotation, translation=None):
        '''
        将旋转平移矩阵转换成4x4矩阵
        '''
        # 注意此处输入的四元数是什么顺序，是[w, x, y, z]还是[x, y, z, w]
        # pyquatanion中，是[w, x, y, z]
        # scipy.spatial.transform.Rotation.from_quat 中是[x, y, z, w]
        if rotation.shape == (3,):
            rotation = R.from_euler('xyz', rotation, degrees=True).as_matrix()
        elif rotation.shape == (4,):
            rotation = Quaternion(rotation).rotation_matrix
        transformation_matrix = np.eye(4)
        transformation_matrix[:3, :3] = rotation
        transformation_matrix[:3, 3] = translation
        return transformation_matrix

def to_homo_coord(points):
        '''
        将点云转换成齐次坐标
        '''
        return np.hstack((points, np.ones((points.shape[0], 1))))

def projection_real(points_3d, 
                    image_shape=None,
                    camera_matrix=None,
                    distortion_coeffs=None,
                    camera_to_ego_rotation=None,
                    camera_to_ego_translation=None,
                    lidar_to_ego_rotation=None,
                    lidar_to_ego_translation=None):
        points_3d = points_3d[:,:3]
        points_homo = np.hstack((points_3d, np.ones((points_3d.shape[0], 1))))
        if camera_to_ego_rotation is None:
            camera_to_ego_rotation = np.eye(3)
        if camera_to_ego_translation is None:
            camera_to_ego_translation = np.zeros(3)
        if lidar_to_ego_rotation is None:
            lidar_to_ego_rotation = np.eye(3)
        if lidar_to_ego_translation is None:
            lidar_to_ego_translation = np.zeros(3)

        camera_to_ego = to_matrix4x4(camera_to_ego_rotation, camera_to_ego_translation)
        lidar_to_ego = to_matrix4x4(lidar_to_ego_rotation, lidar_to_ego_translation)
        ego_to_camera = np.linalg.inv(camera_to_ego)
        ego_to_lidar = np.linalg.inv(lidar_to_ego)

        # lidar 坐标系到 camera 坐标系
        transform = ego_to_camera @ lidar_to_ego
        points_on_cam_coord = points_homo @ transform.T

        # camera 坐标系 到 image 坐标系
        points_xyz = points_on_cam_coord[:, :3]
        if distortion_coeffs is not None:
            points_on_image = cv2.projectPoints(
                points_xyz,
                np.eye(3),
                np.zeros((3, 1)),
                camera_matrix,
                distortion_coeffs
            )
        else:
            points_on_image = (camera_matrix @ points_xyz.T).T     # 通过相机内参将点云投影到成像平面
        points_on_image[:,0] /= (points_on_image[:,2] + 1e-6)           # 通过深度缩放投影到像素平面
        points_on_image[:,1] /= (points_on_image[:,2] + 1e-6)

        # 筛选有效点，在相机前方，在图像内
        if image_shape is not None:
            valid_mask = (points_xyz[:,2] > 0) & \
                        (points_on_image[:,0] > 0) & (points_on_image[:,0] < image_shape[0]) & \
                        (points_on_image[:,1] > 0) & (points_on_image[:,1] < image_shape[1])
            points_on_image = points_on_image[valid_mask]
        return points_on_image, valid_mask

def project_points_sam3(points_local, R, T, S, fx, fy, cx, cy):
    """
    Project local point cloud to image coordinates.
    
    PyTorch3D transform: P_camera = (P_local * S) @ R + T
    
    Note: SAM-3D uses PyTorch3D camera space where X is flipped 
    relative to image coordinates. Only X needs to be flipped.
    """
    # 0. Mirror X in local space (to match PLY coordinate convention)
    points_local = points_local.copy()
    
    # 1. Scale
    points_scaled = points_local * S
    
    # 2. Rotate (right multiply: points @ R)
    points_rotated = points_scaled @ R
    
    # 3. Translate
    points_camera = points_rotated + T

    
    # 4. Project to image (pinhole camera model)
    # Flip both X and Y to convert from PyTorch3D camera space to image coordinates
    Z = points_camera[:, 2]
    valid_mask = Z > 0.01
    
    u = fx * (-points_camera[:, 0]) / Z + cx  # Flip X
    v = fy * (-points_camera[:, 1]) / Z + cy  # Flip Y
    
    return u, v, Z, valid_mask, points_camera


def quaternion_to_rotation_matrix(quat_wxyz):
    """四元数 (w, x, y, z) 转旋转矩阵"""
    quat_wxyz = np.array(quat_wxyz).flatten()
    # scipy 使用 xyzw 顺序
    quat_xyzw = [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
    r = Rotation.from_quat(quat_xyzw)
    return r.as_matrix()


def zbuffer_filter(u, v, depth):
    """
    对同一组点云进行像素冲突消解
    """
    pixel_map = {}

    for idx in range(len(u)):
        key = (v[idx], u[idx])
        d = depth[idx]

        if key not in pixel_map:
            pixel_map[key] = {"idx": idx, "depth": d}
        else:
            if d < pixel_map[key]["depth"]:
                pixel_map[key] = {"idx": idx, "depth": d}

    return pixel_map


def match_two_pointclouds(mapA, mapB, search_radius=1):
    """
    返回对应点索引对
    search_radius: 对每一个点云A中的点,在其半径search_radius内寻找点云B中落在图片像素的点
                    对范围内所有符合的点,选取depth最小的点
                    这样避免车头的点透过车尾投影到跑图片上造成的误匹配
    """
    matches = []

    for pixel, infoA in mapA.items():
        u_center, v_center = pixel
        best_match = None
        min_depth = float('inf')

        # 遍历搜索半径范围内的所有像素位置
        for du in range(-search_radius, search_radius + 1):
            for dv in range(-search_radius, search_radius + 1):
                search_pixel = (u_center + du, v_center + dv)
                
                # 检查搜索范围内的像素是否在mapB中
                if search_pixel in mapB:
                    infoB = mapB[search_pixel]
                    # 选择深度最小的点（最靠近相机的点）
                    if infoB["depth"] < min_depth:
                        min_depth = infoB["depth"]
                        best_match = (infoA["idx"], infoB["idx"])

        # 如果找到匹配点，则添加到结果中
        if best_match is not None:
            matches.append(best_match)
        

        # if pixel in mapB:
        #     infoB = mapB[pixel]
        #     matches.append((infoA["idx"], infoB["idx"]))

    return matches

# 真实点云
def projA(points, image_shape,
          camera_to_ego_rotation,
          camera_to_ego_translation,
          camera_matrix):
    distortion_coeffs = None
    image_shape_ = np.zeros(2)
    image_shape_[0], image_shape_[1] = image_shape[1], image_shape[0]
    points_2d, valid_mask = projection_real(points, 
                                            image_shape=image_shape_,
                                            camera_matrix=camera_matrix,
                                            distortion_coeffs=distortion_coeffs,
                                            camera_to_ego_rotation=camera_to_ego_rotation,
                                            camera_to_ego_translation=camera_to_ego_translation,
                                            lidar_to_ego_rotation=None,
                                            lidar_to_ego_translation=None)
    camera_to_ego = to_matrix4x4(camera_to_ego_rotation, camera_to_ego_translation)
    ego_to_camera = np.linalg.inv(camera_to_ego)
    lidar_on_camera = to_homo_coord(points)
    lidar_on_camera = lidar_on_camera @ ego_to_camera.T
    points_real_valid = lidar_on_camera[valid_mask][:,:3]   # 此处返回的图像坐标系下的点云
    u = points_2d[:,0]
    v = points_2d[:,1]
    Z = points_2d[:,2]

    return u, v, Z, points_real_valid, camera_to_ego

# 生成的动态点云
def projB(points,
          image_shape,
          rotation,
          translation,
          intrinsic,
          scale):
    point_size = 2

    H, W = image_shape[0], image_shape[1]
    
    # quat = np.array(rotation).flatten()
    # trans = np.array(translation).flatten()
    # scale = np.array(pose["scale"]).flatten()
    quat = rotation.flatten()
    trans = translation.flatten()
    scale = scale.flatten()
    
    R = quaternion_to_rotation_matrix(quat)
    T = trans
    S = scale[0]

    # 相机内参
    if intrinsic is not None:
        fx = intrinsic["fx"] * W
        fy = intrinsic["fy"] * H
        cx = intrinsic["cx"] * W
        cy = intrinsic["cy"] * H
    else:
        print("未找到相机内参，使用默认值")
        fx = fy = W * 0.9
        cx = W / 2
        cy = H / 2

    # 投影
    u, v, Z, valid_mask, points_camera = project_points_sam3(points, R, T, S, fx, fy, cx, cy)
    
    # 过滤有效点
    u_valid = u[valid_mask]
    v_valid = v[valid_mask]
    Z_valid = Z[valid_mask]

    points_valid = points_camera[valid_mask]
    
    in_image = (u_valid >= 0) & (u_valid < W) & (v_valid >= 0) & (v_valid < H)
    u_in = u_valid[in_image]
    v_in = v_valid[in_image]
    Z_in = Z_valid[in_image]

    points_inside = points_valid[in_image]

    return u_in, v_in, Z_in, points_inside, points_camera


def align_two_point_clouds(image_shape, 
                           pointsA, 
                           pointsB,
                           calib_dataA,
                           calib_dataB
                           ):
    '''
    # A -- 真实世界的点云
    # B -- SAM3D 生成的动态点云
    '''


    # 投影
    rotationA = calib_dataA["rotation"]
    translationA = calib_dataA["translation"]
    intrinsicA = calib_dataA["intrinsic"]
    uA, vA, dA, pointsA_valid, camra_to_ego = projA(pointsA, 
                                                    image_shape,
                                                    rotationA,
                                                    translationA,
                                                    intrinsicA)
    
    rotationB = calib_dataB["rotation"]
    translationB = calib_dataB["translation"]
    intrinsicB = calib_dataB["intrinsic"]
    scale = calib_dataB["scale"]
    uB, vB, dB, pointsB_valid, pointsB_full = projB(pointsB,
                                                    image_shape,
                                                    rotationB,
                                                    translationB,
                                                    intrinsicB,
                                                    scale)
    
    # Torch3D 的xy轴要反向！！！！
    pointsB_valid[:, [0,1]] *= -1
    pointsB_full[:, [0,1]] *= -1

    uA_int = np.round(uA).astype(int)
    vA_int = np.round(vA).astype(int)
    # dA_int = np.round(dA).astype(int)

    uB_int = np.round(uB).astype(int)
    vB_int = np.round(vB).astype(int)
    # dB_int = np.round(dB).astype(int)

    # Z-buffer 过滤
    mapA = zbuffer_filter(uA_int, vA_int, dA)
    mapB = zbuffer_filter(uB_int, vB_int, dB)


    # 匹配
    matches = match_two_pointclouds(mapA, mapB)

    # print(matches)
    print(f"匹配点对数量: {len(matches)}")

    # ratio = 0
    # for match in matches:
    #     real_index = match[0]
    #     sam3_index = match[1]
    #     ratio += pointsA_valid[real_index][0] / pointsB_valid[sam3_index][0]
    #     ratio += pointsA_valid[real_index][1] / pointsB_valid[sam3_index][1]
    #     ratio += pointsA_valid[real_index][2] / pointsB_valid[sam3_index][2]
    # ratio_mean = ratio / (len(matches) * 3)

    matched_point_A = []
    matched_point_B = []
    for match in matches:
        matched_point_A.append(pointsA_valid[match[0]])
        matched_point_B.append(pointsB_valid[match[1]])

    matched_point_A = np.array(matched_point_A)
    matched_point_B = np.array(matched_point_B)

    if matched_point_A.shape[0] < 10 | matched_point_B.shape[0] < 10:
        print("点数过少，无法进行匹配")
        return None, None

    # ===== RANSAC + Sim(3) =====
    # 此处的转换关系是从第一个参数转到第二个参数，因此输入参数的顺序要B在前
    R, t, s, inliers = estimate_similarity_transform_ransac(
        matched_point_B,
        matched_point_A,
        max_iterations=3000,
        inlier_threshold=0.05
    )

    if R is None:
        return None, None

    errors = compute_sim3_error(
        matched_point_B[inliers],
        matched_point_A[inliers],
        R, t, s
    )

    pointsB_in_A = (s * (R @ pointsB_full.T).T) + t

    # 将 cam3d object 的点从相机坐标系转换到ego坐标系
    pointsB_on_ego_homo = to_homo_coord(pointsB_in_A)
    pointsB_on_ego = pointsB_on_ego_homo @ camra_to_ego.T
    pointsB_on_ego = pointsB_on_ego[:,:3]

    # 返回配准后的点云、原始点云和配准变换参数
    alignment_info = {
        "rotation": R,
        "translation": t, 
        "scale": s,
        "inliers": inliers,
        "cam_to_ego": camra_to_ego
    }

    return pointsB_on_ego, pointsB_full, alignment_info

