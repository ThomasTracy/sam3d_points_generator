# Points Generator

基于 SAM3D 的智能动态点云生成器，提供高效的 3D 对象点云处理和生成能力。

## 概述

Points Generator 是一个专门用于处理动态场景中 3D 对象点云的 Python 模块。它整合了先进的点云对齐、冲突检测和几何变换算法，能够从多视角数据中生成高质量的动态对象点云。

## 依赖项目

本项目基于 [SAM3D](https://github.com/IDEA-Research/SAM-3D) 构建，请先按照 SAM3D 项目说明完成基础环境配置。

## 模块架构

```
points_generator/
├── __init__.py              # 模块初始化和公共接口
├── config.py                # 配置管理和参数验证
├── data_loader.py           # 数据加载和预处理
├── geometry.py              # 几何变换和坐标投影
├── tracking.py              # 轨迹跟踪数据处理
├── point_cloud.py           # 点云处理核心算法
├── pair_dynamic_points.py   # 点云对齐和配准
├── ransac_umeyama.py        # RANSAC 基础变换估计
├── main.py                  # 主程序逻辑
├── run_generator.py         # 命令行入口点
├── utils.py                 # 通用工具函数
└── README.md               # 项目文档
```

## 核心功能

### 🎯 智能点云生成
- **多视角融合**: 从多个视角的图像和点云数据中提取和融合 3D 信息
- **动态对象跟踪**: 基于轨迹数据跟踪动态对象在时间序列中的变化
- **几何一致性**: 确保生成的点云在几何上保持一致性和准确性

### 🔧 先进算法集成
- **点云对齐**: 使用 RANSAC + Umeyama 算法进行鲁棒的点云配准
- **3D 重叠检测**: 多级重叠检测（距离阈值、IOU、点包含）
- **冲突解决**: 智能的点云冲突检测和解决机制
- **插值增强**: 时序帧间插值提高点云密度和连续性

### 📊 完整数据管道
- **数据验证**: 全面的输入数据格式和完整性验证
- **批量处理**: 支持多个场景和对象的批量处理
- **统计分析**: 详细的处理统计和性能指标
- **调试模式**: 支持加载现有数据进行快速调试和测试
- 更好的错误提示

## 快速开始

### 安装要求
- Python 3.8+
- 已配置的 SAM3D 环境
- 必需的 Python 包（见 requirements.txt）

### 基本使用

```bash
# 切换到项目根目录
cd /home/robot/Code/SAM3D_object/sam-3d-objects

# 处理单个场景
python -m points_generator.run_generator --root_dir /home/robot/data/clip0/clip0000

# 批量处理多个场景  
python -m points_generator.run_generator --root_dirs /home/robot/data/clip0/clip0000 /home/robot/data/clip1/clip0001
```

### 编程接口

```python
from points_generator.main import DynamicPointsGenerator

# 创建处理器实例
generator = DynamicPointsGenerator(
    root_dir="/home/robot/data/clip0/clip0000",
    threshold=10,  # 最小点云数量阈值
    track_min_valid_masks=3,  # 最小有效轨迹数
    debug_mode=False  # 是否启用调试模式
)

# 执行完整处理流程
generator.process_all_frames()

# 获取处理统计信息
stats = generator.get_statistics()
```

## 配置选项

### 核心参数

| 参数名 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `threshold` | int | 10 | 点云数量阈值，低于此数量的对象将被忽略 |
| `track_min_valid_masks` | int | 3 | 轨迹补全所需的最小有效 mask 数量 |
| `point_range` | list | [-10,-15,-1,20,15,2] | 有效点云范围 [x_min,y_min,z_min,x_max,y_max,z_max] |
| `debug_mode` | bool | False | 调试模式，跳过重复计算直接加载现有结果 |

### 高级算法参数

| 参数名 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `distance_threshold` | float | 0.5 | 3D 重叠检测的距离阈值（米） |
| `iou_threshold` | float | 0.3 | 3D IOU 重叠检测阈值 |
| `inlier_threshold` | float | 0.05 | RANSAC 内点距离阈值 |
| `max_iterations` | int | 1000 | RANSAC 最大迭代次数 |

## 数据格式

### 输入目录结构
```
/path_to_input/
├── pose/
│   └── pose.json                    # 相机位姿数据
├── calibration/
│   └── calibration.json             # 相机标定参数
├── lidar/
│   ├── 1532402927647951.bin         # 激光雷达点云（时间戳命名）
│   ├── 1532402928147847.bin
│   └── ...
├── camera/
│   ├── CAM_FRONT/
│   │   ├── 1532402927647951.jpg     # RGB 图像（时间戳命名）
│   │   ├── 1532402928147847.jpg
│   │   └── ...
│   ├── CAM_BACK/
│   ├── CAM_FRONT_LEFT/
│   └── ...
└── mask_dynamic_tracking/
    ├── CAM_FRONT/
    │   ├── track_1.npz              # 轨迹跟踪分割结果
    │   └── track_2.npz
    └── CAM_BACK/
        └── ...
```

### 输出数据结构
```
/path_to_output/
└── dynamic_points/                         # 生成的动态点云目录
    ├── 1532402927647951/                   # 时间戳目录
    │   ├── full_points.bin                 # 完整点云数据
    │   ├── full_points.pcd                 # 完整点云PCD格式
    │   ├── CAM_FRONT/
    │   │   └── 3/                          # 轨迹ID目录
    │   │       ├── real_dynamic_points.bin      # 真实动态点云
    │   │       ├── real_dynamic_points.pcd
    │   │       ├── dense_dynamic_points.bin     # 稠密点云
    │   │       ├── dense_dynamic_points.pcd
    │   │       ├── dense_dynamic_points.ply
    │   │       ├── dense_points_processed.bin   # 处理后点云
    │   │       ├── dense_points_processed.pcd
    │   │       ├── dense_points_in_world.pcd    # 世界坐标点云
    │   │       ├── mask.png                     # 分割mask图像
    │   │       ├── mask_1.npy                   # numpy格式mask
    │   │       ├── image_mask_overlay.png       # 叠加可视化图像
    │   │       ├── calib_real.json             # 真实点云标定参数
    │   │       └── calib_dense.json            # 稠密点云标定参数
    │   └── CAM_FRONT_LEFT/
    │       └── ...
    ├── 1532402928147847/
    │   └── ...
    └── ...
```

## 算法架构

### 核心处理流程

1. **🔍 数据预处理**
   - 加载相机位姿、标定参数和激光雷达数据
   - 解析对象轨迹跟踪结果
   - 验证数据完整性和格式正确性

2. **🎯 动态对象提取**
   - 激光雷达点云坐标变换（lidar → ego → camera）
   - 3D 到 2D 投影匹配分割 mask
   - 提取 mask 区域内的动态点云

3. **🧠 智能点云增强**
   - 集成深度学习模型生成高密度点云
   - RANSAC + Umeyama 算法进行点云配准
   - 多级 3D 重叠检测和冲突解决

4. **⏱️ 时序轨迹补全**
   - 分析轨迹时空连续性
   - 球面线性插值（Slerp）算法补全缺失帧
   - 生成完整的动态对象轨迹序列

### 算法亮点

- **🚀 高效的多级重叠检测**: 距离阈值 → 3D IOU → 点包含检测的层次化处理
- **🎯 鲁棒的点云配准**: RANSAC 算法确保在噪声环境下的稳定配准
- **⚡ 智能冲突解决**: 基于内点数量和配准质量的冲突裁决机制  
- **🔄 时序一致性保证**: 球面插值保持旋转的连续性和平滑性

## 性能优化

### 计算效率
- **向量化运算**: 利用 NumPy 广播机制优化矩阵计算
- **内存管理**: 及时释放大型数组避免内存溢出
- **并行处理**: 支持多进程处理大规模数据集
- **缓存机制**: 调试模式下支持中间结果缓存

### 算法优化
- **早期终止**: RANSAC 达到质量阈值时提前终止
- **自适应阈值**: 根据场景复杂度动态调整参数
- **分层检测**: 从粗粒度到细粒度的重叠检测策略

## 扩展和定制

### 添加新的算法模块
```python
# 创建自定义处理器
from points_generator.point_cloud import PointCloudProcessor

class CustomProcessor(PointCloudProcessor):
    def custom_algorithm(self, points):
        # 实现自定义算法
        return processed_points
```

### 自定义配置
```python
# 修改配置参数
from points_generator.config import Config

config = Config()
config.distance_threshold = 0.3
config.iou_threshold = 0.5
```

## 错误诊断

### 常见问题及解决方案

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| 没有生成点云文件 | 阈值设置过高 | 降低 `threshold` 参数 |
| 点云配准质量差 | RANSAC 参数不当 | 调整 `inlier_threshold` 和 `max_iterations` |
| 内存不足 | 数据量过大 | 启用批处理模式或增加系统内存 |
| 轨迹不连续 | 有效帧数量不足 | 降低 `track_min_valid_masks` 参数 |

### 调试模式
```bash
# 启用详细日志和调试信息
python -m points_generator.run_generator --root_dir /path/data --debug --verbose
```

## 许可证

本项目遵循与 SAM3D 相同的许可证条款。

## 贡献指南

欢迎提交 Issue 和 Pull Request 来改进项目：
1. Fork 项目仓库
2. 创建功能分支
3. 提交更改并添加测试
4. 发起 Pull Request

---

*基于 SAM3D 项目构建 | 专注于动态对象点云处理*
- pyquaternion: 四元数处理
- open3d: 3D数据处理（可选）

## 注意事项

1. 确保输入数据目录结构正确
2. 推理模型需要正确配置和加载
3. 大数据集处理可能需要较长时间
4. 建议在处理前备份重要数据

## 故障排除

### 常见错误

1. **FileNotFoundError**: 检查输入目录结构和必需文件
2. **推理失败**: 检查推理模型配置和依赖
3. **内存不足**: 考虑分批处理或增加系统内存
4. **点云配准失败**: 检查点云质量和数量

### 调试建议

- 使用 `--verbose` 选项获取详细输出
- 检查日志中的错误和警告信息
- 验证输入数据的完整性和正确性
- 根据统计信息调整配置参数
