#!/usr/bin/env python3
"""
动态点云生成器 - 重构版本

使用方法:
    python -m points_generator.run_generator [options]
    
或者直接运行:
    python run_generator.py [options]

示例:
    # 处理单个clip目录
    python run_generator.py --root_dir /path/to/clip --threshold 15 --track_min_valid_masks 3
    
    # 处理包含多个clip的目录
    python run_generator.py --root_dir /path/to/clips_parent --threshold 10
    
    # 处理多个不同的目录
    python run_generator.py --root_dirs /path/to/clip1 /path/to/clip2 --threshold 20
"""

import argparse
import sys
from pathlib import Path

# 添加路径以支持相对导入
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from points_generator.main import main


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="动态点云生成器 - 重构版本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  %(prog)s --root_dir /home/robot/data/vis_all
  %(prog)s --root_dirs /path/clip1 /path/clip2 --threshold 15
  %(prog)s --root_dir /single/clip --track_min_valid_masks 5
        """
    )
    
    # 输入路径参数
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--root_dir",
        type=str,
        help="单个数据根目录路径（可以是单个clip目录或包含多个clip的父目录）"
    )
    input_group.add_argument(
        "--root_dirs", 
        nargs='+',
        help="多个数据根目录路径列表"
    )
    
    # 处理参数
    parser.add_argument(
        "--threshold",
        type=int,
        default=10,
        help="点云数量阈值，低于此数量的mask将被忽略（默认: %(default)s）"
    )
    
    parser.add_argument(
        "--track_min_valid_masks",
        type=int, 
        default=1,
        help="轨迹最少有效mask数量，用于轨迹补全（默认: %(default)s）"
    )
    
    parser.add_argument(
        "--debug_mode",
        action="store_true",
        help="启用debug模式，从已保存的文件加载数据而不重新处理帧"
    )
    
    # 其他选项
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="显示详细输出"
    )
    
    return parser.parse_args()


def main_entry():
    """主入口函数"""
    try:
        # 解析参数
        args = parse_arguments()
        
        # 确定输入目录
        if args.root_dir:
            root_dirs = [args.root_dir]
        else:
            root_dirs = args.root_dirs
        
        # 验证路径存在性
        for root_dir in root_dirs:
            if not Path(root_dir).exists():
                print(f"错误：目录不存在 {root_dir}")
                return 1
        
        # 显示配置信息
        print("动态点云生成器 - 重构版本")
        print("="*50)
        print(f"输入目录: {', '.join(root_dirs)}")
        print(f"点云阈值: {args.threshold}")
        print(f"最少有效mask: {args.track_min_valid_masks}")
        debug_status = "开启" if args.debug_mode else "关闭"
        print(f"Debug模式: {debug_status}")
        print("="*50)
        
        # 运行主程序
        main(
            root_dirs=root_dirs,
            threshold=args.threshold,
            track_min_valid_masks=args.track_min_valid_masks,
            debug_mode=args.debug_mode
        )
        
        print("\n程序执行完成！")
        return 0
        
    except KeyboardInterrupt:
        print("\n程序被用户中断")
        return 1
    except Exception as e:
        print(f"\n程序执行出错: {e}")
        import traceback
        if args.verbose:
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main_entry())