"""命令行接口."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from deskew_pdf.projection import deskew, deskew_with_min_area_rect


def load_image(path: Path) -> np.ndarray:
    """加载图像文件.

    Args:
        path: 图像路径

    Returns:
        OpenCV 格式的图像 (BGR)
    """
    # 使用 PIL 支持更多格式，然后转为 OpenCV 格式
    pil_image = Image.open(path)
    # 转换为 RGB
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    # 转为 numpy array (RGB)
    rgb_image = np.array(pil_image)
    # 转为 BGR (OpenCV 格式)
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    return bgr_image


def save_image(image: np.ndarray, path: Path) -> None:
    """保存图像文件.

    Args:
        image: OpenCV 格式的图像 (BGR)
        path: 保存路径
    """
    # BGR -> RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_image)
    pil_image.save(path)


def main() -> int:
    """主入口函数."""
    parser = argparse.ArgumentParser(description="对图像进行去倾斜处理 (基于投影法)")
    parser.add_argument("input", type=Path, help="输入图像路径")
    parser.add_argument("-o", "--output", type=Path, help="输出图像路径")
    parser.add_argument(
        "-m",
        "--method",
        choices=["projection", "min-area"],
        default="projection",
        help="去倾斜方法 (默认: projection)",
    )
    parser.add_argument(
        "--min-angle",
        type=float,
        default=-15,
        help="最小搜索角度 (默认: -15)",
    )
    parser.add_argument(
        "--max-angle",
        type=float,
        default=15,
        help="最大搜索角度 (默认: 15)",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=0.5,
        help="角度搜索步长 (默认: 0.5)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="显示详细信息")

    args = parser.parse_args()

    # 检查输入文件
    if not args.input.exists():
        print(f"错误: 输入文件不存在: {args.input}", file=sys.stderr)
        return 1

    # 确定输出路径
    if args.output:
        output_path = args.output
    else:
        # 自动生成输出文件名: input.png -> input_deskewed.png
        stem = args.input.stem
        suffix = args.input.suffix
        output_path = args.input.with_name(f"{stem}_deskewed{suffix}")

    if args.verbose:
        print(f"输入: {args.input}")
        print(f"输出: {output_path}")
        print(f"方法: {args.method}")

    try:
        # 加载图像
        if args.verbose:
            print("正在加载图像...")
        image = load_image(args.input)

        # 去倾斜
        if args.verbose:
            print("正在处理...")

        if args.method == "projection":
            rotated, angle = deskew(
                image,
                angle_range=(args.min_angle, args.max_angle),
                angle_step=args.step,
            )
        else:
            rotated, angle = deskew_with_min_area_rect(image)

        # 保存结果
        if args.verbose:
            print(f"检测到的倾斜角度: {angle:.2f}°")
            print("正在保存...")

        save_image(rotated, output_path)

        if args.verbose:
            print(f"完成! 已保存到: {output_path}")
        else:
            print(f"{output_path} ({angle:.2f}°)")

        return 0

    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
