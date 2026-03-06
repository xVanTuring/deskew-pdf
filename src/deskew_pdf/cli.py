"""命令行接口."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from deskew_pdf.pdf_processor import process_pdf
from deskew_pdf.projection import (
    deskew,
    deskew_with_centering,
    deskew_with_crop,
    deskew_with_min_area_rect,
)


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


def is_pdf_file(path: Path) -> bool:
    """检查文件是否为 PDF."""
    return path.suffix.lower() == ".pdf"


def main() -> int:
    """主入口函数."""
    parser = argparse.ArgumentParser(
        description="对图像或 PDF 进行去倾斜处理 (基于投影法)"
    )
    parser.add_argument("input", type=Path, help="输入图像或 PDF 路径")
    parser.add_argument("-o", "--output", type=Path, help="输出路径")
    parser.add_argument(
        "-m",
        "--method",
        choices=["projection", "projection-center", "projection-crop", "min-area"],
        default="projection-crop",
        help="去倾斜方法 (默认: projection-crop, 最小留白)",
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
    parser.add_argument(
        "--padding",
        type=int,
        default=10,
        help="内容边距 (像素，默认: 10)",
    )
    parser.add_argument(
        "--no-center",
        action="store_true",
        help="禁用居中对齐 (仅裁剪到内容)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="PDF 处理分辨率 (默认: 200)",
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
        # 自动生成输出文件名
        stem = args.input.stem
        suffix = args.input.suffix
        if is_pdf_file(args.input):
            output_path = args.input.with_name(f"{stem}_deskewed.pdf")
        else:
            suffix_str = (
                "_deskewed"
                if args.method != "projection-center"
                else "_deskewed_centered"
            )
            output_path = args.input.with_name(f"{stem}{suffix_str}{suffix}")

    if args.verbose:
        print(f"输入: {args.input}")
        print(f"输出: {output_path}")
        print(f"方法: {args.method}")
        if is_pdf_file(args.input):
            print(f"PDF DPI: {args.dpi}")
        if args.method in ("projection", "projection-center", "projection-crop"):
            print(f"角度范围: [{args.min_angle}, {args.max_angle}], 步长: {args.step}")
            print(f"内容边距: {args.padding}px")

    try:
        # 处理 PDF 文件
        if is_pdf_file(args.input):
            # 选择处理方法
            if args.method == "projection":

                def process_func(img):
                    return deskew(
                        img,
                        angle_range=(args.min_angle, args.max_angle),
                        angle_step=args.step,
                    )

            elif args.method == "projection-center":

                def process_func(img):
                    return deskew_with_centering(
                        img,
                        angle_range=(args.min_angle, args.max_angle),
                        angle_step=args.step,
                        padding=args.padding,
                        center_output=True,
                    )

            elif args.method == "projection-crop":

                def process_func(img):
                    return deskew_with_crop(
                        img,
                        angle_range=(args.min_angle, args.max_angle),
                        angle_step=args.step,
                        padding=args.padding,
                    )

            else:  # min-area

                def process_func(img):
                    return deskew_with_min_area_rect(img)

            # 处理 PDF
            _, angles = process_pdf(
                args.input,
                output_path,
                process_func,
                dpi=args.dpi,
                verbose=args.verbose,
            )

            if not args.verbose:
                avg_angle = sum(abs(a) for a in angles) / len(angles) if angles else 0
                print(f"{output_path} (平均: {avg_angle:.2f}°)")

            return 0

        # 处理图像文件
        if args.verbose:
            print("正在加载图像...")
        image = load_image(args.input)
        original_shape = image.shape

        if args.verbose:
            print(f"原始尺寸: {original_shape[1]}x{original_shape[0]}")
            print("正在处理...")

        # 去倾斜
        if args.method == "projection":
            rotated, angle = deskew(
                image,
                angle_range=(args.min_angle, args.max_angle),
                angle_step=args.step,
            )
            result = rotated
        elif args.method == "projection-center":
            result, angle = deskew_with_centering(
                image,
                angle_range=(args.min_angle, args.max_angle),
                angle_step=args.step,
                padding=args.padding,
                center_output=True,
            )
        elif args.method == "projection-crop":
            result, angle = deskew_with_crop(
                image,
                angle_range=(args.min_angle, args.max_angle),
                angle_step=args.step,
                padding=args.padding,
            )
        else:  # min-area
            rotated, angle = deskew_with_min_area_rect(image)
            result = rotated

        # 保存结果
        if args.verbose:
            print(f"检测到的倾斜角度: {angle:.2f}°")
            print(f"输出尺寸: {result.shape[1]}x{result.shape[0]}")
            print("正在保存...")

        save_image(result, output_path)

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
