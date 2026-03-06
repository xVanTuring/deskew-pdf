"""PDF 文件处理模块.

提供 PDF 转图片、图片转 PDF、以及完整的 PDF 去倾斜流程.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
from pdf2image import convert_from_path
from PIL import Image


def pdf_to_images(
    pdf_path: Path,
    dpi: int = 200,
    fmt: str = "png",
    output_dir: Path | None = None,
) -> list[Path]:
    """将 PDF 转换为图片序列.

    Args:
        pdf_path: PDF 文件路径
        dpi: 输出图片分辨率 (默认 200)
        fmt: 图片格式 (默认 png)
        output_dir: 临时图片输出目录，为 None 则使用系统临时目录

    Returns:
        图片文件路径列表
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")

    # 使用临时目录或指定目录
    if output_dir is None:
        temp_dir = tempfile.mkdtemp(prefix="deskew_pdf_")
        output_dir = Path(temp_dir)
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    # 转换 PDF 为图片
    images = convert_from_path(
        pdf_path,
        dpi=dpi,
        fmt=fmt,
        output_folder=output_dir,
        paths_only=True,
    )

    return [Path(img) for img in images]


def images_to_pdf(
    image_paths: list[Path],
    output_path: Path,
    resolution: float = 200.0,
) -> Path:
    """将图片序列合并为 PDF.

    Args:
        image_paths: 图片文件路径列表
        output_path: 输出 PDF 路径
        resolution: PDF 分辨率 (DPI)

    Returns:
        输出 PDF 路径
    """
    if not image_paths:
        raise ValueError("图片列表为空")

    # 加载所有图片
    pil_images = []
    for path in image_paths:
        img = Image.open(path)
        # 确保是 RGB 模式 (PDF 不支持 RGBA)
        if img.mode != "RGB":
            img = img.convert("RGB")
        pil_images.append(img)

    # 第一张图片作为基础，其余添加
    first_image = pil_images[0]
    other_images = pil_images[1:] if len(pil_images) > 1 else []

    # 保存为 PDF
    first_image.save(
        output_path,
        "PDF",
        resolution=resolution,
        save_all=True,
        append_images=other_images,
    )

    return output_path


def pil_to_opencv(pil_image: Image.Image) -> np.ndarray:
    """将 PIL 图像转换为 OpenCV 格式 (BGR).

    Args:
        pil_image: PIL 图像

    Returns:
        OpenCV 格式图像 (BGR)
    """
    # PIL 是 RGB，OpenCV 是 BGR
    rgb_image = np.array(pil_image)
    bgr_image = rgb_image[:, :, ::-1].copy()
    return bgr_image


def opencv_to_pil(opencv_image: np.ndarray) -> Image.Image:
    """将 OpenCV 图像转换为 PIL 格式.

    Args:
        opencv_image: OpenCV 格式图像 (BGR)

    Returns:
        PIL 图像 (RGB)
    """
    # BGR -> RGB
    rgb_image = opencv_image[:, :, ::-1]
    return Image.fromarray(rgb_image)


def resize_to_original(
    processed_img: np.ndarray,
    original_size: tuple[int, int],
    background_color: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """将处理后的图像缩放回原始尺寸，保持内容居中.

    Args:
        processed_img: 处理后的图像 (可能经过旋转、裁剪、居中)
        original_size: 原始尺寸 (width, height)
        background_color: 背景颜色

    Returns:
        调整后的图像，尺寸与原始一致
    """
    original_w, original_h = original_size
    h, w = processed_img.shape[:2]

    # 如果尺寸已经一致，直接返回
    if w == original_w and h == original_h:
        return processed_img

    # 计算缩放比例，保持宽高比
    scale_w = original_w / w
    scale_h = original_h / h
    scale = min(scale_w, scale_h)

    # 缩放后的尺寸
    new_w = int(w * scale)
    new_h = int(h * scale)

    # 使用 PIL 进行高质量缩放
    pil_img = opencv_to_pil(processed_img)
    pil_img_resized = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # 创建原始尺寸的画布
    canvas = Image.new("RGB", original_size, background_color)

    # 计算居中位置
    x_offset = (original_w - new_w) // 2
    y_offset = (original_h - new_h) // 2

    # 粘贴缩放后的图像
    canvas.paste(pil_img_resized, (x_offset, y_offset))

    # 转回 OpenCV 格式
    return pil_to_opencv(canvas)


def process_pdf(
    input_pdf: Path,
    output_pdf: Path,
    process_func: Callable[[np.ndarray], tuple[np.ndarray, float]],
    dpi: int = 200,
    verbose: bool = False,
) -> tuple[Path, list[float]]:
    """处理 PDF 文件的完整流程.

    处理后的每页会缩放回原始尺寸，确保输出 PDF 页面大小一致.

    Args:
        input_pdf: 输入 PDF 路径
        output_pdf: 输出 PDF 路径
        process_func: 图像处理函数，接收 OpenCV 图像，返回 (处理后的图像, 角度)
        dpi: 处理分辨率
        verbose: 是否显示详细信息

    Returns:
        (输出 PDF 路径, 每页检测到的角度列表)
    """
    if verbose:
        print(f"正在处理 PDF: {input_pdf}")
        print(f"输出路径: {output_pdf}")
        print(f"DPI: {dpi}")

    # 1. PDF 转图片
    if verbose:
        print("\n步骤 1/3: 将 PDF 转换为图片...")

    with tempfile.TemporaryDirectory(prefix="deskew_pdf_"):
        # 转换 PDF 为图片
        pil_images = convert_from_path(input_pdf, dpi=dpi, fmt="png")

        if verbose:
            print(f"  共 {len(pil_images)} 页")

        # 记录原始尺寸
        original_sizes = [img.size for img in pil_images]
        if verbose:
            print(f"  原始页面尺寸: {original_sizes[0]}")

        # 2. 处理每张图片
        if verbose:
            print("\n步骤 2/3: 对每页进行去倾斜处理...")

        processed_images: list[Image.Image] = []
        angles: list[float] = []

        for i, (pil_img, original_size) in enumerate(zip(pil_images, original_sizes)):
            if verbose:
                print(f"  处理第 {i + 1}/{len(pil_images)} 页...", end=" ")

            # PIL -> OpenCV
            opencv_img = pil_to_opencv(pil_img)

            # 处理图像 (去倾斜、裁剪、居中等)
            processed_img, angle = process_func(opencv_img)
            angles.append(angle)

            # 缩放回原始尺寸
            resized_img = resize_to_original(processed_img, original_size)

            # OpenCV -> PIL
            processed_pil = opencv_to_pil(resized_img)
            # 确保是 RGB 模式
            if processed_pil.mode != "RGB":
                processed_pil = processed_pil.convert("RGB")

            processed_images.append(processed_pil)

            if verbose:
                print(f"角度: {angle:.2f}°, 尺寸: {processed_pil.size}")

        # 3. 合并为 PDF
        if verbose:
            print("\n步骤 3/3: 合并为 PDF...")

        if not processed_images:
            raise ValueError("没有处理任何图像")

        # 验证所有页面尺寸一致
        sizes = [img.size for img in processed_images]
        if len(set(sizes)) > 1:
            if verbose:
                print(f"  警告: 页面尺寸不一致: {set(sizes)}")
        else:
            if verbose:
                print(f"  所有页面尺寸一致: {sizes[0]}")

        # 第一张作为基础
        first_image = processed_images[0]
        other_images = processed_images[1:] if len(processed_images) > 1 else []

        # 保存为 PDF
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        first_image.save(
            output_pdf,
            "PDF",
            resolution=dpi,
            save_all=True,
            append_images=other_images,
        )

    if verbose:
        print(f"\n完成! 已保存到: {output_pdf}")
        avg_angle = sum(abs(a) for a in angles) / len(angles) if angles else 0
        print(f"平均倾斜角度: {avg_angle:.2f}°")

    return output_pdf, angles
