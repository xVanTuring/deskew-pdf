"""测试 PDF 处理功能."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from deskew_pdf.pdf_processor import (
    images_to_pdf,
    opencv_to_pil,
    pil_to_opencv,
    process_pdf,
)
from deskew_pdf.projection import deskew

TEST_FILE_DIR = Path(__file__).parent / "fixtures"


class TestPilOpenCVConversion:
    """测试 PIL 和 OpenCV 格式转换."""

    def test_pil_to_opencv_rgb_image(self):
        """测试 RGB 图像转换."""
        # 创建测试图像
        pil_img = Image.new("RGB", (100, 100), color=(255, 0, 0))  # 红色
        opencv_img = pil_to_opencv(pil_img)

        # OpenCV 是 BGR 格式，所以红色在 BGR 中是 (0, 0, 255)
        assert opencv_img.shape == (100, 100, 3)
        assert opencv_img[50, 50, 2] == 255  # R 通道
        assert opencv_img[50, 50, 0] == 0  # B 通道

    def test_opencv_to_pil_bgr_image(self):
        """测试 BGR 图像转换."""
        # 创建 BGR 图像 (红色在 OpenCV 是 BGR: 0, 0, 255)
        opencv_img = np.zeros((100, 100, 3), dtype=np.uint8)
        opencv_img[:, :, 2] = 255  # 红色通道

        pil_img = opencv_to_pil(opencv_img)

        assert pil_img.mode == "RGB"
        assert pil_img.size == (100, 100)
        assert pil_img.getpixel((50, 50)) == (255, 0, 0)  # RGB 红色

    def test_roundtrip_conversion(self):
        """测试往返转换保持颜色一致."""
        # 创建原始 PIL 图像
        original = Image.new("RGB", (100, 100), color=(128, 64, 32))

        # PIL -> OpenCV -> PIL
        opencv_img = pil_to_opencv(original)
        result = opencv_to_pil(opencv_img)

        assert result.getpixel((50, 50)) == (128, 64, 32)


class TestImagesToPdf:
    """测试图片合并为 PDF."""

    def test_single_image_to_pdf(self, tmp_path):
        """测试单张图片转 PDF."""
        # 创建测试图片
        img_path = tmp_path / "test.png"
        img = Image.new("RGB", (100, 100), color="white")
        img.save(img_path)

        # 转换为 PDF
        output_pdf = tmp_path / "output.pdf"
        result = images_to_pdf([img_path], output_pdf)

        assert result.exists()
        assert result.stat().st_size > 0

    def test_multiple_images_to_pdf(self, tmp_path):
        """测试多张图片转 PDF."""
        img_paths = []
        for i in range(3):
            img_path = tmp_path / f"page_{i}.png"
            img = Image.new("RGB", (100, 100), color=(i * 80, i * 80, i * 80))
            img.save(img_path)
            img_paths.append(img_path)

        output_pdf = tmp_path / "output.pdf"
        result = images_to_pdf(img_paths, output_pdf)

        assert result.exists()

    def test_empty_list_raises_error(self, tmp_path):
        """测试空列表抛出异常."""
        with pytest.raises(ValueError, match="图片列表为空"):
            images_to_pdf([], tmp_path / "output.pdf")


class TestProcessPdf:
    """测试完整的 PDF 处理流程."""

    def create_test_pdf(self, path: Path, num_pages: int = 1):
        """创建测试 PDF 文件."""
        images = []
        for i in range(num_pages):
            # 创建带有水平线的图像 (模拟文档)
            img = Image.new("RGB", (400, 600), color="white")
            # 添加一些黑色线条
            pixels = img.load()
            for x in range(50, 350):
                for y in range(100 + i * 100, 110 + i * 100):
                    if 0 <= y < 600:
                        pixels[x, y] = (0, 0, 0)
            images.append(img)

        # 保存为 PDF
        first = images[0]
        rest = images[1:] if len(images) > 1 else []
        first.save(path, "PDF", resolution=100.0, save_all=True, append_images=rest)

    def test_process_single_page_pdf(self, tmp_path):
        """测试处理单页 PDF."""
        # 创建测试 PDF
        input_pdf = tmp_path / "input.pdf"
        self.create_test_pdf(input_pdf, num_pages=1)

        output_pdf = tmp_path / "output.pdf"

        # 处理 PDF
        result, angles = process_pdf(
            input_pdf,
            output_pdf,
            deskew,
            dpi=100,
            verbose=False,
        )

        assert result.exists()
        assert len(angles) == 1

    def test_process_multi_page_pdf(self, tmp_path):
        """测试处理多页 PDF."""
        input_pdf = tmp_path / "input.pdf"
        self.create_test_pdf(input_pdf, num_pages=3)

        output_pdf = tmp_path / "output.pdf"

        result, angles = process_pdf(
            input_pdf,
            output_pdf,
            deskew,
            dpi=100,
            verbose=False,
        )

        assert result.exists()
        assert len(angles) == 3

    def test_nonexistent_pdf_raises_error(self, tmp_path):
        """测试不存在的 PDF 抛出异常."""
        from pdf2image.exceptions import PDFPageCountError

        with pytest.raises(PDFPageCountError):
            process_pdf(
                tmp_path / "nonexistent.pdf",
                tmp_path / "output.pdf",
                deskew,
            )

    def test_process_pdf_with_different_methods(self, tmp_path):
        """测试不同处理方法."""
        from deskew_pdf.projection import deskew_with_centering

        input_pdf = tmp_path / "input.pdf"
        self.create_test_pdf(input_pdf, num_pages=2)

        output_pdf = tmp_path / "output.pdf"

        result, angles = process_pdf(
            input_pdf,
            output_pdf,
            lambda img: deskew_with_centering(img, center_output=True),
            dpi=100,
            verbose=False,
        )

        assert result.exists()
        assert len(angles) == 2
