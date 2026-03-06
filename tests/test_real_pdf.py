"""使用真实 PDF 文件测试 deskew 功能."""

from pathlib import Path

import pytest

from deskew_pdf import deskew, deskew_with_centering, process_pdf

TEST_FILE_DIR = Path(__file__).parent / "fixtures"
DESKEW_OUTPUT_DIR = Path(__file__).parent / "output"


class TestRealPdfProcessing:
    """使用真实 PDF 文件测试."""

    def test_pdf_exists(self):
        """测试 PDF 文件存在."""
        pdf_path = TEST_FILE_DIR / "1.pdf"
        if not pdf_path.exists():
            pytest.skip("测试 PDF 文件不存在")
        assert pdf_path.stat().st_size > 0

    def test_process_pdf_first_page_only(self):
        """测试处理 PDF 第一页（快速测试）."""
        pdf_path = TEST_FILE_DIR / "1.pdf"
        if not pdf_path.exists():
            pytest.skip("测试 PDF 文件不存在")

        # 确保输出目录存在
        DESKEW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_pdf = DESKEW_OUTPUT_DIR / "1_first_page_test.pdf"

        # 只处理第一页，使用低 DPI 加快测试
        from pdf2image import convert_from_path

        from deskew_pdf.pdf_processor import opencv_to_pil, pil_to_opencv

        pil_images = convert_from_path(pdf_path, dpi=100, first_page=1, last_page=1)
        assert len(pil_images) == 1

        # 处理第一页
        opencv_img = pil_to_opencv(pil_images[0])
        processed_img, angle = deskew_with_centering(opencv_img)
        processed_pil = opencv_to_pil(processed_img)

        # 保存为 PDF
        processed_pil.save(output_pdf, "PDF", resolution=100.0)

        assert output_pdf.exists()
        print(f"\n处理完成: {output_pdf}, 角度: {angle:.2f}°")

    def test_process_full_pdf(self):
        """测试处理完整 PDF."""
        pdf_path = TEST_FILE_DIR / "1.pdf"
        if not pdf_path.exists():
            pytest.skip("测试 PDF 文件不存在")

        DESKEW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_pdf = DESKEW_OUTPUT_DIR / "1_deskewed.pdf"

        # 处理完整 PDF（使用较低 DPI 加快测试速度）
        result, angles = process_pdf(
            pdf_path,
            output_pdf,
            deskew_with_centering,
            dpi=150,  # 使用 150 DPI 平衡速度和质量
            verbose=True,
        )

        assert result.exists()
        assert len(angles) > 0

        # 统计角度信息
        avg_angle = sum(abs(a) for a in angles) / len(angles)
        max_angle = max(abs(a) for a in angles)
        print("\n处理完成!")
        print(f"  总页数: {len(angles)}")
        print(f"  平均角度: {avg_angle:.2f}°")
        print(f"  最大角度: {max_angle:.2f}°")
        print(f"  输出文件: {result}")

    def test_compare_methods_on_pdf(self):
        """比较不同方法在 PDF 上的效果."""
        pdf_path = TEST_FILE_DIR / "1.pdf"
        if not pdf_path.exists():
            pytest.skip("测试 PDF 文件不存在")

        DESKEW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        # 只处理第一页进行比较
        from pdf2image import convert_from_path

        from deskew_pdf.pdf_processor import opencv_to_pil, pil_to_opencv

        pil_images = convert_from_path(pdf_path, dpi=100, first_page=1, last_page=1)
        opencv_img = pil_to_opencv(pil_images[0])

        # 方法 1: 基础 deskew
        result1, angle1 = deskew(opencv_img)
        opencv_to_pil(result1).save(
            DESKEW_OUTPUT_DIR / "1_pdf_method_basic.pdf", "PDF", resolution=100.0
        )

        # 方法 2: 带居中的 deskew
        result2, angle2 = deskew_with_centering(opencv_img, center_output=True)
        opencv_to_pil(result2).save(
            DESKEW_OUTPUT_DIR / "1_pdf_method_centered.pdf", "PDF", resolution=100.0
        )

        print("\n方法对比:")
        print(f"  基础方法: {angle1:.2f}°")
        print(f"  居中方法: {angle2:.2f}°")

        # 两种方法应该检测出相似的角度
        assert abs(angle1 - angle2) < 5

    def test_pdf_page_size_consistency(self):
        """测试输出 PDF 所有页面尺寸一致."""
        pdf_path = TEST_FILE_DIR / "1.pdf"
        if not pdf_path.exists():
            pytest.skip("测试 PDF 文件不存在")

        DESKEW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_pdf = DESKEW_OUTPUT_DIR / "1_size_consistency_test.pdf"

        # 处理完整 PDF
        result, angles = process_pdf(
            pdf_path,
            output_pdf,
            deskew_with_centering,
            dpi=100,
            verbose=False,
        )

        # 验证输出文件
        assert result.exists()

        # 检查所有页面尺寸是否一致
        from pdf2image import convert_from_path

        output_images = convert_from_path(result, dpi=100)
        sizes = [img.size for img in output_images]

        print("\n页面尺寸检查:")
        print(f"  总页数: {len(sizes)}")
        print(f"  所有尺寸: {sizes}")

        # 所有页面尺寸应该相同
        unique_sizes = set(sizes)
        assert len(unique_sizes) == 1, f"页面尺寸不一致: {unique_sizes}"

        # 验证与原始 PDF 尺寸一致
        original_images = convert_from_path(pdf_path, dpi=100)
        original_sizes = [img.size for img in original_images]

        assert (
            sizes[0] == original_sizes[0]
        ), f"输出尺寸 {sizes[0]} 与原始尺寸 {original_sizes[0]} 不一致"

        print(f"  页面尺寸一致: {sizes[0]}")
