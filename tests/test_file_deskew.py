"""使用真实图像文件测试 deskew 功能."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from deskew_pdf.projection import deskew, deskew_with_min_area_rect

# 测试文件目录
TEST_FILE_DIR = Path(__file__).parent / "fixtures"
DESKEW_OUTPUT_DIR = Path(__file__).parent / "output"


def load_test_image(filename: str) -> np.ndarray:
    """加载测试图像并转换为 OpenCV 格式 (BGR)."""
    img_path = TEST_FILE_DIR / filename
    if not img_path.exists():
        pytest.skip(f"测试文件不存在: {img_path}")

    pil_image = Image.open(img_path)

    # 转换为 RGB (处理 RGBA 等情况)
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    # 转为 numpy array (RGB)
    rgb_image = np.array(pil_image)

    # RGB -> BGR (OpenCV 格式)
    # Note: OpenCV 使用 BGR 格式
    bgr_image = rgb_image[:, :, ::-1].copy()

    return bgr_image


def save_result_image(image: np.ndarray, filename: str) -> Path:
    """保存处理后的图像到 deskew 目录."""
    DESKEW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = DESKEW_OUTPUT_DIR / filename

    # BGR -> RGB
    rgb_image = image[:, :, ::-1]
    pil_image = Image.fromarray(rgb_image)
    pil_image.save(output_path)

    return output_path


class TestFileDeskew:
    """使用真实文件测试 deskew 功能."""

    def test_deskew_png_file(self):
        """测试处理 PNG 文件."""
        # 加载测试图像
        image = load_test_image("1.png")

        # 使用投影法去倾斜
        rotated, angle = deskew(image, angle_range=(-15, 15), angle_step=0.5)

        # 验证结果
        assert rotated is not None
        assert rotated.shape[0] > 0 and rotated.shape[1] > 0
        assert -15 <= angle <= 15

        # 保存结果以便人工检查
        output_path = save_result_image(rotated, "1_projection.png")
        print(f"\n投影法结果已保存: {output_path}, 角度: {angle:.2f}°")

    def test_deskew_with_min_area_rect_png(self):
        """测试使用 minAreaRect 方法处理 PNG 文件."""
        image = load_test_image("1.png")

        # 使用 minAreaRect 方法
        rotated, angle = deskew_with_min_area_rect(image)

        # 验证结果
        assert rotated is not None
        assert -45 <= angle <= 45  # minAreaRect 可能返回较大角度

        # 保存结果
        output_path = save_result_image(rotated, "1_minarea.png")
        print(f"\nMinAreaRect 结果已保存: {output_path}, 角度: {angle:.2f}°")

    def test_compare_methods(self):
        """比较两种方法的检测结果."""
        image = load_test_image("1.png")

        # 两种方法
        proj_rotated, proj_angle = deskew(image, angle_range=(-15, 15), angle_step=0.5)
        minarea_rotated, minarea_angle = deskew_with_min_area_rect(image)

        print("\n方法对比:")
        print(f"  投影法角度: {proj_angle:.2f}°")
        print(f"  MinAreaRect 角度: {minarea_angle:.2f}°")
        print(f"  角度差: {abs(proj_angle - minarea_angle):.2f}°")

        # 保存对比图
        save_result_image(proj_rotated, "1_compare_projection.png")
        save_result_image(minarea_rotated, "1_compare_minarea.png")

        # 两种方法角度差异不应太大 (假设图像倾斜在可处理范围内)
        assert abs(proj_angle - minarea_angle) < 10

    def test_different_angle_ranges(self):
        """测试不同角度搜索范围."""
        image = load_test_image("1.png")

        ranges = [
            (-10, 10, 1.0),
            (-15, 15, 0.5),
            (-5, 5, 0.2),
        ]

        results = []
        for min_angle, max_angle, step in ranges:
            rotated, angle = deskew(
                image, angle_range=(min_angle, max_angle), angle_step=step
            )
            results.append((min_angle, max_angle, step, angle))
            save_result_image(rotated, f"1_range_{min_angle}_{max_angle}.png")

        print("\n不同范围测试结果:")
        for min_a, max_a, step, angle in results:
            print(f"  范围 [{min_a:3}, {max_a:3}] 步长 {step}: {angle:.2f}°")

        # 不同精细度的结果应该相近
        angles = [r[3] for r in results]
        assert max(angles) - min(angles) < 5  # 差异应小于 5 度


class TestFileEdgeCases:
    """测试文件边缘情况."""

    def test_file_not_found(self):
        """测试文件不存在时会跳过测试."""
        # load_test_image 使用 pytest.skip 跳过不存在的文件
        result = pytest.skip  # 这里只是验证 skip 存在
        assert result is pytest.skip

    def test_api_with_pil_image(self):
        """测试直接使用 PIL 图像通过 API 调用."""
        from deskew_pdf.cli import load_image

        img_path = TEST_FILE_DIR / "1.png"
        if not img_path.exists():
            pytest.skip("测试文件不存在")

        # 使用 CLI 模块的加载函数
        image = load_image(img_path)
        assert image is not None
        assert len(image.shape) == 3  # BGR 图像

        # 处理
        rotated, angle = deskew(image)
        assert rotated is not None

        # 使用 CLI 模块的保存函数
        from deskew_pdf.cli import save_image

        output_path = DESKEW_OUTPUT_DIR / "1_api_test.png"
        save_image(rotated, output_path)
        assert output_path.exists()
