"""测试居中对齐和裁剪功能."""

import numpy as np

from deskew_pdf.projection import (
    center_content,
    crop_to_content,
    deskew_with_centering,
    find_content_bbox,
)


class TestFindContentBBox:
    """测试内容边界框检测."""

    def test_full_content(self):
        """测试全图有内容的情况."""
        # 白色图像 (100x100)
        binary = np.ones((100, 100), dtype=np.uint8) * 255
        x, y, w, h = find_content_bbox(binary, padding=0)

        # 像素索引 0-99, 所以 width = max - min + 1 = 99 - 0 + 1 = 100
        assert x == 0
        assert y == 0
        assert w == 100
        assert h == 100

    def test_partial_content(self):
        """测试部分内容的情况."""
        binary = np.zeros((100, 100), dtype=np.uint8)
        # 在中心放置一个 20x20 的白色方块
        binary[40:60, 30:70] = 255

        x, y, w, h = find_content_bbox(binary, padding=0)

        assert x == 30
        assert y == 40
        assert w == 40
        assert h == 20

    def test_with_padding(self):
        """测试带边距的边界框."""
        binary = np.zeros((100, 100), dtype=np.uint8)
        binary[50:60, 50:60] = 255

        x, y, w, h = find_content_bbox(binary, padding=10)

        assert x == 40  # 50 - 10
        assert y == 40  # 50 - 10
        assert w == 30  # 10 + 10 + 10
        assert h == 30  # 10 + 10 + 10

    def test_padding_boundary(self):
        """测试边距不超出边界."""
        binary = np.zeros((50, 50), dtype=np.uint8)
        binary[0:10, 0:10] = 255  # 左上角

        x, y, w, h = find_content_bbox(binary, padding=20)

        assert x == 0  # 不能小于 0
        assert y == 0  # 不能小于 0


class TestCropToContent:
    """测试裁剪功能."""

    def test_crop_color_image(self):
        """测试彩色图像裁剪."""
        # 创建测试图像
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        binary = np.zeros((100, 100), dtype=np.uint8)

        # 中心区域为白色
        image[40:60, 30:70] = 255
        binary[40:60, 30:70] = 255

        cropped = crop_to_content(image, binary, padding=0)

        assert cropped.shape == (20, 40, 3)

    def test_crop_auto_binary(self):
        """测试自动计算二值图的裁剪."""
        # 创建有内容的图像
        image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image[20:80, 20:80] = 0  # 黑色方块

        cropped = crop_to_content(image, padding=5)

        # 应该裁剪到黑色方块区域
        assert cropped.shape[0] > 0
        assert cropped.shape[1] > 0


class TestCenterContent:
    """测试居中对齐功能."""

    def test_center_in_square(self):
        """测试将内容居中到正方形画布."""
        # 创建一个 50x30 的图像
        image = np.ones((30, 50, 3), dtype=np.uint8) * 255

        centered = center_content(image)

        # 结果应该是正方形，边长为 max(50, 30) = 50
        assert centered.shape[0] == 50
        assert centered.shape[1] == 50
        assert centered.shape[2] == 3

    def test_center_with_target_size(self):
        """测试指定目标大小的居中."""
        image = np.ones((30, 50, 3), dtype=np.uint8) * 255

        centered = center_content(image, target_size=(200, 200))

        assert centered.shape[0] == 200
        assert centered.shape[1] == 200

    def test_center_grayscale(self):
        """测试灰度图像居中."""
        image = np.ones((40, 60), dtype=np.uint8) * 128

        centered = center_content(image)

        # 结果应该是 60x60
        assert centered.shape[0] == 60
        assert centered.shape[1] == 60

    def test_center_preserves_content(self):
        """测试居中后内容保持不变."""
        # 创建有特定模式的图像
        image = np.zeros((50, 50, 3), dtype=np.uint8)
        image[20:30, 20:30] = 255  # 白色方块

        centered = center_content(image, target_size=(100, 100))

        # 计算居中后的位置
        # offset = (100 - 50) // 2 = 25
        # 白色方块在原图位置 20:30, 在新图位置 25+20=45 : 25+30=55
        offset = (100 - 50) // 2
        start = offset + 20
        end = offset + 30

        # 检查中心区域的白色方块
        assert np.all(centered[start:end, start:end] == 255)


class TestDeskewWithCentering:
    """测试带居中的去倾斜功能."""

    def test_basic_centering(self):
        """测试基本的居中处理."""
        # 创建有水平线条的图像
        image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image[40:45, 20:80] = 0  # 水平黑线

        result, angle = deskew_with_centering(
            image, angle_range=(-5, 5), angle_step=1.0, padding=5
        )

        # 结果应该是正方形
        assert result.shape[0] == result.shape[1]
        assert len(result.shape) == 3

    def test_no_centering(self):
        """测试禁用居中的情况."""
        image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image[40:45, 20:80] = 0

        result, angle = deskew_with_centering(
            image,
            angle_range=(-5, 5),
            angle_step=1.0,
            padding=5,
            center_output=False,
        )

        # 结果应该是裁剪后的矩形
        assert result.shape[0] > 0
        assert result.shape[1] > 0

    def test_detects_angle_correctly(self):
        """测试角度检测仍然正常工作."""
        # 创建略带倾斜的图像
        image = np.ones((100, 100, 3), dtype=np.uint8) * 255

        # 绘制略微倾斜的线条 (模拟 -2° 倾斜)
        for i in range(100):
            y = int(50 + (i - 50) * np.tan(np.radians(-2)))
            if 0 <= y < 100:
                image[y : y + 3, i] = 0

        result, angle = deskew_with_centering(
            image, angle_range=(-5, 5), angle_step=0.5
        )

        # 检测到的角度应该接近 -2°
        assert abs(angle - (-2)) < 2

    def test_preserves_color(self):
        """测试彩色图像处理."""
        # 创建彩色测试图像
        image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image[40:60, 40:60, 0] = 0  # 蓝色通道
        image[40:60, 40:60, 1] = 0  # 绿色通道

        result, _ = deskew_with_centering(image)

        # 检查图像仍然是彩色
        assert result.shape[2] == 3
        # 检查背景是白色
        assert np.all(result[0, 0] == 255)
