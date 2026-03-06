"""基于投影法的图像去倾斜实现."""

from __future__ import annotations

import cv2
import numpy as np


def find_content_bbox(
    binary: np.ndarray, padding: int = 10
) -> tuple[int, int, int, int]:
    """找到内容的边界框.

    使用投影找到非零像素的边界，返回内容区域的坐标.

    Args:
        binary: 二值化图像 (文字为白色)
        padding: 边界框的边距 (像素)

    Returns:
        (x, y, w, h): 边界框坐标
    """
    # 找到所有非零像素的坐标
    coords = np.column_stack(np.where(binary > 0))

    if len(coords) == 0:
        # 没有内容，返回整个图像
        h, w = binary.shape[:2]
        return (0, 0, w, h)

    # 计算边界框
    y_coords = coords[:, 0]
    x_coords = coords[:, 1]

    y_min = max(0, int(y_coords.min()) - padding)
    y_max = min(binary.shape[0], int(y_coords.max()) + padding)
    x_min = max(0, int(x_coords.min()) - padding)
    x_max = min(binary.shape[1], int(x_coords.max()) + padding)

    # +1 因为 x_max 和 y_max 是包含的，但切片结束位置是排他的
    return (x_min, y_min, x_max - x_min + 1, y_max - y_min + 1)


def crop_to_content(
    image: np.ndarray, binary: np.ndarray | None = None, padding: int = 10
) -> np.ndarray:
    """裁剪图像到内容区域.

    Args:
        image: 输入图像
        binary: 二值化图像 (如果为 None，则自动计算)
        padding: 边距 (像素)

    Returns:
        裁剪后的图像
    """
    if binary is None:
        binary = preprocess_image(image)

    x, y, w, h = find_content_bbox(binary, padding)
    return image[y : y + h, x : x + w]


def center_content(
    image: np.ndarray,
    target_size: tuple[int, int] | None = None,
    background_color: tuple[int, ...] = (255, 255, 255),
) -> np.ndarray:
    """将内容居中放置在画布上.

    Args:
        image: 输入图像
        target_size: 目标画布大小 (width, height)，为 None 则使用正方形画布
        background_color: 背景颜色

    Returns:
        居中后的图像
    """
    h, w = image.shape[:2]
    channels = image.shape[2] if len(image.shape) == 3 else 1

    # 如果没有指定目标大小，使用最大边长的正方形
    if target_size is None:
        max_size = max(w, h)
        target_w = target_h = max_size
    else:
        target_w, target_h = target_size

    # 确保目标尺寸足够大
    target_w = max(target_w, w)
    target_h = max(target_h, h)

    # 创建背景
    if channels == 1:
        result = np.full((target_h, target_w), background_color[0], dtype=image.dtype)
    else:
        result = np.full(
            (target_h, target_w, channels),
            background_color[:channels],
            dtype=image.dtype,
        )

    # 计算居中位置
    x_offset = (target_w - w) // 2
    y_offset = (target_h - h) // 2

    # 放置内容
    result[y_offset : y_offset + h, x_offset : x_offset + w] = image

    return result


def deskew_with_centering(
    image: np.ndarray,
    angle_range: tuple[float, float] = (-15, 15),
    angle_step: float = 0.5,
    padding: int = 10,
    center_output: bool = True,
) -> tuple[np.ndarray, float]:
    """对图像进行去倾斜并居中对齐.

    Args:
        image: 输入图像
        angle_range: 角度搜索范围
        angle_step: 角度步长
        padding: 内容边距 (像素)
        center_output: 是否居中输出

    Returns:
        (处理后图像, 检测到的角度)
    """
    # 预处理用于角度检测
    binary = preprocess_image(image)

    # 找到最佳角度
    best_angle = find_best_angle(binary, angle_range, angle_step)

    # 旋转原图
    rotated = rotate_image(image, best_angle)

    # 同步旋转二值图用于内容检测
    binary_rotated = rotate_image(binary, best_angle)

    # 裁剪到内容区域
    cropped = crop_to_content(rotated, binary_rotated, padding)

    # 居中处理
    result = center_content(cropped) if center_output else cropped

    return result, best_angle


def deskew_with_crop(
    image: np.ndarray,
    angle_range: tuple[float, float] = (-15, 15),
    angle_step: float = 0.5,
    padding: int = 10,
) -> tuple[np.ndarray, float]:
    """对图像进行去倾斜并裁剪到内容区域（不强制正方形，最小留白）.

    适合 PDF 处理，只保留内容区域加边距，不强制居中对齐。

    Args:
        image: 输入图像
        angle_range: 角度搜索范围
        angle_step: 角度步长
        padding: 内容边距 (像素)

    Returns:
        (处理后图像, 检测到的角度)
    """
    # 预处理用于角度检测
    binary = preprocess_image(image)

    # 找到最佳角度
    best_angle = find_best_angle(binary, angle_range, angle_step)

    # 旋转原图
    rotated = rotate_image(image, best_angle)

    # 同步旋转二值图用于内容检测
    binary_rotated = rotate_image(binary, best_angle)

    # 裁剪到内容区域（只保留这步，不强制正方形居中）
    cropped = crop_to_content(rotated, binary_rotated, padding)

    return cropped, best_angle


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """预处理图像：灰度化 + 二值化.

    Args:
        image: 输入图像 (BGR 或灰度)

    Returns:
        二值化后的图像 (白底黑字)
    """
    # 转换为灰度图
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Otsu 自动阈值二值化
    # THRESH_BINARY_INV: 黑底白字 (文字为白色)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    return binary


def horizontal_projection(binary: np.ndarray) -> np.ndarray:
    """计算水平投影直方图.

    统计每一行的白色像素数量 (即文字像素).

    Args:
        binary: 二值化图像

    Returns:
        每行的像素数之和 (投影直方图)
    """
    return np.sum(binary, axis=1)


def compute_projection_score(binary: np.ndarray, angle: float) -> float:
    """计算某个旋转角度的投影分数.

    核心思想：当文本水平时，水平投影的方差最大
    （即行与行之间的间隔最明显）

    Args:
        binary: 二值化图像
        angle: 旋转角度 (度)

    Returns:
        投影方差 (越大表示越可能是正确角度)
    """
    h, w = binary.shape[:2]
    center = (w // 2, h // 2)

    # 获取旋转矩阵
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    # 旋转图像
    rotated = cv2.warpAffine(
        binary,
        rotation_matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # 计算水平投影
    projection = horizontal_projection(rotated)

    # 返回方差作为分数 (方差越大，峰谷越明显)
    return np.var(projection)


def find_best_angle(
    binary: np.ndarray,
    angle_range: tuple[float, float] = (-15, 15),
    angle_step: float = 0.5,
) -> float:
    """搜索最佳旋转角度.

    在指定范围内尝试不同角度，返回投影方差最大的角度.

    Args:
        binary: 二值化图像
        angle_range: 角度搜索范围 (度)
        angle_step: 角度步长

    Returns:
        最佳旋转角度
    """
    angles = np.arange(angle_range[0], angle_range[1] + angle_step, angle_step)
    scores = []

    for angle in angles:
        score = compute_projection_score(binary, angle)
        scores.append(score)

    scores = np.array(scores)
    best_index = np.argmax(scores)
    best_angle = angles[best_index]

    return float(best_angle)


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """旋转图像.

    Args:
        image: 输入图像
        angle: 旋转角度 (度，正值为逆时针)

    Returns:
        旋转后的图像
    """
    h, w = image.shape[:2]
    center = (w // 2, h // 2)

    # 获取旋转矩阵
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    # 计算旋转后的图像大小 (防止裁剪)
    # 获取旋转矩阵的 cos 和 sin
    cos = np.abs(rotation_matrix[0, 0])
    sin = np.abs(rotation_matrix[0, 1])

    # 计算新边界框
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    # 调整旋转矩阵的平移部分
    rotation_matrix[0, 2] += (new_w / 2) - center[0]
    rotation_matrix[1, 2] += (new_h / 2) - center[1]

    # 旋转图像
    rotated = cv2.warpAffine(
        image,
        rotation_matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    return rotated


def deskew(
    image: np.ndarray,
    angle_range: tuple[float, float] = (-15, 15),
    angle_step: float = 0.5,
) -> tuple[np.ndarray, float]:
    """对图像进行去倾斜处理.

    使用基于投影的方法，找到使文本水平的角度并旋转图像.

    Args:
        image: 输入图像 (numpy array)
        angle_range: 角度搜索范围 (默认 -15 到 15 度)
        angle_step: 角度搜索步长 (默认 0.5 度)

    Returns:
        (去倾斜后的图像, 检测到的角度)
    """
    # 预处理
    binary = preprocess_image(image)

    # 找到最佳角度
    best_angle = find_best_angle(binary, angle_range, angle_step)

    # 旋转原图
    rotated = rotate_image(image, best_angle)

    return rotated, best_angle


def deskew_with_min_area_rect(image: np.ndarray) -> tuple[np.ndarray, float]:
    """使用 minAreaRect 方法快速去倾斜 (适合清晰文本).

    这是 OpenCV 提供的快速方法，通过最小外接矩形计算角度。
    适合背景干净、文本清晰的扫描文档。

    Args:
        image: 输入图像

    Returns:
        (去倾斜后的图像, 检测到的角度)
    """
    # 预处理
    binary = preprocess_image(image)

    # 找到所有非零像素的坐标
    coords = np.column_stack(np.where(binary > 0))

    if len(coords) < 10:
        # 没有足够的像素，无法计算角度
        return image, 0.0

    # 计算最小外接矩形
    angle = cv2.minAreaRect(coords)[-1]

    # 调整角度
    angle = -(90 + angle) if angle < -45 else -angle

    # 旋转图像
    rotated = rotate_image(image, angle)

    return rotated, angle
