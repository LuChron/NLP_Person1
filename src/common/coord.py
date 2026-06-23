"""
坐标转换工具 — GUI Grounding 公共模块

统一坐标范围: [0, 1000]
  x = 原图横坐标 / 原图宽度 × 1000
  y = 原图纵坐标 / 原图高度 × 1000

所有坐标均为整数。
"""


def pixel_to_point_1000(x_pixel: float, y_pixel: float, img_w: int, img_h: int) -> tuple[int, int]:
    """
    将像素坐标转换为 [0, 1000] 归一化坐标。

    Args:
        x_pixel: 像素横坐标（可小数，如边界框中心）。
        y_pixel: 像素纵坐标。
        img_w: 图片宽度（像素）。
        img_h: 图片高度（像素）。

    Returns:
        (x_1000, y_1000): 归一化后的整数坐标。
    """
    x = round(x_pixel / img_w * 1000)
    y = round(y_pixel / img_h * 1000)
    return _clamp(x, y)


def point_1000_to_pixel(x_1000: int, y_1000: int, img_w: int, img_h: int) -> tuple[int, int]:
    """
    将 [0, 1000] 归一化坐标还原为像素坐标。

    Args:
        x_1000: 归一化横坐标。
        y_1000: 归一化纵坐标。
        img_w: 图片宽度（像素）。
        img_h: 图片高度（像素）。

    Returns:
        (x_pixel, y_pixel): 像素坐标（整数）。
    """
    x = round(x_1000 / 1000 * img_w)
    y = round(y_1000 / 1000 * img_h)
    return int(x), int(y)


def bbox_to_point_1000(bbox_pixel: tuple, img_w: int, img_h: int) -> tuple[int, int]:
    """
    将边界框 (x1, y1, x2, y2) 的中心点转换为归一化点击坐标。

    Args:
        bbox_pixel: (x1, y1, x2, y2)，像素坐标。
        img_w: 图片宽度。
        img_h: 图片高度。

    Returns:
        (x_1000, y_1000): 框中心的归一化坐标。
    """
    x1, y1, x2, y2 = bbox_pixel
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    return pixel_to_point_1000(cx, cy, img_w, img_h)


def point_1000_to_bbox_center(x_1000: int, y_1000: int, img_w: int, img_h: int) -> tuple[int, int]:
    """
    将归一化点击坐标还原为像素坐标（别名，与 point_1000_to_pixel 相同）。
    """
    return point_1000_to_pixel(x_1000, y_1000, img_w, img_h)


def is_bbox_valid(bbox_pixel: tuple, img_w: int, img_h: int) -> bool:
    """
    检查边界框是否在图片范围内。

    Args:
        bbox_pixel: (x1, y1, x2, y2)，像素坐标。
        img_w: 图片宽度。
        img_h: 图片高度。

    Returns:
        True 如果框完全在图片内且宽高为正。
    """
    x1, y1, x2, y2 = bbox_pixel
    if x1 >= x2 or y1 >= y2:
        return False
    if x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h:
        return False
    return True


def normalize_bbox(bbox_pixel: tuple, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """
    将边界框坐标归一化到 [0, 1000] 范围。

    Args:
        bbox_pixel: (x1, y1, x2, y2)，像素坐标。
        img_w: 图片宽度。
        img_h: 图片高度。

    Returns:
        (x1, y1, x2, y2): 归一化后的边界框坐标。
    """
    x1, y1, x2, y2 = bbox_pixel
    nx1 = round(x1 / img_w * 1000)
    ny1 = round(y1 / img_h * 1000)
    nx2 = round(x2 / img_w * 1000)
    ny2 = round(y2 / img_h * 1000)
    return _clamp_bbox(nx1, ny1, nx2, ny2)


# ── 内部辅助 ──────────────────────────────────────────


def _clamp(x: int, y: int) -> tuple[int, int]:
    return (max(0, min(1000, x)), max(0, min(1000, y)))


def _clamp_bbox(x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
    return (
        max(0, min(1000, x1)),
        max(0, min(1000, y1)),
        max(0, min(1000, x2)),
        max(0, min(1000, y2)),
    )
