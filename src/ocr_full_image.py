import cv2
import numpy as np
from pathlib import Path


GRID_ROWS = 13
GRID_COLS = 10
CELL_MARGIN = 10


def mask_solution_grid(image: np.ndarray) -> np.ndarray:
    """Masks the solution area in the bottom right corner"""
    h, w = image.shape[:2]
    out = image.copy()
    start_x = int(w * 0.60)
    start_y = int(h * 0.60)
    out[start_y:h, start_x:w] = 255  
    return out


def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]   # top-right
    rect[3] = pts[np.argmax(diff)]   # bottom-left
    return rect


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxW = max(int(widthA), int(widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxH = max(int(heightA), int(heightB))

    dst = np.array([[0, 0], [maxW - 1, 0], [maxW - 1, maxH - 1], [0, maxH - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxW, maxH))


def find_and_warp_grid(image_bgr: np.ndarray) -> np.ndarray:
    """Find largest grid contour and warp it"""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blurred, 50, 150)

    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No contours found")

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    img_area = image_bgr.shape[0] * image_bgr.shape[1]

    for contour in contours[:10]:
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) != 4:
            continue
        area_ratio = cv2.contourArea(contour) / img_area
        if area_ratio < 0.2:
            continue

        warped = four_point_transform(image_bgr, approx.reshape(4, 2))
        return warped

    raise RuntimeError("Grid not found (no suitable 4-point contour)")


def normalize_illumination(gray: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    """
    去阴影：估计背景(大尺度模糊)后做除法归一化
    sigma 越大，越只保留大范围阴影
    """
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    norm = cv2.divide(gray, bg, scale=255)
    return norm


def remove_grid_lines(binary_inv: np.ndarray) -> np.ndarray:
    """
    输入：binary_inv（白=前景，黑=背景）——通常来自 THRESH_BINARY_INV
    输出：去掉网格线后的前景（仍然白=前景）
    """
    h, w = binary_inv.shape[:2]

    # 方向性核：提取长直线
    hor_len = max(10, w // 25)
    ver_len = max(10, h // 25)

    hor_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (hor_len, 1))
    ver_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, ver_len))

    horizontal = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, hor_kernel)
    vertical = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, ver_kernel)

    grid_lines = cv2.bitwise_or(horizontal, vertical)

    # 从前景中扣掉网格线
    no_grid = cv2.bitwise_and(binary_inv, cv2.bitwise_not(grid_lines))
    return no_grid


def make_clean_ocr_full_image(warped_bgr: np.ndarray, out_path: Path, debug: bool = True) -> np.ndarray:
    """
    生成整张干净 OCR 图：
    - 去阴影
    - 二值化
    - 去网格线
    - 输出黑字白底（适合 OCR）
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) 灰度 + 去阴影
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    norm = normalize_illumination(gray, sigma=25.0)
    norm = cv2.GaussianBlur(norm, (3, 3), 0)

    # 2) Otsu 二值化（先得到白=前景，方便提线）
    #    THRESH_BINARY_INV：文字/线条 -> 白色
    _, bw_inv = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 3) 去网格线（只保留更像文字/符号的部分）
    no_grid_inv = remove_grid_lines(bw_inv)

    # 4) 轻度去噪：删除很小的点（连通域面积过滤）
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(no_grid_inv, connectivity=8)
    cleaned_inv = np.zeros_like(no_grid_inv)
    min_area = 40  # 小点多就调大：60/80；字被吃就调小：20/30
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            cleaned_inv[labels == i] = 255

    ocr_ready = cv2.bitwise_not(cleaned_inv)

    ocr_ready = cv2.erode(ocr_ready, np.ones((2, 2), np.uint8), iterations=1)

    # 保存
    cv2.imwrite(str(out_path), ocr_ready)

    if debug:
        cv2.imwrite(str(out_path.parent / "debug_norm.png"), norm)
        cv2.imwrite(str(out_path.parent / "debug_bw_inv.png"), bw_inv)
        cv2.imwrite(str(out_path.parent / "debug_no_grid_inv.png"), no_grid_inv)

    return ocr_ready


def main():
    input_path = Path("Test Image/val02.jpg")  # hier schreiben bilder nummer
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    img = cv2.imread(str(input_path))
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {input_path}")

    warped = find_and_warp_grid(img)
    warped = mask_solution_grid(warped)

    ocr_out = out_dir / "ocr_clean_full.png"
    _ = make_clean_ocr_full_image(warped, ocr_out, debug=True)

    print(f"✅ Saved full OCR-clean image: {ocr_out}")
    print(f"   (Also saved debug images: output/debug_norm.png, debug_bw_inv.png, debug_no_grid_inv.png)")


if __name__ == "__main__":
    main()
