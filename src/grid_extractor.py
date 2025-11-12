from enum import Enum
import cv2
import numpy as np
from pathlib import Path
import pytesseract
from typing import Dict, Tuple, Optional

# Tesseract configuration
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

class Direction(Enum):
    RIGHT = "right"
    DOWN = "down"
    UP_RIGHT = "up_right"
    DOWN_RIGHT = "down_right"
    RIGHT_DOWN = "right_down"
    NONE = "none"

# Global constants
GRID_ROWS = 13
GRID_COLS = 10
CELL_MARGIN = 10
TEXT_THRESHOLD = 0.10
EMPTY_THRESHOLD = 0.90
MIN_TEXT_LENGTH = 4
DEBUG = True

def mask_solution_grid(image: np.ndarray) -> np.ndarray:
    """Masks the solution area in the bottom right corner"""
    height, width = image.shape[:2]
    mask = image.copy()
    start_x = int(width * 0.60)
    start_y = int(height * 0.60)
    mask[start_y:height, start_x:width] = 0
    return mask

def order_points(pts: np.ndarray) -> np.ndarray:
    """Orders points in the order: top-left, top-right, bottom-right, bottom-left"""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Applies a perspective transformation to straighten the grid"""
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))
    
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))
    
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")
    
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))

def extract_grid(image_path: Path) -> Tuple[np.ndarray, Dict, Dict]:
    """Extracts and analyzes the crossword grid"""
    print("Starting extraction...")
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")
    print(f"Image loaded: {image.shape}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)
    
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    print(f"Contours found: {len(contours)}")
    
    image_area = image.shape[0] * image.shape[1]
    
    for i, contour in enumerate(contours[:5]):
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        
        if len(approx) == 4:
            area_ratio = cv2.contourArea(contour) / image_area
            if area_ratio > 0.2:
                print(f"Grid found (ratio: {area_ratio:.2f})")
                warped = four_point_transform(image, approx.reshape(4, 2))
                masked_grid = mask_solution_grid(warped)
                indexed_grid, coordinates = create_grid_coordinates(masked_grid)
                
                if DEBUG:
                    debug_dir = Path("output/arrow_debug")
                    debug_dir.mkdir(parents=True, exist_ok=True)
                
                cell_info = extract_cell_info(masked_grid, coordinates)
                return indexed_grid, coordinates, cell_info
    
    raise RuntimeError("Grid not found")

def create_grid_coordinates(image: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """Creates grid with coordinates for each cell"""
    height, width = image.shape[:2]
    
    effective_width = width - 2 * CELL_MARGIN
    effective_height = height - 2 * CELL_MARGIN
    
    cell_height = effective_height // GRID_ROWS
    cell_width = effective_width // GRID_COLS
    
    grid_with_coords = image.copy()
    grid_coords = {}
    
    for i in range(GRID_ROWS):
        for j in range(GRID_COLS):
            # Skip solution area
            if (i >= 9 and j >= 6) or (i == 8 and j >= 6):
                continue
            
            x1 = CELL_MARGIN + j * cell_width
            y1 = CELL_MARGIN + i * cell_height
            x2 = x1 + cell_width
            y2 = y1 + cell_height
            
            col_letter = chr(65 + j)
            cell_id = f"({col_letter},{i+1})"
            
            grid_coords[cell_id] = {
                'top_left': (x1, y1),
                'bottom_right': (x2, y2),
                'center': (x1 + cell_width//2, y1 + cell_height//2),
                'row': i,
                'col': j
            }
            
            cv2.putText(grid_with_coords, cell_id, (x1 + 5, y1 + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
            cv2.rectangle(grid_with_coords, (x1, y1), (x2, y2), (0, 255, 0), 1)
    
    return grid_with_coords, grid_coords

def to_grayscale(cell_img: np.ndarray) -> np.ndarray:
    """Converts an image to grayscale"""
    if len(cell_img.shape) == 3:
        return cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    return cell_img

def has_text_content(cell_img: np.ndarray) -> bool:
    """Quickly checks if a cell contains text"""
    gray = to_grayscale(cell_img)
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    black_ratio = np.sum(binary == 0) / binary.size
    return black_ratio > TEXT_THRESHOLD

def extract_text(cell_img: np.ndarray) -> str:
    """Extracts and cleans text from a cell"""
    try:
        text = pytesseract.image_to_string(cell_img, lang='deu', config='--psm 6').strip()
        return text.replace('_', '').replace('|', '').replace('\n', ' ')
    except Exception:
        return ""

def extract_cell_info(image: np.ndarray, coordinates: Dict) -> Dict:
    """Extracts information from all cells with questions"""
    print(f"Analyzing {len(coordinates)} cells...")
    
    cell_info = {}
    cells_with_text = 0
    
    for idx, (cell_id, coord) in enumerate(coordinates.items(), 1):
        if idx % 20 == 0:
            print(f"Progress: {idx}/{len(coordinates)}")
        
        try:
            x1, y1 = coord['top_left']
            x2, y2 = coord['bottom_right']
            cell_img = image[y1:y2, x1:x2]
            
            if cell_img.size == 0:
                continue
            
            if not has_text_content(cell_img):
                continue
            
            cells_with_text += 1
            text = extract_text(cell_img)
            
            if len(text) < MIN_TEXT_LENGTH:
                continue
            
            print(f"\nAnalyzing {cell_id}: '{text[:30]}...'")
            
            # Store cell info without direction (to be added later)
            cell_info[cell_id] = {
                'text': text,
                'direction': Direction.NONE,
                'answer_length': 0
            }
            print(f"✓ Text extracted")
        
        except Exception as e:
            print(f"Error {cell_id}: {e}")
            continue
    
    print(f"\n{'='*50}")
    print(f"Summary: {cells_with_text} cells with text")
    print(f"         {len(cell_info)} questions detected")
    print(f"{'='*50}")
    
    return cell_info

def main():
    try:
        input_path = Path("src/raetsel.jpg")
        output_path = Path("output/extracted_grid.jpg")
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        indexed_grid, coordinates, cell_info = extract_grid(input_path)
        
        cv2.imwrite(str(output_path), indexed_grid)
        print(f"\n✓ Grid saved: {output_path}")
        
        if cell_info:
            print("\n=== Questions detected ===")
            for cell_id, info in sorted(cell_info.items()):
                print(f"{cell_id}: {info['text'][:40]}...")
        else:
            print("\n⚠️ No questions detected!")
        
        cv2.imshow("Extracted grid", indexed_grid)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()