from enum import Enum
import cv2
import numpy as np
from pathlib import Path
import pytesseract
from typing import Dict, Tuple, Optional

# Configuration de Tesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

class Direction(Enum):
    RIGHT = "right"
    DOWN = "down"
    UP_RIGHT = "up_right"
    DOWN_RIGHT = "down_right"
    RIGHT_DOWN = "right_down"
    NONE = "none"

# Constantes globales
GRID_ROWS = 13
GRID_COLS = 10
CELL_MARGIN = 10
TEXT_THRESHOLD = 0.10
EMPTY_THRESHOLD = 0.90
MIN_TEXT_LENGTH = 4
DEBUG = True
TEMPLATE_MATCH_THRESHOLD = 0.60  # Seuil de similarité pour template matching

def create_triangle_templates() -> Dict[str, np.ndarray]:
    """
    Crée des templates de triangles de référence.
    Tous les triangles ont la même taille (environ 15-20 pixels).
    """
    size = 20
    templates = {}
    
    # Template RIGHT : triangle pointant vers la droite
    # Base verticale à gauche, sommet à droite
    template_right = np.zeros((size, size), dtype=np.uint8)
    pts_right = np.array([
        [2, 5],      # Haut de la base
        [2, 15],     # Bas de la base
        [18, 10]     # Sommet à droite
    ], dtype=np.int32)
    cv2.fillPoly(template_right, [pts_right], 255)
    templates['right'] = template_right
    
    # Template DOWN : triangle pointant vers le bas
    # Base horizontale en haut, sommet en bas
    template_down = np.zeros((size, size), dtype=np.uint8)
    pts_down = np.array([
        [5, 2],      # Gauche de la base
        [15, 2],     # Droite de la base
        [10, 18]     # Sommet en bas
    ], dtype=np.int32)
    cv2.fillPoly(template_down, [pts_down], 255)
    templates['down'] = template_down
    
    if DEBUG:
        debug_dir = Path("output/arrow_debug")
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / "template_right.jpg"), template_right)
        cv2.imwrite(str(debug_dir / "template_down.jpg"), template_down)
        print(f"Templates créés et sauvegardés dans {debug_dir}")
    
    return templates

# Créer les templates une seule fois au chargement
TRIANGLE_TEMPLATES = create_triangle_templates()

def mask_solution_grid(image: np.ndarray) -> np.ndarray:
    """Masque la zone de solution dans le coin inférieur droit"""
    height, width = image.shape[:2]
    mask = image.copy()
    start_x = int(width * 0.60)
    start_y = int(height * 0.60)
    mask[start_y:height, start_x:width] = 0
    return mask

def order_points(pts: np.ndarray) -> np.ndarray:
    """Ordonne les points dans l'ordre: haut-gauche, haut-droit, bas-droit, bas-gauche"""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Applique une transformation de perspective pour redresser la grille"""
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
    """Extrait et analyse la grille de mots croisés"""
    print("Début de l'extraction...")
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Impossible de charger l'image: {image_path}")
    print(f"Image chargée: {image.shape}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)
    
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    print(f"Contours trouvés: {len(contours)}")
    
    image_area = image.shape[0] * image.shape[1]
    
    for i, contour in enumerate(contours[:5]):
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        
        if len(approx) == 4:
            area_ratio = cv2.contourArea(contour) / image_area
            if area_ratio > 0.2:
                print(f"Grille trouvée (ratio: {area_ratio:.2f})")
                warped = four_point_transform(image, approx.reshape(4, 2))
                masked_grid = mask_solution_grid(warped)
                indexed_grid, coordinates = create_grid_coordinates(masked_grid)
                
                if DEBUG:
                    debug_dir = Path("output/arrow_debug")
                    debug_dir.mkdir(parents=True, exist_ok=True)
                
                cell_info = extract_cell_info(masked_grid, coordinates)
                return indexed_grid, coordinates, cell_info
    
    raise RuntimeError("Grille non trouvée")

def create_grid_coordinates(image: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """Crée la grille avec coordonnées pour chaque cellule"""
    height, width = image.shape[:2]
    
    effective_width = width - 2 * CELL_MARGIN
    effective_height = height - 2 * CELL_MARGIN
    
    cell_height = effective_height // GRID_ROWS
    cell_width = effective_width // GRID_COLS
    
    grid_with_coords = image.copy()
    grid_coords = {}
    
    for i in range(GRID_ROWS):
        for j in range(GRID_COLS):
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
    """Convertit une image en niveaux de gris"""
    if len(cell_img.shape) == 3:
        return cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    return cell_img

def has_text_content(cell_img: np.ndarray) -> bool:
    """Vérifie rapidement si une cellule contient du texte"""
    gray = to_grayscale(cell_img)
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    black_ratio = np.sum(binary == 0) / binary.size
    return black_ratio > TEXT_THRESHOLD

def get_neighbor_cell_id(cell_id: str, direction: str) -> Optional[str]:
    """Retourne l'ID de la cellule voisine selon la direction"""
    col_letter = cell_id[1]
    row_num = int(cell_id.split(',')[1].rstrip(')'))
    
    if direction == "up":
        if row_num <= 1:
            return None
        return f"({col_letter},{row_num - 1})"
    elif direction == "down":
        if row_num >= GRID_ROWS:
            return None
        return f"({col_letter},{row_num + 1})"
    elif direction == "right":
        if ord(col_letter) - 65 >= GRID_COLS - 1:
            return None
        return f"({chr(ord(col_letter) + 1)},{row_num})"
    
    return None

def save_debug_image(cell_id: str, border_region: np.ndarray, direction: Direction, 
                     debug_img: np.ndarray, region_type: str, match_info: Dict):
    """Sauvegarde une image de debug montrant la bordure analysée"""
    if not DEBUG:
        return
    
    debug_dir = Path("output/arrow_debug")
    safe_id = cell_id.replace('(', '').replace(')', '').replace(',', '_')
    
    # Créer une image composite
    h, w = border_region.shape[:2]
    composite = np.zeros((h, w * 2, 3), dtype=np.uint8)
    
    # Image originale à gauche
    if len(border_region.shape) == 2:
        composite[0:h, 0:w] = cv2.cvtColor(border_region, cv2.COLOR_GRAY2BGR)
    else:
        composite[0:h, 0:w] = border_region
    
    # Image de debug à droite
    composite[0:h, w:w*2] = debug_img
    
    # Ajouter les informations
    color = (0, 255, 0) if direction != Direction.NONE else (0, 0, 255)
    cv2.putText(composite, f"{region_type}: {direction.value}", (10, 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Afficher le score de match
    score_text = f"Score: {match_info.get('score', 0):.3f}"
    cv2.putText(composite, score_text, (10, 45),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    if 'scale' in match_info:
        scale_text = f"Scale: {match_info['scale']:.2f}"
        cv2.putText(composite, scale_text, (10, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    filename = f"{safe_id}_{region_type}.jpg"
    cv2.imwrite(str(debug_dir / filename), composite)

def detect_triangle_by_template(border_region: np.ndarray, border_type: str) -> Tuple[bool, float, np.ndarray]:
    """
    Détecte un triangle par template matching.
    Retourne: (triangle_trouvé, score_de_match, image_debug)
    """
    gray = to_grayscale(border_region)
    
    # Binarisation adaptative
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    # Morphologie pour nettoyer
    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    # Créer image de debug
    debug_img = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    
    # Sélectionner le bon template
    template_key = 'right' if border_type == 'right' else 'down'
    template = TRIANGLE_TEMPLATES[template_key]
    
    # Template matching multi-échelle
    best_score = 0
    best_location = None
    best_scale = 1.0
    
    # Tester différentes échelles (80% à 120%)
    for scale in [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2]:
        # Redimensionner le template
        h, w = template.shape
        new_h, new_w = int(h * scale), int(w * scale)
        
        # Vérifier que le template redimensionné est valide
        if new_h < 5 or new_w < 5:
            continue
        
        resized_template = cv2.resize(template, (new_w, new_h))
        
        # Vérifier que le template est plus petit que l'image
        if resized_template.shape[0] > binary.shape[0] or resized_template.shape[1] > binary.shape[1]:
            continue
        
        # Template matching
        result = cv2.matchTemplate(binary, resized_template, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
        
        if max_val > best_score:
            best_score = max_val
            best_location = max_loc
            best_scale = scale
    
    # Triangle trouvé si le score dépasse le seuil
    triangle_found = best_score >= TEMPLATE_MATCH_THRESHOLD
    
    # Dessiner le résultat sur l'image de debug
    if best_location is not None:
        h, w = template.shape
        scaled_h, scaled_w = int(h * best_scale), int(w * best_scale)
        top_left = best_location
        bottom_right = (top_left[0] + scaled_w, top_left[1] + scaled_h)
        
        # Couleur selon le résultat
        color = (0, 255, 255) if triangle_found else (0, 165, 255)  # Jaune ou orange
        cv2.rectangle(debug_img, top_left, bottom_right, color, 2)
        
        # Afficher le score
        cv2.putText(debug_img, f"{best_score:.2f}", 
                   (top_left[0], top_left[1] - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        if triangle_found:
            cv2.putText(debug_img, "VALIDE!", 
                       (top_left[0], bottom_right[1] + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    
    return triangle_found, best_score, debug_img

def detect_triangle_on_border(image: np.ndarray, cell_id: str, coordinates: Dict, 
                              border_type: str) -> bool:
    """
    Détecte un triangle par template matching sur la bordure.
    border_type: 'right' ou 'bottom'
    """
    coord = coordinates[cell_id]
    x1, y1 = coord['top_left']
    x2, y2 = coord['bottom_right']
    
    # Zone d'extraction : inclure un peu de la cellule + zone extérieure
    inside_margin = 5
    outside_margin = 30
    
    if border_type == 'right':
        border_x1 = x2 - inside_margin
        border_x2 = min(image.shape[1], x2 + outside_margin)
        border_region = image[y1:y2, border_x1:border_x2]
    else:  # bottom
        border_y1 = y2 - inside_margin
        border_y2 = min(image.shape[0], y2 + outside_margin)
        border_region = image[border_y1:border_y2, x1:x2]
    
    if border_region.size == 0:
        return False
    
    # Détection par template matching
    triangle_found, match_score, debug_img = detect_triangle_by_template(border_region, border_type)
    
    # Sauvegarder l'image de debug
    if DEBUG:
        direction = Direction.RIGHT if border_type == 'right' and triangle_found else \
                   Direction.DOWN if border_type == 'bottom' and triangle_found else \
                   Direction.NONE
        
        match_info = {
            'score': match_score,
            'method': 'template_matching'
        }
        save_debug_image(cell_id, border_region, direction, debug_img, border_type, match_info)
    
    return triangle_found

def has_curved_arrow(cell_img: np.ndarray) -> bool:
    """Détecte une flèche courbée DANS une cellule VIDE (sans texte)"""
    # D'abord vérifier que la cellule ne contient PAS de texte
    if has_text_content(cell_img):
        return False
    
    gray = to_grayscale(cell_img)
    _, binary = cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY_INV)
    
    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Flèche courbée: aire moyenne, forme allongée horizontalement
        if 100 < area < 800:
            x, y, w, h = cv2.boundingRect(contour)
            if w > h * 1.8:
                return True
    
    return False

def detect_arrow_direction(cell_id: str, cell_img: np.ndarray, 
                          image: np.ndarray, coordinates: Dict) -> Direction:
    """
    Détecte la direction de la flèche par template matching:
    1. Triangle sur bordure droite → RIGHT
    2. Triangle sur bordure basse → DOWN
    3. Flèche courbée dans cellule voisine → UP_RIGHT/DOWN_RIGHT/RIGHT_DOWN
    """
    
    # Étape 1: Chercher triangle sur la bordure DROITE
    if detect_triangle_on_border(image, cell_id, coordinates, 'right'):
        print(f"  → Triangle DROIT détecté (template matching) pour {cell_id}")
        return Direction.RIGHT
    
    # Étape 2: Chercher triangle sur la bordure BASSE
    if detect_triangle_on_border(image, cell_id, coordinates, 'bottom'):
        print(f"  → Triangle BAS détecté (template matching) pour {cell_id}")
        return Direction.DOWN
    
    # Étape 3: Chercher flèches courbées DANS les cellules voisines VIDES
    neighbors = [
        ('up', Direction.UP_RIGHT),
        ('down', Direction.DOWN_RIGHT),
        ('right', Direction.RIGHT_DOWN)
    ]
    
    for neighbor_dir, arrow_direction in neighbors:
        neighbor_id = get_neighbor_cell_id(cell_id, neighbor_dir)
        if neighbor_id and neighbor_id in coordinates:
            coord = coordinates[neighbor_id]
            x1, y1 = coord['top_left']
            x2, y2 = coord['bottom_right']
            neighbor_img = image[y1:y2, x1:x2]
            
            if neighbor_img.size > 0 and has_curved_arrow(neighbor_img):
                print(f"  → Flèche courbée {arrow_direction.value} dans {neighbor_id}")
                return arrow_direction
    
    return Direction.NONE

def is_cell_empty(image: np.ndarray, coordinates: Dict, cell_id: str) -> bool:
    """Vérifie si une cellule est vide"""
    if cell_id not in coordinates:
        return True
    
    coord = coordinates[cell_id]
    x1, y1 = coord['top_left']
    x2, y2 = coord['bottom_right']
    cell_img = image[y1:y2, x1:x2]
    
    gray = to_grayscale(cell_img)
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    white_ratio = np.sum(binary == 255) / binary.size
    return white_ratio > EMPTY_THRESHOLD

def get_target_cell(cell_id: str, direction: Direction) -> Optional[str]:
    """Calcule la cellule cible selon la direction"""
    col_letter = cell_id[1]
    row_num = int(cell_id.split(',')[1].rstrip(')'))
    
    direction_map = {
        Direction.RIGHT: (col_letter, row_num + 1),
        Direction.DOWN: (chr(ord(col_letter) + 1), row_num),
        Direction.UP_RIGHT: (chr(ord(col_letter) - 1), row_num + 1),
        Direction.DOWN_RIGHT: (chr(ord(col_letter) + 1), row_num + 1),
        Direction.RIGHT_DOWN: (chr(ord(col_letter) + 1), row_num + 1)
    }
    
    if direction in direction_map:
        col, row = direction_map[direction]
        return f"({col},{row})"
    return None

def calculate_answer_length(image: np.ndarray, coordinates: Dict, 
                           start_cell_id: str, direction: Direction) -> int:
    """Calcule la longueur de la réponse"""
    answer_length = 0
    current_cell = start_cell_id
    
    for _ in range(20):
        next_cell = get_target_cell(current_cell, direction)
        if not next_cell or next_cell not in coordinates:
            break
        if not is_cell_empty(image, coordinates, next_cell):
            break
        answer_length += 1
        current_cell = next_cell
    
    return answer_length

def extract_text(cell_img: np.ndarray) -> str:
    """Extrait et nettoie le texte d'une cellule"""
    try:
        text = pytesseract.image_to_string(cell_img, lang='deu', config='--psm 6').strip()
        return text.replace('_', '').replace('|', '').replace('\n', ' ')
    except Exception:
        return ""

def extract_cell_info(image: np.ndarray, coordinates: Dict) -> Dict:
    """Extrait les informations de toutes les cellules avec questions"""
    print(f"Analyse de {len(coordinates)} cellules...")
    
    cell_info = {}
    cells_with_text = 0
    
    for idx, (cell_id, coord) in enumerate(coordinates.items(), 1):
        if idx % 20 == 0:
            print(f"Progression: {idx}/{len(coordinates)}")
        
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
            
            print(f"\nAnalyse de {cell_id}: '{text[:30]}...'")
            
            direction = detect_arrow_direction(cell_id, cell_img, image, coordinates)
            
            if direction != Direction.NONE:
                answer_length = calculate_answer_length(image, coordinates, cell_id, direction)
                cell_info[cell_id] = {
                    'text': text,
                    'direction': direction,
                    'answer_length': answer_length
                }
                print(f"✓ Question validée: {direction.value} (longueur: {answer_length})")
            else:
                print(f"✗ Aucune direction détectée")
        
        except Exception as e:
            print(f"Erreur {cell_id}: {e}")
            continue
    
    print(f"\n{'='*50}")
    print(f"Résumé: {cells_with_text} cellules avec texte")
    print(f"        {len(cell_info)} questions détectées")
    print(f"{'='*50}")
    
    if DEBUG:
        print(f"\n📁 Images de debug dans: output/arrow_debug/")
        print(f"   - Templates: template_right.jpg, template_down.jpg")
        print(f"   - Détections: [cellule]_right.jpg, [cellule]_bottom.jpg")
    
    return cell_info

def main():
    try:
        input_path = Path("src/raetsel.jpg")
        output_path = Path("output/extracted_grid.jpg")
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        indexed_grid, coordinates, cell_info = extract_grid(input_path)
        
        cv2.imwrite(str(output_path), indexed_grid)
        print(f"\n✓ Grille sauvegardée: {output_path}")
        
        if cell_info:
            print("\n=== Questions détectées ===")
            for cell_id, info in sorted(cell_info.items()):
                print(f"{cell_id}: {info['text'][:40]}... → {info['direction'].value} ({info['answer_length']})")
        else:
            print("\n⚠️ Aucune question détectée!")
        
        cv2.imshow("Grille extraite", indexed_grid)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()