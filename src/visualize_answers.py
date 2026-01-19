# neu/src/visualize_answers.py

import json
from pathlib import Path
import cv2


# --------------------------------------------------
# Paths
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent  # neu/
OUTPUT_DIR = BASE_DIR / "output"

print("OUTPUT_DIR =", OUTPUT_DIR)


# --------------------------------------------------
# Direction steps in (row, col)
# --------------------------------------------------
DIRECTION_STEP = {
    "right": (0, 1),
    "left": (0, -1),
    "down": (1, 0),
    "up": (-1, 0),
    "down_right": (1, 1),
    "right_down": (1, 1),
    "up_right": (-1, 1),
}


# --------------------------------------------------
# Loaders
# --------------------------------------------------
def load_coordinates() -> dict:
    """dict: cell_id -> {top_left, bottom_right, center, row, col}"""
    path = OUTPUT_DIR / "coordinates.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_llm_cells() -> dict:
    """
    Loads llm_cells.json exported from test.py (LIST format),
    returns dict: clue_id -> info
    Expected fields per item:
      - cell_id
      - direction
      - answer_length
    Optional (if you add later):
      - arrow_cell
    """
    path = OUTPUT_DIR / "llm_cells.json"
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise TypeError("llm_cells.json should be a list")

    out = {}
    for item in data:
        cid = item.get("cell_id")
        if not cid:
            continue
        out[cid] = item
    return out


def load_llm_answers() -> dict:
    """
    Supports:
      1) dict: { "(A,1)": "ANSWER", ... }
      2) list: [ {"cell_id": "(A,1)", "answer": "ANSWER"}, ... ]
    Returns dict: clue_id -> answer_str
    """
    path = OUTPUT_DIR / "llm_answers.json"
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        return {str(k): str(v) for k, v in data.items() if v}

    if isinstance(data, list):
        answers = {}
        for item in data:
            if not isinstance(item, dict):
                continue
            cid = item.get("cell_id")
            ans = item.get("answer")
            if cid and ans:
                answers[str(cid)] = str(ans)
        return answers

    raise TypeError(f"Unsupported llm_answers.json format: {type(data)}")


# --------------------------------------------------
# Helpers
# --------------------------------------------------
def build_rc_index(coordinates: dict) -> dict:
    """Build (row, col) -> cell_id index for fast lookup."""
    rc_to_id = {}
    for cid, info in coordinates.items():
        rc_to_id[(int(info["row"]), int(info["col"]))] = cid
    return rc_to_id


def cell_center(coordinates: dict, cell_id: str):
    x1, y1 = coordinates[cell_id]["top_left"]
    x2, y2 = coordinates[cell_id]["bottom_right"]
    return (x1 + x2) // 2, (y1 + y2) // 2


def draw_letter_in_cell(img, coordinates: dict, cell_id: str, ch: str):
    """
    Draw a single character centered in a cell.
    """
    cx, cy = cell_center(coordinates, cell_id)

    # Slight offsets for nicer centering
    # (depends on your grid size; adjust if needed)
    x = cx - 8
    y = cy + 10

    cv2.putText(
        img,
        ch,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.8,
        (255, 0, 255),  # magenta like your example
        3,
        cv2.LINE_AA,
    )


def fill_answer_into_grid(
    img,
    clue_id: str,
    answer: str,
    direction: str,
    coordinates: dict,
    rc_to_id: dict,
    start_cell_id: str | None = None,
    start_offset: int = 1,
    max_len: int | None = None,
):
    """
    Fill answer letter-by-letter into grid cells.

    - If start_cell_id is provided (e.g. arrow_cell), use it as first letter cell.
    - Otherwise: start from clue cell, move start_offset steps in direction
      (default 1 -> NOT writing into the clue cell itself).
    - max_len: if provided, limit to that many letters.
    """
    if direction not in DIRECTION_STEP:
        return

    dr, dc = DIRECTION_STEP[direction]

    # Determine start (row, col)
    if start_cell_id and start_cell_id in coordinates:
        r = int(coordinates[start_cell_id]["row"])
        c = int(coordinates[start_cell_id]["col"])
    else:
        if clue_id not in coordinates:
            return
        r = int(coordinates[clue_id]["row"])
        c = int(coordinates[clue_id]["col"])
        r += dr * start_offset
        c += dc * start_offset

    # Apply length constraint if available
    letters = answer
    if max_len is not None and max_len > 0:
        letters = letters[: max_len]

    for ch in letters:
        cid = rc_to_id.get((r, c))
        if cid is None:
            break

        draw_letter_in_cell(img, coordinates, cid, ch)

        r += dr
        c += dc


# --------------------------------------------------
# Main draw function
# --------------------------------------------------
def draw_filled_crossword(
    image_path: Path,
    output_path: Path,
    coordinates: dict,
    llm_cells: dict,
    answers: dict,
):
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)

    rc_to_id = build_rc_index(coordinates)

    filled = 0
    skipped = 0

    for clue_id, ans in answers.items():
        if not ans:
            skipped += 1
            continue

        # Need direction from llm_cells.json
        info = llm_cells.get(clue_id)
        if not info:
            # If your llm_answers.json includes IDs not in llm_cells.json, skip
            skipped += 1
            continue

        direction = info.get("direction")
        length = info.get("answer_length")
        arrow_cell = info.get("arrow_cell")  # optional, if you add later

        # Normalize
        direction = str(direction) if direction is not None else ""
        try:
            length = int(length) if length is not None else None
        except Exception:
            length = None

        # Fill letters
        fill_answer_into_grid(
            img=img,
            clue_id=clue_id,
            answer=ans,
            direction=direction,
            coordinates=coordinates,
            rc_to_id=rc_to_id,
            start_cell_id=arrow_cell if arrow_cell else None,
            start_offset=0 if arrow_cell else 1,      # <-- key: avoid writing in clue cell
            max_len=length,
        )
        filled += 1

    cv2.imwrite(str(output_path), img)
    print("Saved:", output_path)
    print(f"Filled answers: {filled}, skipped: {skipped}")


# --------------------------------------------------
# Standalone entry
# --------------------------------------------------
if __name__ == "__main__":
    print("Running visualize_answers.py standalone (fill letters into each cell)")

    coordinates = load_coordinates()
    llm_cells = load_llm_cells()
    answers = load_llm_answers()

    draw_filled_crossword(
        image_path=OUTPUT_DIR / "indexed_grid_with_dir_len.jpg",
        output_path=OUTPUT_DIR / "indexed_grid_filled.jpg",
        coordinates=coordinates,
        llm_cells=llm_cells,
        answers=answers,
    )
