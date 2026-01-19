from __future__ import annotations
from pathlib import Path

import cv2
import numpy as np

from grid_extractor import Direction
from .debug_draw import sanitize_id, draw_cell_rect, put_label, ensure_dirs


DEBUG_ROOT = Path("debug")
DEBUG_LEN_DIR = DEBUG_ROOT / "len"
ensure_dirs(DEBUG_LEN_DIR)


def _dir_step(direction):
    if getattr(Direction, "UP", None) == direction:
        return -1, 0
    if getattr(Direction, "DOWN", None) == direction:
        return 1, 0
    if getattr(Direction, "LEFT", None) == direction:
        return 0, -1
    if getattr(Direction, "RIGHT", None) == direction:
        return 0, 1
    return 0, 0


def compute_length_from_arrow(
    grid_img,
    coordinates: dict,
    cell_info: dict,
    clue_id: str,
    arrow_cell: str,
    direction,
    save_debug: bool = True,
) -> int:
    """
    Length starts from arrow cell itself (length=1).
    Step in direction until:
      - out of grid -> stop
      - hit another clue cell -> stop
    """
    drow, dcol = _dir_step(direction)
    if drow == 0 and dcol == 0:
        return 0

    clue_ids = set(cell_info.keys())
    index_map = {(info["row"], info["col"]): cid for cid, info in coordinates.items()}

    row = coordinates[arrow_cell]["row"]
    col = coordinates[arrow_cell]["col"]

    length = 1
    vis = None

    if save_debug and grid_img is not None:
        vis = grid_img.copy()
        if clue_id in coordinates:
            draw_cell_rect(vis, coordinates[clue_id], (255, 0, 0), 3)  # clue blue
        draw_cell_rect(vis, coordinates[arrow_cell], (0, 0, 255), 4)  # arrow red

    stop_reason = "UNKNOWN"

    while True:
        row += drow
        col += dcol

        if (row, col) not in index_map:
            stop_reason = "OOB"
            break

        cid = index_map[(row, col)]

        if cid in clue_ids:
            stop_reason = f"HIT_CLUE {cid}"
            if vis is not None:
                draw_cell_rect(vis, coordinates[cid], (255, 255, 255), 3)
            break

        length += 1
        if vis is not None:
            draw_cell_rect(vis, coordinates[cid], (255, 0, 255), 2)

    if vis is not None:
        put_label(vis, f"DIR={getattr(direction,'name',direction)} LEN={length} STOP={stop_reason}", 10, 20, (255, 255, 0))
        out = DEBUG_LEN_DIR / f"len_{sanitize_id(clue_id)}.png"
        cv2.imwrite(str(out), vis)

    return length
