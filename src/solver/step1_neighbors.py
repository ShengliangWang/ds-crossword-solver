from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List

import cv2
import numpy as np

from .debug_draw import sanitize_id, draw_cell_rect, put_label, ensure_dirs


DEBUG = True
DEBUG_ROOT = Path("debug")
DEBUG_STEP1_DIR = DEBUG_ROOT / "step1"
ensure_dirs(DEBUG_STEP1_DIR)


@dataclass
class NeighborCandidate:
    side: str        # "up" | "down" | "left" | "right"
    neighbor_id: str # "(A,3)"
    row: int
    col: int


def scan_neighbors_step1(
    grid_img: np.ndarray,
    coordinates: Dict[str, dict],
    cell_info: Dict[str, dict],
    clue_id: str,
    save_debug: bool = True,
) -> List[NeighborCandidate]:
    """
    Scan 4-neighbors of a clue cell.
    Rules:
      - out of grid -> skip
      - neighbor is clue (exists in cell_info) -> skip
      - otherwise -> candidate answer cell

    Debug image: debug/step1/neighbors_<clue_id>.png
    """
    if clue_id not in coordinates:
        raise KeyError(f"clue_id {clue_id} not in coordinates")

    clue_coord = coordinates[clue_id]
    row, col = clue_coord["row"], clue_coord["col"]

    clue_ids = set(cell_info.keys())
    index_map: Dict[Tuple[int, int], str] = {(info["row"], info["col"]): cid for cid, info in coordinates.items()}

    vis = grid_img.copy()
    draw_cell_rect(vis, clue_coord, (255, 0, 0), 3)
    put_label(vis, f"CLUE {clue_id}", clue_coord["top_left"][0] + 2, clue_coord["top_left"][1] + 15, (255, 0, 0))

    if DEBUG:
        print(f"\n[STEP1] Scan neighbors of clue {clue_id} at (row={row}, col={col})")

    neighbors = {"up": (row - 1, col), "down": (row + 1, col), "left": (row, col - 1), "right": (row, col + 1)}
    candidates: List[NeighborCandidate] = []

    for side, (nr, nc) in neighbors.items():
        if (nr, nc) not in index_map:
            if DEBUG:
                print(f"  - {side:5s}: OUT OF GRID -> skip")
            continue

        nid = index_map[(nr, nc)]

        if nid in clue_ids:
            if DEBUG:
                print(f"  - {side:5s}: neighbor {nid} is CLUE -> skip")
            continue

        if DEBUG:
            print(f"  - {side:5s}: neighbor {nid} is CANDIDATE (answer cell)")

        candidates.append(NeighborCandidate(side=side, neighbor_id=nid, row=nr, col=nc))

        draw_cell_rect(vis, coordinates[nid], (0, 255, 255), 2)
        put_label(vis, f"CAND {nid}", coordinates[nid]["top_left"][0] + 2, coordinates[nid]["top_left"][1] + 15, (0, 255, 255))

    if save_debug:
        out = DEBUG_STEP1_DIR / f"neighbors_{sanitize_id(clue_id)}.png"
        cv2.imwrite(str(out), vis)
        if DEBUG:
            print(f"[STEP1] Saved debug image: {out}")

    if DEBUG:
        print(f"[STEP1] Total candidates for {clue_id}: {len(candidates)} -> {[c.neighbor_id for c in candidates]}")

    return candidates
