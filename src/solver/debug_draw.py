from __future__ import annotations
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def sanitize_id(s: str) -> str:
    return s.replace("(", "").replace(")", "").replace(",", "_").replace(" ", "")


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img


def draw_cell_rect(vis: np.ndarray, coord: dict, color: Tuple[int, int, int], thickness: int = 2):
    (x1, y1) = coord["top_left"]
    (x2, y2) = coord["bottom_right"]
    cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)


def put_label(
    vis: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: Tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.45,
):
    cv2.putText(vis, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def ensure_dirs(*dirs: Path):
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
