from __future__ import annotations
from pathlib import Path
import re
from typing import Dict, List

import cv2
import numpy as np

from grid_extractor import Direction
from .debug_draw import sanitize_id, to_gray, ensure_dirs
from .step1_neighbors import NeighborCandidate
from typing import Optional, Tuple

DEBUG = True
DEBUG_ROOT = Path("debug")
DEBUG_STEP2_DIR = DEBUG_ROOT / "step2"
ensure_dirs(DEBUG_STEP2_DIR)

def _direction_from_side(side_from_clue: str) -> Direction:
    return {
        "up": Direction.UP,
        "down": Direction.DOWN,
        "left": Direction.LEFT,
        "right": Direction.RIGHT,
    }.get(side_from_clue, Direction.NONE)

def _dir_name(d: Direction) -> str:
    # Direction.RIGHT -> "RIGHT"
    return d.name

def binarize_white_foreground(cell: np.ndarray, thr: int = 200) -> np.ndarray:
    """
    For black background + white foreground: returns bw where white strokes are 255.
    """
    gray = to_gray(cell)
    _, bw = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)
    return bw
def remove_straight_grid_lines(bw: np.ndarray) -> np.ndarray:
    """bw: white=255 foreground. Remove long straight lines (borders/grid)."""
    h, w = bw.shape[:2]

    # 长度阈值：越大越只抓“边框/格线”
    hor_len = max(10, int(w * 0.65))
    ver_len = max(10, int(h * 0.65))

    hor_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (hor_len, 1))
    ver_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, ver_len))

    horizontal = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hor_kernel)
    vertical   = cv2.morphologyEx(bw, cv2.MORPH_OPEN, ver_kernel)

    lines = cv2.bitwise_or(horizontal, vertical)
    return cv2.bitwise_and(bw, cv2.bitwise_not(lines))


def nine_patch_white_counts(
    grid_img: np.ndarray,
    coord: dict,
    cell_id: str,
    clue_id: str,
    thr: int = 200,
    inset_ratio: float = 0.05,
    pad: int = 2,
    save_debug: bool = True,
) -> Dict[int, int]:
    """
    Split one cell into 3x3, count white pixels in each patch.
    """
    x1, y1 = coord["top_left"]
    x2, y2 = coord["bottom_right"]
    cell_full = grid_img[y1:y2, x1:x2]
    h0, w0 = cell_full.shape[:2]

    dx = max(1, int(w0 * inset_ratio))
    dy = max(1, int(h0 * inset_ratio))
    cell = cell_full[dy:h0 - dy, dx:w0 - dx]
    h, w = cell.shape[:2]
    if h < 6 or w < 6:
        return {i: 0 for i in range(1, 10)}

    bw = binarize_white_foreground(cell, thr=thr)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    bw = remove_straight_grid_lines(bw)   # ✅ NEW：扣掉边框/格线
    # border suppress
    bw[:pad, :] = 0
    bw[-pad:, :] = 0
    bw[:, :pad] = 0
    bw[:, -pad:] = 0

    xs = [0, w // 3, (2 * w) // 3, w]
    ys = [0, h // 3, (2 * h) // 3, h]

    counts: Dict[int, int] = {}
    idx = 1
    for r in range(3):
        for c in range(3):
            patch = bw[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]
            counts[idx] = int(np.count_nonzero(patch))
            idx += 1

    if save_debug:
        vis = cell.copy()
        if len(vis.shape) == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

        for xx in xs[1:-1]:
            cv2.line(vis, (xx, 0), (xx, h - 1), (0, 255, 0), 1)
        for yy in ys[1:-1]:
            cv2.line(vis, (0, yy), (w - 1, yy), (0, 255, 0), 1)

        idx = 1
        for r in range(3):
            for c in range(3):
                cx = (xs[c] + xs[c + 1]) // 2
                cy = (ys[r] + ys[r + 1]) // 2
                cv2.putText(
                    vis,
                    str(counts[idx]),
                    (max(0, cx - 18), max(15, cy)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                idx += 1

        out = DEBUG_STEP2_DIR / f"nine_{sanitize_id(clue_id)}__{sanitize_id(cell_id)}.png"
        cv2.imwrite(str(out), vis)

    return counts


def scan_candidates_nine_counts(
    grid_img: np.ndarray,
    coordinates: dict,
    candidates: List[NeighborCandidate],
    clue_id: str,
    thr: int = 200,
) -> Dict[str, Dict[int, int]]:
    return {
        c.neighbor_id: nine_patch_white_counts(
            grid_img,
            coordinates[c.neighbor_id],
            cell_id=c.neighbor_id,
            clue_id=clue_id,
            thr=thr,
            save_debug=True,
        )
        for c in candidates
    }


def _contact_patches_for_side(side: str):
    return {"up": [7, 8, 9], "down": [1, 2, 3], "left": [3, 6, 9], "right": [1, 4, 7]}[side]
def key_patches_for_side(side: str):
    """
    Patches near the clue-contact corner + arrow base region.
    Based on your rule:
      - up candidate: 7,4,5  (near bottom-left + center)
      - down candidate: 1,4,5 (near top-left + center)
    Symmetry extension (useful later):
      - left candidate: 3,6,5 (near top-right/mid-right + center)
      - right candidate: 1,4,5 or 1,4,7 (depends on your arrow style; see note below)
    """
    return {
        "up":   [7, 4, 5],
        "down": [1, 4, 5],
        "left": [2, 3, 5],
        "right":[2, 3, 5],
    }[side]


def pick_best_answer_cell_by_ninegrid(
    candidates: List[NeighborCandidate],
    nine_counts_map: Dict[str, Dict[int, int]],
    min_total: int = 200,
):
    side_map = {c.neighbor_id: c.side for c in candidates}
    best_id = None
    best_score = -1e18
    rows = []
        # --- NEW: local key-patch compare for typical 2-candidate cases ---
    if len(candidates) == 2:
        a, b = candidates[0].neighbor_id, candidates[1].neighbor_id
        sa, sb = candidates[0].side, candidates[1].side

    # 仅在上下对决或左右对决时启用（最稳定）
        vertical = {sa, sb} == {"up", "down"}
        horizontal = {sa, sb} == {"left", "right"}

        if vertical or horizontal:
            ca = nine_counts_map[a]
            cb = nine_counts_map[b]

            ka = key_patches_for_side(sa)
            kb = key_patches_for_side(sb)

            suma = sum(ca[i] for i in ka)
            sumb = sum(cb[i] for i in kb)

        # 设一个“明显差距”阈值，避免噪声导致误判
        # 用相对阈值更稳：差距至少占较大者的 8%
            big = max(suma, sumb, 1)
            if abs(suma - sumb) >= 0.08 * big:
                best_id = a if suma > sumb else b
                rows = [
                    (a, float(suma), sum(ca.values()), f"KEYPATCH side={sa} patches={ka} sum={suma}"),
                    (b, float(sumb), sum(cb.values()), f"KEYPATCH side={sb} patches={kb} sum={sumb}"),
                ]
                return best_id, rows

    # ✅ 新增：最大 total
    max_total = 0
    for _cid, _counts in nine_counts_map.items():
        max_total = max(max_total, sum(_counts.values()))

    for cid, counts in nine_counts_map.items():
        total = sum(counts.values())
        if total < min_total:
            rows.append((cid, -1e9, total, "REJECT(total too small)"))
            continue

        # ✅ 新增：相对阈值拒绝
        if max_total > 0 and total < 0.25 * max_total:
            rows.append((cid, -1e9, total, f"REJECT(too small vs max_total={max_total})"))
            continue

        side = side_map.get(cid)
        if side is None:
            rows.append((cid, -1e9, total, "REJECT(no side info)"))
            continue

        c1, c2, c3 = counts[1], counts[2], counts[3]
        c4, c5, c6 = counts[4], counts[5], counts[6]
        c7, c8, c9 = counts[7], counts[8], counts[9]

        edges_cross = c2 + c4 + c6 + c8
        corners = c1 + c3 + c7 + c9
        center = c5
        max_patch = max(counts.values())
        second_patch = sorted(counts.values(), reverse=True)[1]

        contact = sum(counts[i] for i in _contact_patches_for_side(side))
        contact_ratio = contact / total

        top = c1 + c2 + c3
        top_ratio = top / total
        top_uniform = 1.0 - (max(c1, c2, c3) - min(c1, c2, c3)) / max(1, max(c1, c2, c3))
        noise_penalty = 0.8 * top if (top_ratio > 0.55 and top_uniform > 0.70) else 0.0

        concentration = max_patch / total
        contrast = (max_patch - second_patch) / max(1, total)
        edge_bias = edges_cross / total
        corner_bias = corners / total
        center_penalty = center / total
        
        contact = sum(counts[i] for i in _contact_patches_for_side(side))
        contact_ratio = contact / total

        # ✅ NEW: contact-artifact detector (边框线伪装成 contact=1.0 的情况)
        def _uniform3(a, b, c):
            mx, mn = max(a, b, c), min(a, b, c)
            return 1.0 - (mx - mn) / max(1, mx)

        c1,c2,c3 = counts[1],counts[2],counts[3]
        c4,c5,c6 = counts[4],counts[5],counts[6]
        c7,c8,c9 = counts[7],counts[8],counts[9]

        # contact band 的三块，比如 right -> [1,4,7]
        band_ids = _contact_patches_for_side(side)
        b = [counts[i] for i in band_ids]
        band_sum = sum(b)
        band_ratio = band_sum / max(1, total)
        band_uniform = _uniform3(b[0], b[1], b[2])

        center_ratio = c5 / max(1, total)

        # 其它区域最大占比（越小越说明“只有一条边框线”）
        non_band_sum = total - band_sum
        non_band_ratio = non_band_sum / max(1, total)

        # 极端模式：contact 几乎占满 + 三块很均匀 + 中心很空 + 其它区域几乎空
        if band_ratio > 0.85 and band_uniform > 0.78 and center_ratio < 0.05 and non_band_ratio < 0.20:
            rows.append((cid, -1e9, total, "REJECT(contact_is_border_artifact)"))
            continue
        score = (
            3.0 * contact_ratio
            + 2.0 * concentration
            + 1.2 * edge_bias
            + 0.6 * corner_bias
            + 1.0 * contrast
            - 1.0 * center_penalty
        ) * 10000.0 - noise_penalty

        msg = f"side={side}, contact={contact_ratio:.2f}, conc={concentration:.2f}, edge={edge_bias:.2f}, noise={noise_penalty:.0f}"
        rows.append((cid, score, total, msg))

        if score > best_score:
            best_score = score
            best_id = cid

    return best_id, rows


def _opposite(name: str) -> str:
    return {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}[name]


def _contact_edge_from_side(side_from_clue: str) -> str:
    return {"up": "DOWN", "down": "UP", "left": "RIGHT", "right": "LEFT"}[side_from_clue]


def direction_from_nine_counts(
    counts: Dict[int, int],
    side_from_clue: str,
    min_total: int = 200,
    tie_ratio: float = 0.88,
    prefer_weight: float = 1.15,
    invert: bool = True,
):
    """
    Direction purely from 3x3 counts.
    Invert=True fixes your 'UP<->DOWN and LEFT<->RIGHT flipped' phenomenon.
    """
    total = sum(counts.values())
    if total < min_total:
        return Direction.NONE, {"reason": "total too small", "total": total}

    edges = {
        "UP": counts[1] + counts[2] + counts[3],
        "DOWN": counts[7] + counts[8] + counts[9],
        "LEFT": counts[1] + counts[4] + counts[7],
        "RIGHT": counts[3] + counts[6] + counts[9],
    }
    # -------------------------------
    # NEW: classify arrow type + template direction
    # -------------------------------
    c1,c2,c3 = counts[1],counts[2],counts[3]
    c4,c5,c6 = counts[4],counts[5],counts[6]
    c7,c8,c9 = counts[7],counts[8],counts[9]

    center_ratio = c5 / max(1, total)
    cross_ratio  = (c2 + c4 + c6 + c8) / max(1, total)

    # 你说的两类：贴边型 vs 连接线型（用 center + cross 更稳）
    has_line = (center_ratio >= 0.06)

    if has_line:
        # 连接线型：用模板判断方向（不要用 edge 最大边）
        score_right = c4 + 0.6*c5 + 0.3*c1
        score_down  = c2 + 0.6*c5 + 0.3*c3
        score_left  = c6 + 0.6*c5 + 0.3*c3
        score_up    = c8 + 0.6*c5 + 0.3*c7

        scores = {
            Direction.RIGHT: score_right,
            Direction.DOWN:  score_down,
            Direction.LEFT:  score_left,
            Direction.UP:    score_up,
        }
        direction = max(scores, key=scores.get)

        dbg = {
            "total": total,
            "edges": edges,
            "rule": "with_line_template",
            "center_ratio": round(center_ratio, 3),
            "cross_ratio": round(cross_ratio, 3),
            "scores": {k.name: round(v, 1) for k, v in scores.items()},
            "side_from_clue": side_from_clue,
        }
        return direction, dbg

    else:
        # 贴边型：方向直接等于候选相对位置（你说的规则）
        direction = _direction_from_side(side_from_clue)
        dbg = {
            "total": total,
            "edges": edges,
            "rule": "edge_only_direction_from_side",
            "center_ratio": round(center_ratio, 3),
            "cross_ratio": round(cross_ratio, 3),
            "side_from_clue": side_from_clue,
        }
        return direction, dbg
def _parse_cell_id(cell_id: str) -> Tuple[int, int]:
    m = re.match(r"^\(([A-Z]),\s*(\d+)\)$", cell_id.strip())
    if not m:
        raise ValueError(f"Bad cell_id: {cell_id}")
    col = ord(m.group(1)) - ord("A")
    row = int(m.group(2)) - 1
    return row, col

def _make_cell_id(row: int, col: int) -> str:
    return f"({chr(ord('A') + col)},{row+1})"


def pick_diagonal_answer_cell_by_ninegrid(
    grid_img: np.ndarray,
    coordinates: dict,
    cell_info: dict,
    clue_id: str,
    thr: int = 200,
    save_debug: bool = True,
) -> Optional[str]:
    """
    对角兜底选答案格：
    检查 clue 的四个对角格：
      左上(-1,-1): sum(5,6,8,9)
      左下(+1,-1): sum(2,3,5,6)
      右上(-1,+1): sum(4,5,8,9)
      右下(+1,+1): sum(1,2,4,5)

    排除：
      - out of grid / 不在 coordinates
      - 该格本身是 clue（在 cell_info 里）
    返回 sum 最大的那个 cell_id；若没有候选返回 None
    """
    r, c = _parse_cell_id(clue_id)

    diag_rules = {
        (-1, -1): [5, 6, 8, 9],  # left-up
        ( 1, -1): [2, 3, 5, 6],  # left-down
        (-1,  1): [4, 5, 8, 9],  # right-up
        ( 1,  1): [1, 2, 4, 5],  # right-down
    }

    best_id = None
    best_sum = -1

    for (dr, dc), patches in diag_rules.items():
        rr, cc = r + dr, c + dc
        if rr < 0 or cc < 0:
            continue

        diag_id = _make_cell_id(rr, cc)
        if diag_id not in coordinates:
            continue
        if diag_id in cell_info:  # 对角格是题目格，排除
            continue

        counts = nine_patch_white_counts(
            grid_img,
            coordinates[diag_id],
            cell_id=diag_id,
            clue_id=clue_id,
            thr=thr,
            save_debug=save_debug,
        )
        s = sum(counts[i] for i in patches)

        if s > best_sum:
            best_sum = s
            best_id = diag_id

    return best_id


def side_from_clue_for_diagonal(clue_id: str, arrow_id: str) -> str:
    """
    对角时给 direction_from_nine_counts 一个 side_from_clue（up/down/left/right）。
    这里用“横向优先”：
      dc=+1 -> right, dc=-1 -> left, 否则用 up/down
    """
    r1, c1 = _parse_cell_id(clue_id)
    r2, c2 = _parse_cell_id(arrow_id)
    dr, dc = (r2 - r1), (c2 - c1)

    if dc > 0:
        return "right"
    if dc < 0:
        return "left"
    if dr > 0:
        return "down"
    return "up"
