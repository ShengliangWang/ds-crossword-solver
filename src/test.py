from __future__ import annotations
from enum import Enum
import json
from pathlib import Path
import cv2
import numpy as np

from grid_extractor import extract_grid, Direction
from solver.step1_neighbors import scan_neighbors_step1
from solver.ninegrid import (
    nine_patch_white_counts,
    scan_candidates_nine_counts,
    pick_best_answer_cell_by_ninegrid,
    direction_from_nine_counts,
    pick_diagonal_answer_cell_by_ninegrid,
    side_from_clue_for_diagonal,
)
from solver.length import compute_length_from_arrow


def load_analysis_image() -> cv2.Mat:

    base_dir = Path(__file__).resolve().parent.parent  # neu/
    img_path = base_dir / "output" / "debug_bw_inv.png"
    print("Loading analysis image:", img_path)

    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Cannot load analysis image: {img_path}")
    return img


def annotate_result(vis, coordinates, cell_id: str, direction: Direction, length: int):
    """Draw direction+length text on a visualization image."""
    x1, y1 = coordinates[cell_id]["top_left"]
    text = f"{direction.value}({length})"
    cv2.putText(
        vis,
        text,
        (x1 + 3, y1 + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 0, 0),
        1,
        cv2.LINE_AA,
    )


def make_json_safe(obj):

    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, Enum):
        return obj.value
    # numpy scalar
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    # numpy arrays and objects with tolist()
    if hasattr(obj, "tolist"):
        try:
            return obj.tolist()
        except Exception:
            pass
    return obj

def export_llm_cells_json(cell_info: dict, out_path: Path):
    """
    Export cell_info to a LIST-based JSON for LLM usage
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cells = []

    for cell_id, info in cell_info.items():
        question = (info.get("text") or "").strip()
        length = int(info.get("answer_length") or 0)

        if not question or length <= 0:
            continue

        direction = info.get("direction")
        if isinstance(direction, Enum):
            direction = direction.value

        cells.append({
            "cell_id": cell_id,
            "question": question,
            "direction": direction,
            "answer_length": length,
            "arrow_cell": info.get("arrow_cell"),
        })

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cells, f, ensure_ascii=False, indent=2)

    print(f"✅ LLM cells JSON saved to: {out_path}")

def test_grid_extraction():
    print("Starting test...")

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    test_image = Path("Test Image/val02.jpg")     # hier schreiben bilder nummer
    print("Test image:", test_image.resolve())

    if not test_image.exists():
        raise FileNotFoundError(f"File {test_image} does not exist")

    original = cv2.imread(str(test_image))
    if original is None:
        raise FileNotFoundError("Unable to load original test image")

    try:
        print("Extracting grid...")
        indexed_grid, coordinates, cell_info = extract_grid(test_image)
        
        coord_path = output_dir / "coordinates.json"

        with open(coord_path, "w", encoding="utf-8") as f:
            json.dump(
                make_json_safe(coordinates),
                f,
                ensure_ascii=False,
                indent=2
            )

        print("Saved:", coord_path)


        # ✅ analysis image: black bg + white strokes
        grid_img = load_analysis_image()

        # Optional: visualize results on a copy of indexed_grid
        vis_grid = indexed_grid.copy()

        # -------- main loop: per clue --------
        for clue_id, info in cell_info.items():
            print(f"\n--- Clue {clue_id} ---")

            # Step1: neighbor candidates (use grid_img for debug visuals, but coords are same)
            candidates = scan_neighbors_step1(
                grid_img, coordinates, cell_info, clue_id, save_debug=True
            )

            # Step2: nine-grid counts for candidates
            nine_counts = scan_candidates_nine_counts(
                grid_img, coordinates, candidates, clue_id, thr=200
            )

            # Step2b: pick best answer cell
            best_id, rows = pick_best_answer_cell_by_ninegrid(
                candidates, nine_counts, min_total=200
            )

            # Debug ranking print
            print("==== NineGrid Ranking ====")
            for cid, score, total, msg in rows:
                print(f"{cid:8s} score={score:8.1f} total={total:5d}  {msg}")
            print("=> SELECTED ANSWER CELL:", best_id)
            
            if best_id is None:
                diag_id = pick_diagonal_answer_cell_by_ninegrid(
                     grid_img=grid_img,
                    coordinates=coordinates,
                    cell_info=cell_info,
                    clue_id=clue_id,
                    thr=200,
                    save_debug=True,
            )
                if diag_id is not None:
                    best_id = diag_id
                    info["arrow_cell"] = best_id
                    side = side_from_clue_for_diagonal(clue_id, best_id)
                    counts = nine_patch_white_counts(
                        grid_img,
                        coordinates[best_id],
                        cell_id=best_id,
                        clue_id=clue_id,
                        thr=200,
                        save_debug=True,
                    )
                    direction, dbg = direction_from_nine_counts(counts, side_from_clue=side)
                    info["direction"] = direction
                    length = compute_length_from_arrow(
                        grid_img=grid_img,
                        coordinates=coordinates,
                        cell_info=cell_info,
                        clue_id=clue_id,
                        arrow_cell=best_id,
                        direction=direction,
                        save_debug=True,
                    )           
                    info["answer_length"] = length
                    annotate_result(vis_grid, coordinates, clue_id, info["direction"], info["answer_length"])
                    continue
                
            info["arrow_cell"] = best_id
            # Step3: direction from nine-grid (needs side of best candidate)
            side_map = {c.neighbor_id: c.side for c in candidates}
            side = side_map[best_id]

            direction, dbg = direction_from_nine_counts(
                nine_counts[best_id], side_from_clue=side
            )
            print(f"[DIR] clue={clue_id} arrow={best_id} side={side} -> {direction} dbg={dbg}")

            info["direction"] = direction

            # Step4: length from arrow cell along direction (start at arrow cell, length=1)
            length = compute_length_from_arrow(
                grid_img=grid_img,
                coordinates=coordinates,
                cell_info=cell_info,
                clue_id=clue_id,
                arrow_cell=best_id,
                direction=direction,
                save_debug=True,
            )
            info["answer_length"] = length
            print(f"[LEN] clue={clue_id} arrow={best_id} dir={direction} length={length}")

            # annotate on visualization grid at clue cell
            annotate_result(vis_grid, coordinates, clue_id, info["direction"], info["answer_length"])

        # ---------- output ----------
        out1 = output_dir / "indexed_grid.jpg"
        cv2.imwrite(str(out1), indexed_grid)
        print("Saved:", out1)

        out2 = output_dir / "indexed_grid_with_dir_len.jpg"
        cv2.imwrite(str(out2), vis_grid)
        print("Saved:", out2)

        print(f"\nTotal cells: {len(coordinates)}")
        print(f"Clue cells: {len(cell_info)}")

        print("\nInformation about cells with questions:")
        for cell_id, info in cell_info.items():
            print(f"\nCell {cell_id}:")
            print(f"  Question: {info['text']}")
            print(f"  Direction: {info['direction'].value}")
            print(f"  Answer length: {info['answer_length']}")

        # ---------- display ----------
        scale = 0.8
        dim = (int(original.shape[1] * scale), int(original.shape[0] * scale))
        original_resized = cv2.resize(original, dim)
        vis_resized = cv2.resize(vis_grid, dim)
        
        
    except Exception as e:
        print(f"Detailed error: {str(e)}")
        import traceback
        print("Complete traceback:")
        print(traceback.format_exc())
    finally:
        if cell_info is not None:
            export_llm_cells_json(
                cell_info,
                Path("output") / "llm_cells.json"
            )
        else:
            print("⚠️ cell_info is None, skip JSON export")

if __name__ == "__main__":
    test_grid_extraction()
