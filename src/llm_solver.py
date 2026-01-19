from typing import List, Dict
from google import genai
import json
from pathlib import Path
import time
import random
from google.genai.errors import ClientError, ServerError, APIError


# ================
#  GEMINI API
# ================

client = genai.Client(api_key="AIzaSyBb1aQqcktt4CcugJZtgo5SI_DsSlHUIcQ")  


# ============================================================
# 1.  3 mögliche Lösungenc
# ============================================================

def ask_llm_candidates(question: str, length: int, k: int = 3) -> List[str]:
    prompt = f"""
Du löst deutsche Kreuzworträtsel.

Hinweis (OCR): {question}
Wortlänge: {length}

WICHTIG:
- NUR Wörter, keine Nummern/Zeichen/Erklärungen.
- Ein Wort pro Zeile.
- Nur Buchstaben A–Z verwenden. Umlaute werden wie folgt ersetzt: Ä → AE, Ö → OE, Ü → UE, ß → SS.
- Maximal {k} Vorschläge.
- Wenn mehrere Lösungen möglich sind, sortiere sie nach Wahrscheinlichkeit (die wahrscheinlichste zuerst).
- Du MUSST mindestens eine Lösung liefern.
""".strip()

    max_attempts = 8
    base_delay = 2.0     # seconds
    max_delay = 60.0     # cap

    last_err = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            # 成功就跳出循环
            text = resp.text or ""
            break

        except (ServerError, ClientError, APIError) as e:
            last_err = e
            msg = str(e)

            # 429 / 503 / 5xx 通常都值得重试
            retryable = ("429" in msg) or ("503" in msg) or ("UNAVAILABLE" in msg) or ("overloaded" in msg) or ("500" in msg) or ("502" in msg) or ("504" in msg)
            if not retryable or attempt == max_attempts:
                raise

            # 指数退避 + 抖动
            sleep_s = min(max_delay, base_delay * (2 ** (attempt - 1)))
            sleep_s = sleep_s * (0.7 + 0.6 * random.random())  # jitter: 0.7x~1.3x

            print(f"⏳ Temporary error (attempt {attempt}/{max_attempts}): {msg}")
            print(f"   -> Sleep {sleep_s:.1f}s then retry...")
            time.sleep(sleep_s)

    else:
        # 理论上不会到这里
        raise last_err

    # 解析候选
    lines = text.split("\n")
    candidates = []
    for line in lines:
        w = line.strip().replace(".", "").replace("-", "").replace(" ", "")
        if len(w) == length:
            candidates.append(w.upper())

    # 去重 + 截断
    return list(dict.fromkeys(candidates))[:k]




# ============================================================
# 2. difficulty（length）
# ============================================================

def compute_difficulty(cell: Dict) -> float:
    length = cell.get("answer_length") or 0

    if length <= 3: return 1
    if length <= 4: return 2
    if length <= 6: return 3
    return 4


# ============================================================
# 3. Starte LLM Crossword Solver (simple version)
# ============================================================

def solve_cells_simple(cells: List[Dict]) -> List[Dict]:
    ordered = sorted(cells, key=compute_difficulty)

    print("\n=== Starte LLM Crossword Solver (simple version) ===\n")

    for idx, cell in enumerate(ordered, start=1):
        q = cell["question"]
        length = cell["answer_length"]

        print(f"{idx}. Frage: {q} (Länge {length})")

        candidates = ask_llm_candidates(q, length, k=3)
        print(f"   LLM candidates: {candidates}")

        if not candidates:
            print("   ❌ no candidates\n")
            cell["answer"] = None
            cell["candidates"] = []
            continue

        answer = candidates[0]
        print(f"   ✔ get answer: {answer}\n")

        cell["candidates"] = candidates
        cell["answer"] = answer

    print("=== Fertig ===\n")
    return ordered


# ============================================================
# 4. JSON → LLM → JSON
# ============================================================

def main():
    in_path = Path("output/llm_cells.json")
    out_path = Path("output/llm_answers.json")

    if not in_path.exists():
        raise FileNotFoundError(
            "output/llm_cells.json not found. Run test.py first."
        )

    with open(in_path, "r", encoding="utf-8") as f:
        cells = json.load(f)

    print(f"Loaded {len(cells)} cells for LLM")

    solved = solve_cells_simple(cells)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(solved, f, ensure_ascii=False, indent=2)

    print(f"✅ LLM answers saved to: {out_path}")


if __name__ == "__main__":
    main()