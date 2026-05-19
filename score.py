"""
Interactive Quality Scorer
===========================
Opens a results CSV and walks you through each response so you can assign
a quality score (1-3) and optional notes.  Saves scores back into the same CSV.

Usage:
    python score.py results/mistral_7b_20240901_120000.csv
"""

import csv
import sys
import textwrap
from pathlib import Path


SCORE_LEGEND = "1=poor  2=acceptable  3=good"


def score_file(csv_path: Path) -> None:
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))

    if not rows:
        print("CSV is empty.")
        return

    unsorted = [r for r in rows if not r.get("quality_score")]
    if not unsorted:
        print("All rows already have quality scores.")
        return

    print(f"\nScoring {len(unsorted)} unscored rows in {csv_path.name}")
    print(f"Legend: {SCORE_LEGEND}")
    print("Press Enter to keep blank, or type a note after the score (e.g. '2 missing date field')\n")

    for row in unsorted:
        print("─" * 70)
        print(f"[{row['prompt_id']}]  task={row['task']}  model={row['model']}")
        if row.get("error"):
            print(f"  ERROR: {row['error']}")
            row["quality_score"] = "0"
            row["quality_notes"] = "api error"
            continue

        print("\nRESPONSE:")
        response = row.get("response", "").replace(" ↵ ", "\n")
        print(textwrap.indent(textwrap.fill(response, width=80), "  "))
        print(f"\n  tokens/s: {row.get('tokens_per_second', 'n/a')}  |  elapsed: {row.get('elapsed_seconds', 'n/a')}s")

        while True:
            raw = input(f"\nScore [{SCORE_LEGEND}]: ").strip()
            if not raw:
                break
            parts = raw.split(None, 1)
            score = parts[0]
            if score not in {"1", "2", "3"}:
                print("  Enter 1, 2, or 3.")
                continue
            row["quality_score"] = score
            row["quality_notes"] = parts[1] if len(parts) > 1 else ""
            break

    # Write back
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved scores to {csv_path}")


def compare_models(csv_paths: list[Path]) -> None:
    """Print a side-by-side quality + speed comparison across multiple result CSVs."""
    import pandas as pd

    frames = []
    for p in csv_paths:
        df = pd.read_csv(p)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined["quality_score"] = pd.to_numeric(combined["quality_score"], errors="coerce")
    combined["tokens_per_second"] = pd.to_numeric(combined["tokens_per_second"], errors="coerce")

    summary = (
        combined.groupby(["model", "task"])
        .agg(
            prompts=("prompt_id", "count"),
            avg_quality=("quality_score", "mean"),
            avg_tok_s=("tokens_per_second", "mean"),
        )
        .round(2)
    )

    print("\n── Model Comparison ──────────────────────────────────────────────────")
    print(summary.to_string())
    print("──────────────────────────────────────────────────────────────────────")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python score.py <results.csv> [results2.csv ...]")
        sys.exit(1)

    paths = [Path(p) for p in sys.argv[1:]]

    if len(paths) == 1:
        score_file(paths[0])
    else:
        # Multiple CSVs — assume already scored, just compare
        compare_models(paths)
