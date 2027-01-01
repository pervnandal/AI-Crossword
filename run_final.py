"""
Final evaluation run on 3 unseen days of news using the learned Round 5 strategy.

Usage:
    python run_final.py
    python run_final.py --dates 2026-12-29 2026-12-30 2026-12-31 --strategy-version 5
"""

import argparse
import time
from typing import List

from config import API_CALL_PAUSE_SEC, FINAL_OUTPUT_DIR, STRATEGY_DIR
from run_training import generate_and_play_validated
from src.models import CreatorStrategy
from src.self_improver import compute_target_error

DEFAULT_FINAL_DATES = ["2026-12-29", "2026-12-30", "2026-12-31"]


def run_final_evaluation(dates: List[str], strategy_version: int = 5) -> None:
    strategy_path = STRATEGY_DIR / f"round_{strategy_version}.json"
    if not strategy_path.exists():
        raise FileNotFoundError(
            f"Learned strategy not found at {strategy_path}. Run `python run_training.py` first."
        )

    learned_strategy = CreatorStrategy.model_validate_json(
        strategy_path.read_text(encoding="utf-8")
    )

    print("============================================================")
    print(f"RUNNING FINAL EVALUATION ON {len(dates)} UNSEEN DATES")
    print(f"Loaded frozen strategy : {strategy_path}")
    print(f"Unseen final dates     : {', '.join(dates)}")
    print("============================================================")

    summary_rows = []
    saved_paths = []

    for idx, news_date in enumerate(dates, start=1):
        puzzle_id = f"final-{idx}"
        print(
            f"\n-------------------- {puzzle_id.upper()} ({news_date}) --------------------"
        )

        completed_puzzle = generate_and_play_validated(
            puzzle_id=puzzle_id,
            news_date=news_date,
            strategy=learned_strategy,
        )

        out_path = FINAL_OUTPUT_DIR / f"{puzzle_id}.json"
        out_path.write_text(
            completed_puzzle.model_dump_json(indent=2), encoding="utf-8"
        )
        saved_paths.append(out_path)

        scores = {p.persona: p.words_solved for p in completed_puzzle.plays}
        err = compute_target_error(scores)
        summary_rows.append((puzzle_id, news_date, scores, err))
        print(f"  [PASS] Validated & saved {out_path}")

        if idx < len(dates) and API_CALL_PAUSE_SEC:
            time.sleep(4)

    print("\n============================================================")
    print("FINAL UNSEEN EVALUATION SUMMARY")
    print("============================================================")
    for pid, d, s, err in summary_rows:
        print(
            f"  {pid} ({d}): "
            f"sports={s['sports_fan']}/8, "
            f"ent={s['entertainment_fan']}/8, "
            f"affairs={s['current_affairs_fan']}/8 "
            f"| target_error={err}"
        )

    print("\nVerify all final files with the official checker:")
    paths_str = " ".join(str(p) for p in saved_paths)
    print(f"  python check_puzzle.py {paths_str}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate the 3 final unseen crosswords."
    )
    parser.add_argument(
        "--dates",
        nargs="+",
        default=DEFAULT_FINAL_DATES,
        help="3 unseen ISO dates (YYYY-MM-DD), including the day before you submit.",
    )
    parser.add_argument(
        "--strategy-version",
        type=int,
        default=5,
        help="Which saved strategy round to load (default: 5).",
    )
    args = parser.parse_args()
    run_final_evaluation(args.dates, args.strategy_version)
