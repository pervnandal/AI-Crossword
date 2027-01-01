"""
Single-command 5-round self-improvement loop.

Usage:
    python run_training.py
    python run_training.py --dates 2026-12-18 2026-12-19 2026-12-20 2026-12-21 2026-12-22
"""

import argparse
import time
from pathlib import Path
from typing import List

from check_puzzle import check as validate_puzzle_dict
from config import (
    API_CALL_PAUSE_SEC,
    IMPROVEMENT_LOG_PATH,
    STRATEGY_DIR,
    TRAINING_OUTPUT_DIR,
)
from src.creator_agent import create_puzzle, save_strategy
from src.models import CreatorStrategy, ImprovementLog, PuzzleOutput, RoundLogEntry
from src.news_fetcher import fetch_daily_news
from src.player_agent import play_all_personas
from src.self_improver import reflect_and_improve

DEFAULT_TRAINING_DATES = [
    "2026-12-18",
    "2026-12-19",
    "2026-12-20",
    "2026-12-21",
    "2026-12-22",
]

MAX_GENERATION_ATTEMPTS = 3


def generate_and_play_validated(
    puzzle_id: str,
    news_date: str,
    strategy: CreatorStrategy,
) -> PuzzleOutput:
    """
    Fetches news, creates a puzzle, simulates all 3 frozen personas,
    and automatically validates against check_puzzle.py (retrying on any failure).
    """
    news_bundle = fetch_daily_news(news_date)
    if len(news_bundle.articles) < 12:
        raise RuntimeError(
            f"Too few articles fetched for {news_date} ({len(news_bundle.articles)}). "
            "Pick another date with normal news coverage."
        )

    last_errors: List[str] = []
    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
        try:
            puzzle, _ = create_puzzle(puzzle_id, news_bundle, strategy)
            completed = play_all_personas(puzzle, news_bundle)

            errors = validate_puzzle_dict(completed.model_dump())
            if not errors:
                return completed

            last_errors = errors
            print(
                f"  [Validator] Attempt {attempt}/{MAX_GENERATION_ATTEMPTS} failed "
                f"check_puzzle.py: {errors}"
            )
        except Exception as exc:
            if "DAILY quota exhausted" in str(exc):
                raise
            last_errors = [str(exc)]
            print(
                f"  [Pipeline] Attempt {attempt}/{MAX_GENERATION_ATTEMPTS} error: {exc}"
            )

        if API_CALL_PAUSE_SEC:
            time.sleep(3)

    raise RuntimeError(
        f"Failed to produce a valid puzzle for {puzzle_id} ({news_date}) "
        f"after {MAX_GENERATION_ATTEMPTS} attempts. Last errors: {last_errors}"
    )


def write_markdown_log(log: ImprovementLog, md_path: Path) -> None:
    """Writes a clean human-readable companion to improvement_log.json."""
    lines = [
        "# Crossword Engine — 5-Round Self-Improvement Log",
        "",
        "| Round | Date | Sports Fan | Entertainment Fan | Current Affairs Fan | Target Error |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in log.rounds:
        sf = f"{r.scores['sports_fan']}/8{' (quit)' if r.gave_up['sports_fan'] else ''}"
        ef = f"{r.scores['entertainment_fan']}/8{' (quit)' if r.gave_up['entertainment_fan'] else ''}"
        cf = f"{r.scores['current_affairs_fan']}/8{' (quit)' if r.gave_up['current_affairs_fan'] else ''}"
        lines.append(
            f"| {r.round_number} | {r.news_date} | {sf} | {ef} | {cf} | {r.total_target_error} |"
        )

    lines.append("")
    for r in log.rounds:
        lines.append(f"## Round {r.round_number} — {r.news_date} (`{r.puzzle_id}`)")
        lines.append(
            f"- **Scores:** sports_fan={r.scores['sports_fan']}/8, "
            f"entertainment_fan={r.scores['entertainment_fan']}/8, "
            f"current_affairs_fan={r.scores['current_affairs_fan']}/8 "
            f"(target error: {r.total_target_error})"
        )
        lines.append(f"- **Diagnosis:** {r.diagnosis}")
        lines.append("- **Changes made for next round:**")
        for change in r.changes_made:
            lines.append(f"  - {change}")
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")


def run_training_loop(dates: List[str]) -> None:
    start_ts = time.time()
    print("============================================================")
    print(f"STARTING {len(dates)}-ROUND UNATTENDED SELF-IMPROVEMENT LOOP")
    print(f"Training dates: {', '.join(dates)}")
    print("============================================================")

    # Always start clean from the untouched default Round 0 strategy
    current_strategy = CreatorStrategy(version=0)
    save_strategy(current_strategy)

    round_entries: List[RoundLogEntry] = []

    for round_num, news_date in enumerate(dates, start=1):
        puzzle_id = f"round-{round_num}"
        print(
            f"\n-------------------- ROUND {round_num}/{len(dates)} ({news_date}) --------------------"
        )
        print(
            f"Using Strategy v{current_strategy.version} | "
            f"topics={current_strategy.topic_targets} | "
            f"headline_ratio={current_strategy.headline_clue_ratio}"
        )

        completed_puzzle = generate_and_play_validated(
            puzzle_id=puzzle_id,
            news_date=news_date,
            strategy=current_strategy,
        )

        puzzle_path = TRAINING_OUTPUT_DIR / f"{puzzle_id}.json"
        puzzle_path.write_text(
            completed_puzzle.model_dump_json(indent=2), encoding="utf-8"
        )
        print(f"  [PASS] Validated & saved {puzzle_path}")

        print(f"  [Self-Improver] Analyzing Round {round_num} results...")
        next_strategy, log_entry = reflect_and_improve(
            round_number=round_num,
            puzzle=completed_puzzle,
            current_strategy=current_strategy,
            previous_rounds=round_entries,
        )

        save_strategy(next_strategy)
        round_entries.append(log_entry)

        log_obj = ImprovementLog(rounds=round_entries)
        IMPROVEMENT_LOG_PATH.write_text(
            log_obj.model_dump_json(indent=2), encoding="utf-8"
        )
        write_markdown_log(log_obj, IMPROVEMENT_LOG_PATH.with_suffix(".md"))

        print(f"  [Self-Improver] Target Error: {log_entry.total_target_error}")
        print(f"  [Self-Improver] Diagnosis: {log_entry.diagnosis}")
        print(
            f"  [Self-Improver] Saved updated strategy -> {STRATEGY_DIR / f'round_{next_strategy.version}.json'}"
        )

        current_strategy = next_strategy

        if round_num < len(dates) and API_CALL_PAUSE_SEC:
            print("  [Cooldown] Pausing 4s before next round...")
            time.sleep(4)

    elapsed = int(time.time() - start_ts)
    print("\n============================================================")
    print(f"TRAINING COMPLETE IN {elapsed // 60}m {elapsed % 60}s — SCORE PROGRESSION")
    print("============================================================")
    for r in round_entries:
        print(
            f"  Round {r.round_number} ({r.news_date}): "
            f"sports={r.scores['sports_fan']}/8, "
            f"ent={r.scores['entertainment_fan']}/8, "
            f"affairs={r.scores['current_affairs_fan']}/8 "
            f"| target_error={r.total_target_error}"
        )
    print(f"\nFinal learned strategy : {STRATEGY_DIR / f'round_{len(dates)}.json'}")
    print(f"Improvement log (JSON) : {IMPROVEMENT_LOG_PATH}")
    print(f"Improvement log (MD)   : {IMPROVEMENT_LOG_PATH.with_suffix('.md')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the 5-round crossword self-improvement loop."
    )
    parser.add_argument(
        "--dates",
        nargs="+",
        default=DEFAULT_TRAINING_DATES,
        help="List of 5 ISO dates (YYYY-MM-DD) for training rounds.",
    )
    args = parser.parse_args()
    run_training_loop(args.dates)
