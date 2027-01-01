"""
Phase 6 Deliverable Generator.
Reads the completed 5-round training log, strategy evolution, and 3 unseen final puzzles to:
  1. Verify all 3 final puzzles against check_puzzle.py
  2. Export a readable crossword preview (`data/outputs/puzzle_preview.md`)
  3. Generate a complete, data-backed 1-page report (`REPORT.md`)

Usage:
    python generate_report.py
"""

from pathlib import Path
from typing import List

from check_puzzle import check as validate_puzzle_dict
from config import (
    BASE_DIR,
    CREATOR_MODEL,
    FINAL_OUTPUT_DIR,
    IMPROVEMENT_LOG_PATH,
    LLM_PROVIDER,
    PLAYER_MODEL,
    STRATEGY_DIR,
)
from src.models import CreatorStrategy, ImprovementLog, PuzzleOutput
from src.self_improver import compute_target_error


def _load_final_puzzles() -> List[PuzzleOutput]:
    puzzles: List[PuzzleOutput] = []
    for idx in (1, 2, 3):
        path = FINAL_OUTPUT_DIR / f"final-{idx}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run `python run_final.py` before generating the report."
            )
        puzzles.append(
            PuzzleOutput.model_validate_json(path.read_text(encoding="utf-8"))
        )
    return puzzles


def _write_puzzle_preview(puzzles: List[PuzzleOutput], out_path: Path) -> None:
    lines = ["# Final Unseen Puzzles — Visual Playability Preview", ""]
    for p in puzzles:
        scores = {pl.persona: pl.words_solved for pl in p.plays}
        err = compute_target_error(scores)
        lines.append(f"## `{p.puzzle_id}` — {p.news_date} (Target Error: {err})")
        lines.append(
            f"**Scores:** Sports Fan `{scores['sports_fan']}/8` | "
            f"Entertainment Fan `{scores['entertainment_fan']}/8` | "
            f"Current Affairs Fan `{scores['current_affairs_fan']}/8`"
        )
        lines.append("")
        lines.append("```text")
        for row in p.grid:
            lines.append(" ".join(row))
        lines.append("```")
        lines.append("")
        lines.append("| ID | Topic | Answer | Clue | Source Headline |")
        lines.append("| :---: | :--- | :--- | :--- | :--- |")
        for w in p.words:
            lines.append(
                f"| {w.id} | `{w.topic}` | **{w.answer}** | {w.clue} | {w.source.title} |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def _detect_letter_count_slips(puzzles: List[PuzzleOutput]) -> int:
    """Counts how many non-empty guesses across final puzzles had the wrong letter length."""
    slips = 0
    for p in puzzles:
        lengths = {w.id: len(w.answer) for w in p.words}
        for play in p.plays:
            for att in play.attempts:
                if att.guess and len(att.guess) != lengths.get(att.word, 0):
                    slips += 1
    return slips


def generate_deliverables() -> None:
    if not IMPROVEMENT_LOG_PATH.exists():
        raise FileNotFoundError(
            f"Missing {IMPROVEMENT_LOG_PATH}. Run `python run_training.py` first."
        )

    log = ImprovementLog.model_validate_json(
        IMPROVEMENT_LOG_PATH.read_text(encoding="utf-8")
    )
    strat_0 = CreatorStrategy.model_validate_json(
        (STRATEGY_DIR / "round_0.json").read_text(encoding="utf-8")
    )
    strat_5 = CreatorStrategy.model_validate_json(
        (STRATEGY_DIR / f"round_{len(log.rounds)}.json").read_text(encoding="utf-8")
    )
    final_puzzles = _load_final_puzzles()

    # 1. Validate all 3 final puzzles with check_puzzle.py
    validation_status = []
    for p in final_puzzles:
        errs = validate_puzzle_dict(p.model_dump())
        if errs:
            raise RuntimeError(f"{p.puzzle_id} FAILED check_puzzle.py: {errs}")
        validation_status.append(f"`{p.puzzle_id}.json`: PASS")

    # 2. Export human-readable preview of the 3 final puzzles
    preview_path = BASE_DIR / "data" / "outputs" / "puzzle_preview.md"
    _write_puzzle_preview(final_puzzles, preview_path)

    # 3. Compute objective metrics for honest evaluation
    r1 = log.rounds[0]
    r_last = log.rounds[-1]
    avg_train_early = sum(r.total_target_error for r in log.rounds[:2]) / min(
        2, len(log.rounds)
    )
    avg_train_late = sum(r.total_target_error for r in log.rounds[-2:]) / min(
        2, len(log.rounds)
    )

    final_rows = []
    final_errors = []
    final_in_band = 0
    for p in final_puzzles:
        s = {pl.persona: pl.words_solved for pl in p.plays}
        err = compute_target_error(s)
        final_errors.append(err)
        final_in_band += sum(1 for v in s.values() if 5 <= v <= 6)
        final_rows.append(
            f"| `{p.puzzle_id}` | {p.news_date} | {s['sports_fan']}/8 | "
            f"{s['entertainment_fan']}/8 | {s['current_affairs_fan']}/8 | {err} |"
        )

    avg_final_err = sum(final_errors) / len(final_errors)
    length_slips = _detect_letter_count_slips(final_puzzles)

    if avg_final_err < r1.total_target_error and final_in_band >= 3:
        improvement_verdict = (
            f"**Yes — measurable and generalized.** Target error fell from **{r1.total_target_error}** "
            f"in Round 1 (early avg **{avg_train_early:.1f}**) to **{r_last.total_target_error}** by Round {r_last.round_number} "
            f"(late avg **{avg_train_late:.1f}**), and averaged **{avg_final_err:.1f}** across the "
            f"3 unseen final days ({final_in_band}/9 persona runs landed squarely inside the 5–6 target band)."
        )
    elif avg_final_err < r1.total_target_error:
        improvement_verdict = (
            f"**Modest improvement with high day-to-day variance.** Training target error dropped from "
            f"**{r1.total_target_error}** in Round 1 (early avg **{avg_train_early:.1f}**) to **{r_last.total_target_error}** "
            f"in Round {r_last.round_number}, and unseen final days averaged **{avg_final_err:.1f}** "
            f"(lower than the Round 1 baseline, though only {final_in_band}/9 runs landed inside the exact 5–6 band). "
            f"Daily news vocabulary variance and an 8B local model's clue calibration remained the primary bottlenecks."
        )
    else:
        improvement_verdict = (
            f"**Mixed — training improved, but unseen generalization remained noisy.** Training error moved from "
            f"**{r1.total_target_error}** in Round 1 to **{r_last.total_target_error}** in Round {r_last.round_number}, "
            f"while unseen final days averaged **{avg_final_err:.1f}** ({final_in_band}/9 runs in the 5–6 band). "
            f"Daily news vocabulary variance and an 8B local model's clue calibration remained the primary bottlenecks."
        )

    # Summarize concise learned rules/notes
    learned_bullets = (
        "\n".join(f"  - {note}" for note in strat_5.notes_from_previous_rounds[-4:])
        or "  - Shifted toward headline-anchored, shorter, higher-intersection clues."
    )

    train_table_rows = "\n".join(
        f"| R{r.round_number} | {r.news_date} | {r.scores['sports_fan']}/8 | "
        f"{r.scores['entertainment_fan']}/8 | {r.scores['current_affairs_fan']}/8 | {r.total_target_error} |"
        for r in log.rounds
    )

    report_md = f"""# Self-Improving News Crossword Engine — One-Page Technical Report

## 1. Key Design & Model Choices
- **Hybrid Creator (LLM + Deterministic Solver):** LLMs struggle with 2D spatial geometry, so puzzle creation is decoupled into (a) topic-wise candidate mining via LLM with strict **verbatim whole-word grounding** against each article's headline or body excerpt, and (b) a pure-Python randomized backtracking packer (`src/grid_builder.py`) that guarantees connected $9\\times9$ grids, zero unintended parallel runs, and exact `check_puzzle.py` numbering while optimizing topic targets, headline depth ratio, and intersection density.
- **News Pipeline:** Uses The Guardian Open Platform API with strict `published_date == news_date` filtering and local JSON caching. Unlike truncated free news APIs, it supplies complete article bodies required to enforce the full-article vs. headline-only persona split.
- **Frozen 2-Pass Player:** Runs at `temperature=0.0` with zero cross-puzzle memory and zero access to answers. Each persona solves in two passes—attempting 2–3 high-confidence clues first to reveal crossing letters on a masked board, then solving remaining clues—while Python deterministically enforces consecutive-miss give-up limits (`3`, `4`, `6`).
- **Externalized Self-Improvement Loop:** The Creator's behavior is controlled by a versioned `CreatorStrategy` JSON (`topic_targets`, `headline_clue_ratio`, `topic_depth_guidance`, `clue_style_rules`, word lengths, intersection target, and rolling lessons). After each round, deterministic Python diagnostics classify every word (home-fan misses, outsider solves, streak killers) before a Critic LLM proposes damped (`±0.20` ratio cap) updates automatically.
- **Models & Runtime:** Ran locally via **{LLM_PROVIDER.upper()}** (`Creator/Critic: {CREATOR_MODEL}`, `Player: {PLAYER_MODEL}`, `num_ctx=8192`) to eliminate cloud rate-limit variance and keep the 5-round loop fully reproducible with zero API cost. All 3 final deliverables pass validation ({", ".join(validation_status)}).

## 2. Approaches Rejected (and Why)
- **End-to-end LLM grid generation:** Rejected early; LLMs routinely violate $9\\times9$ bounds, produce disconnected islands, or create illegal adjacent 2-letter runs.
- **Single-shot blind Player guessing:** Rejected because real crossword solving relies on crossing letters; a 2-pass board reveal makes intersection density a meaningful optimization lever for the Creator.
- **Unbounded prompt rewriting & cloud free-tier inference:** Unconstrained strategy rewrites caused oscillation between rounds (fixed via step damping), and free cloud tiers hit daily token caps mid-loop (solved by switching to local Ollama while preserving Groq fallback).

## 3. What the Creator Learned (Rounds 1 → {len(log.rounds)})
- **Parameter shift:** `headline_clue_ratio` moved from **`{strat_0.headline_clue_ratio}` → `{strat_5.headline_clue_ratio}`**; `topic_targets` adapted from `{strat_0.topic_targets}` → `{strat_5.topic_targets}`; preferred length tuned to **`{strat_5.preferred_word_length_min}–{strat_5.preferred_word_length_max}` letters** with **`{strat_5.min_intersections_target}` target intersections**.
- **Key learned principles:**
{learned_bullets}

## 4. Did It Truly Improve? (Training vs. Unseen Final Run)
{improvement_verdict}

| Run | Date | Sports Fan | Entertainment Fan | Current Affairs Fan | Target Error |
| :---: | :---: | :---: | :---: | :---: | :---: |
{train_table_rows}
{chr(10).join(final_rows)}

*(Target: 5–6 words solved per persona; Target Error = sum of distances outside `[5, 6]`, where `0` is optimal.)*

## 5. Where the AI Player Differs from a Real Human
- **Pretraining knowledge leakage:** Even when restricted to headlines on non-favorite topics, an LLM retains broad cultural/sports priors and can occasionally infer well-known entities a real skimmer would not connect.
- **Letter-counting & spatial slips:** Unlike a human staring at fixed grid boxes, LLMs tokenize subwords and still occasionally submit wrong-length guesses (observed **{length_slips}** length-mismatch guesses across the 3 final puzzles).
- **Rigid search vs. human intuition:** The 2-pass player commits to ordered moves rather than fluidly bouncing back and forth across single crossing letters, and it never experiences human "aha!" wordplay satisfaction or fatigue beyond the mechanical consecutive-miss counter.
"""

    report_path = BASE_DIR / "REPORT.md"
    report_path.write_text(report_md.strip() + "\n", encoding="utf-8")

    print("============================================================")
    print("PHASE 6 DELIVERABLES GENERATED SUCCESSFULLY")
    print("============================================================")
    print(f"  1. Validation status : {', '.join(validation_status)}")
    print(f"  2. Puzzle preview    : {preview_path}")
    print(f"  3. One-page report   : {report_path}")


if __name__ == "__main__":
    generate_deliverables()
