import json
from typing import Dict, List, Tuple

from config import (
    CREATOR_MODEL,
    PERSONA_CONFIG,
    TARGET_MAX_SOLVED,
    TARGET_MIN_SOLVED,
    WORD_COUNT,
)
from src.llm_client import call_structured_llm
from src.models import (
    CreatorStrategy,
    PersonaPlay,
    PersonaType,
    PuzzleOutput,
    RoundLogEntry,
    StrategyUpdateProposal,
    TopicType,
)


def compute_target_error(scores: Dict[PersonaType, int]) -> int:
    """
    Total distance from the target [5, 6] band across all 3 personas.
    0 means every persona solved 5 or 6 words.
    """
    total_err = 0
    for score in scores.values():
        if score < TARGET_MIN_SOLVED:
            total_err += TARGET_MIN_SOLVED - score
        elif score > TARGET_MAX_SOLVED:
            total_err += score - TARGET_MAX_SOLVED
    return total_err


def _persona_status_label(score: int) -> str:
    if score < TARGET_MIN_SOLVED:
        return f"TOO_HARD (needs +{TARGET_MIN_SOLVED - score} words)"
    if score > TARGET_MAX_SOLVED:
        return f"TOO_EASY (needs -{score - TARGET_MAX_SOLVED} words)"
    return "ON_TARGET"


def build_round_diagnostics(
    puzzle: PuzzleOutput,
) -> Tuple[str, Dict[PersonaType, int], Dict[PersonaType, bool]]:
    """
    Deterministically inspects the puzzle and play transcripts to give the Critic LLM
    exact, factual evidence about what was too easy, too hard, or unfair.
    """
    plays_by_persona: Dict[PersonaType, PersonaPlay] = {
        p.persona: p for p in puzzle.plays
    }
    scores: Dict[PersonaType, int] = {p.persona: p.words_solved for p in puzzle.plays}
    gave_up_map: Dict[PersonaType, bool] = {p.persona: p.gave_up for p in puzzle.plays}

    topic_to_home_persona: Dict[str, PersonaType] = {
        cfg["favorite_topic"]: persona for persona, cfg in PERSONA_CONFIG.items()
    }

    lines: List[str] = []
    lines.append("=== PERSONA SCOREBOARD (Target: 5 to 6 words solved each) ===")
    for persona in ("sports_fan", "entertainment_fan", "current_affairs_fan"):
        play = plays_by_persona[persona]
        limit = PERSONA_CONFIG[persona]["miss_limit"]
        status = _persona_status_label(play.words_solved)
        quit_note = (
            f"GAVE UP (hit {limit}-miss limit)"
            if play.gave_up
            else "finished without giving up"
        )
        lines.append(
            f"- {persona:20s}: {play.words_solved}/8 -> {status} | {len(play.attempts)} attempts, {quit_note}"
        )

    lines.append(
        f"Total distance from target band: {compute_target_error(scores)} (goal: 0)"
    )

    topic_counts: Dict[str, int] = {
        "sports": 0,
        "entertainment": 0,
        "current_affairs": 0,
        "other": 0,
    }
    for w in puzzle.words:
        topic_counts[w.topic] += 1
    lines.append(f"\nPuzzle topic mix: {topic_counts}")

    lines.append("\n=== WORD-BY-WORD SOLVE ANALYSIS ===")
    home_missed_words: List[str] = []
    outsider_zero_words: List[str] = []
    everyone_solved_words: List[str] = []

    for w in puzzle.words:
        home_persona = topic_to_home_persona.get(w.topic)
        outcomes = []
        solved_count = 0
        outsider_solved = 0

        for persona in ("sports_fan", "entertainment_fan", "current_affairs_fan"):
            play = plays_by_persona[persona]
            word_attempts = [a.guess for a in play.attempts if a.word == w.id]

            if w.answer in word_attempts:
                outcomes.append(f"{persona}=SOLVED")
                solved_count += 1
                if persona != home_persona:
                    outsider_solved += 1
            elif not word_attempts:
                outcomes.append(f"{persona}=NOT_REACHED")
            else:
                non_empty = [g for g in word_attempts if g]
                detail = f"WRONG({','.join(non_empty)})" if non_empty else "PASSED('')"
                outcomes.append(f"{persona}={detail}")
                if persona == home_persona:
                    home_missed_words.append(f"{w.id} {w.answer} ({w.topic})")

        if solved_count == 3:
            everyone_solved_words.append(f"{w.id} {w.answer} ({w.topic})")
        if outsider_solved == 0 and home_persona is not None:
            outsider_zero_words.append(f"{w.id} {w.answer} ({w.topic})")

        lines.append(
            f'- {w.id} [{w.topic:15s}] {w.answer} ({len(w.answer)}L) | Clue: "{w.clue}"\n'
            f'    Headline: "{w.source.title}"\n'
            f"    Results : {' | '.join(outcomes)}"
        )

    lines.append("\n=== KEY DIAGNOSTIC FLAGS ===")
    lines.append(
        f"- Home persona missed their OWN favorite topic: "
        f"{', '.join(home_missed_words) if home_missed_words else 'None'}"
    )
    lines.append(
        f"- Solved by ZERO outsiders (only home fan or nobody): "
        f"{', '.join(outsider_zero_words) if outsider_zero_words else 'None'}"
    )
    lines.append(
        f"- Solved by ALL 3 personas: "
        f"{', '.join(everyone_solved_words) if everyone_solved_words else 'None'}"
    )

    return "\n".join(lines), scores, gave_up_map


def _normalize_topic_targets(raw_targets: Dict[TopicType, int]) -> Dict[TopicType, int]:
    """Guarantees topic targets are non-negative integers summing to WORD_COUNT (8)."""
    topics: List[TopicType] = ["sports", "entertainment", "current_affairs", "other"]
    cleaned: Dict[TopicType, int] = {
        t: max(0, int(raw_targets.get(t, 0))) for t in topics
    }

    # Ensure each of the 3 main persona topics has at least 2 words so no persona is starved
    for main_topic in ("sports", "entertainment", "current_affairs"):
        if cleaned[main_topic] < 2:
            cleaned[main_topic] = 2

    total = sum(cleaned.values())
    while total > WORD_COUNT:
        if cleaned["other"] > 0:
            cleaned["other"] -= 1
        else:
            largest = max(
                ("sports", "entertainment", "current_affairs"), key=lambda t: cleaned[t]
            )
            cleaned[largest] -= 1
        total -= 1

    while total < WORD_COUNT:
        smallest = min(
            ("sports", "entertainment", "current_affairs"), key=lambda t: cleaned[t]
        )
        cleaned[smallest] += 1
        total += 1

    return cleaned


def _apply_proposal(
    current: CreatorStrategy,
    proposal: StrategyUpdateProposal,
    next_version: int,
) -> CreatorStrategy:
    """Safely converts an LLM proposal into a damped, validated next-round CreatorStrategy."""
    norm_targets = _normalize_topic_targets(proposal.topic_targets)

    # Damp headline_clue_ratio step size to ±0.20 per round to prevent oscillation
    proposed_ratio = float(proposal.headline_clue_ratio)
    clamped_delta = max(-0.20, min(0.20, proposed_ratio - current.headline_clue_ratio))
    ratio = round(min(0.90, max(0.25, current.headline_clue_ratio + clamped_delta)), 2)

    min_len = min(5, max(3, int(proposal.preferred_word_length_min)))
    max_len = min(8, max(6, int(proposal.preferred_word_length_max)))
    if min_len >= max_len:
        min_len, max_len = 4, 7

    intersections = min(12, max(6, int(proposal.min_intersections_target)))

    # Keep style rules concise (max 7) so prompts stay sharp
    rules = [r.strip() for r in proposal.clue_style_rules if r.strip()][:7]
    if len(rules) < 3:
        rules = current.clue_style_rules

    notes = list(current.notes_from_previous_rounds)
    if proposal.new_lesson_note.strip():
        notes.append(f"Round {next_version}: {proposal.new_lesson_note.strip()}")
    notes = notes[-6:]

    return CreatorStrategy(
        version=next_version,
        topic_targets=norm_targets,
        headline_clue_ratio=ratio,
        topic_depth_guidance=proposal.topic_depth_guidance,
        clue_style_rules=rules,
        preferred_word_length_min=min_len,
        preferred_word_length_max=max_len,
        min_intersections_target=intersections,
        notes_from_previous_rounds=notes,
    )


def reflect_and_improve(
    round_number: int,
    puzzle: PuzzleOutput,
    current_strategy: CreatorStrategy,
    previous_rounds: List[RoundLogEntry],
) -> Tuple[CreatorStrategy, RoundLogEntry]:
    """
    Core Phase 4 self-improvement step:
    1. Analyzes how the 3 personas played `puzzle`.
    2. Calls the Critic LLM to diagnose root causes and update CreatorStrategy.
    3. Returns (next_strategy, round_log_entry).
    """
    diagnostics_text, scores, gave_up_map = build_round_diagnostics(puzzle)
    total_error = compute_target_error(scores)

    history_lines = []
    for entry in previous_rounds:
        history_lines.append(
            f"- Round {entry.round_number} ({entry.news_date}): "
            f"scores={entry.scores}, target_error={entry.total_target_error} | "
            f"changes={'; '.join(entry.changes_made[:2])}"
        )
    history_text = (
        "\n".join(history_lines) if history_lines else "None (this is Round 1)."
    )

    system_prompt = (
        "You are the self-improvement module for an AI daily-news crossword Creator. "
        "Your ONLY job is to calibrate the Creator's strategy so that ALL THREE personas "
        "(sports_fan, entertainment_fan, current_affairs_fan) consistently solve 5 or 6 out of 8 words "
        "on future unseen days of news.\n\n"
        "KEY MECHANICS TO REMEMBER:\n"
        "- Each persona reads FULL articles ONLY for their favorite topic, and HEADLINES ONLY for other topics.\n"
        "- Miss limits before giving up: sports_fan=3, entertainment_fan=4, current_affairs_fan=6.\n"
        "- Every `headline` answer appears verbatim in the article Headline; every `deep_article` answer appears verbatim in the Excerpt.\n"
        "- To raise scores when personas get <5: increase `headline_clue_ratio` gradually, set struggling outsider topics "
        "to 'headline' depth, require clues to point clearly to headline facts, and raise `min_intersections_target`.\n"
        "- To lower scores when personas get 7-8: lower `headline_clue_ratio` gradually, set some topics to 'deep_article' "
        "so only the home fan solves them easily, and tighten rules against generic dictionary clues.\n"
        "- Make calibrated, incremental adjustments — do NOT rewrite working rules wildly if target_error improved."
    )

    user_prompt = f"""Analyze Round {round_number} ({puzzle.news_date}) and output an improved strategy for the next round.

PREVIOUS ROUNDS HISTORY:
{history_text}

CURRENT CREATOR STRATEGY (version {current_strategy.version}):
{current_strategy.model_dump_json(indent=2)}

ROUND {round_number} DIAGNOSTICS:
{diagnostics_text}

Produce your updated StrategyUpdateProposal JSON now.
- Ensure `topic_targets` integers sum to exactly {WORD_COUNT}.
- Be specific in `clue_style_rules` about what caused misses or easy solves in THIS round.
- Keep `changes_summary` clear and factual (this goes into the official improvement log).
- Make incremental, calibrated adjustments (avoid wiping out working rules if target_error improved from the previous round).
"""

    proposal = call_structured_llm(
        model=CREATOR_MODEL,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=StrategyUpdateProposal,
        temperature=0.3,
        enable_thinking=True,
    )

    next_strategy = _apply_proposal(
        current=current_strategy,
        proposal=proposal,
        next_version=round_number,
    )

    log_entry = RoundLogEntry(
        round_number=round_number,
        puzzle_id=puzzle.puzzle_id,
        news_date=puzzle.news_date,
        scores=scores,
        gave_up=gave_up_map,
        total_target_error=total_error,
        diagnosis=proposal.diagnosis,
        changes_made=proposal.changes_summary,
        strategy_before_version=current_strategy.version,
        strategy_after_version=next_strategy.version,
    )

    return next_strategy, log_entry


if __name__ == "__main__":
    from config import TRAINING_OUTPUT_DIR
    from src.creator_agent import load_strategy

    sample_path = TRAINING_OUTPUT_DIR / "round-1.json"
    if not sample_path.exists():
        raise FileNotFoundError(
            f"Run `python run_training.py` first to generate {sample_path}"
        )

    puzzle = PuzzleOutput.model_validate_json(sample_path.read_text(encoding="utf-8"))
    strategy = load_strategy(round_num=0)

    diag_text, _, _ = build_round_diagnostics(puzzle)
    print(diag_text)

    print("\nRunning Phase 4 Reflection on round-1.json...")
    next_strategy, log_entry = reflect_and_improve(
        round_number=1,
        puzzle=puzzle,
        current_strategy=strategy,
        previous_rounds=[],
    )

    print("\n=== CREATOR DIAGNOSIS ===")
    print(log_entry.diagnosis)
    print("\n=== CHANGES MADE FOR NEXT ROUND ===")
    for c in log_entry.changes_made:
        print(f"  - {c}")
    print("\n=== UPDATED STRATEGY PREVIEW ===")
    print(json.dumps(next_strategy.model_dump(), indent=2))
