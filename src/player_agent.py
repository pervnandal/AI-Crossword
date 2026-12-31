import re
import time
from typing import Dict, List, Set

from pydantic import BaseModel, Field

from config import GRID_SIZE, GROQ_PLAYER_MODEL, PERSONA_CONFIG
from src.llm_client import call_structured_llm
from src.models import (
    AttemptEntry,
    DailyNewsBundle,
    PersonaPlay,
    PersonaType,
    PuzzleOutput,
    PuzzleWord,
    TopicType,
)

# Matches/slightly exceeds the Creator's body slice while staying compact for Groq TPM limits
PLAYER_MAX_BODY_CHARS = 900
MAX_MOVES_PER_TURN = 3
MAX_TURNS_PER_PERSONA = 6


class SingleMove(BaseModel):
    word: str = Field(description="Clue ID, e.g. '1D' or '5A'")
    guess: str = Field(
        description="UPPERCASE A-Z single-word guess matching exact length, or '' if unsure/passing."
    )


class TurnMoveList(BaseModel):
    moves: List[SingleMove] = Field(
        description="Up to 3 moves ordered from most confident to least confident."
    )


def _build_compact_persona_news(
    news_bundle: DailyNewsBundle, favorite_topic: TopicType
) -> str:
    """
    Constructs the persona's exact reading pack:
    - Full article excerpts for their favorite topic
    - Headlines only for all other topics
    """
    full_articles: List[str] = []
    headlines_only: List[str] = []

    for idx, art in enumerate(news_bundle.articles, start=1):
        if art.topic == favorite_topic:
            full_articles.append(
                f"[{idx}] {art.title}\n{art.body_text[:PLAYER_MAX_BODY_CHARS]}\n"
            )
        else:
            headlines_only.append(f"[{idx}] ({art.topic}) {art.title}")

    return (
        "=== FULL ARTICLES YOU READ TODAY (YOUR FAVORITE TOPIC) ===\n"
        + ("\n".join(full_articles) if full_articles else "None")
        + "\n\n=== HEADLINES YOU SKIMMED TODAY (OTHER TOPICS — YOU DID NOT READ THESE ARTICLES) ===\n"
        + ("\n".join(headlines_only) if headlines_only else "None")
    )


def _clean_guess(raw: str) -> str:
    return re.sub(r"[^A-Z]", "", (raw or "").upper().strip())


class PlayerBoard:
    """Tracks only the letters revealed by words the persona has already solved."""

    def __init__(self, words: List[PuzzleWord]):
        self.words_by_id: Dict[str, PuzzleWord] = {w.id: w for w in words}
        self.grid: List[List[str]] = [["_"] * GRID_SIZE for _ in range(GRID_SIZE)]

    def reveal_word(self, word_id: str) -> None:
        w = self.words_by_id[word_id]
        dr, dc = (0, 1) if w.direction == "across" else (1, 0)
        r0, c0 = w.row - 1, w.col - 1
        for i, ch in enumerate(w.answer):
            self.grid[r0 + i * dr][c0 + i * dc] = ch

    def pattern_for(self, word_id: str) -> str:
        w = self.words_by_id[word_id]
        dr, dc = (0, 1) if w.direction == "across" else (1, 0)
        r0, c0 = w.row - 1, w.col - 1
        return "".join(
            self.grid[r0 + i * dr][c0 + i * dc] for i in range(len(w.answer))
        )


def play_as_persona(
    puzzle: PuzzleOutput,
    news_bundle: DailyNewsBundle,
    persona: PersonaType,
) -> PersonaPlay:
    """
    Simulates a single frozen persona solving `puzzle` without seeing the answers.
    """
    cfg = PERSONA_CONFIG[persona]
    favorite_topic: TopicType = cfg["favorite_topic"]
    miss_limit: int = cfg["miss_limit"]
    persona_desc: str = cfg["description"]

    news_context = _build_compact_persona_news(news_bundle, favorite_topic)
    board = PlayerBoard(puzzle.words)
    words_by_id = board.words_by_id

    attempts: List[AttemptEntry] = []
    solved: Set[str] = set()
    # Maps word_id -> board pattern at the moment it was last attempted
    last_pattern_tried: Dict[str, str] = {}
    streak = 0
    gave_up = False

    system_prompt = (
        f"You are playing a daily news crossword as persona `{persona}`.\n"
        f"Profile: {persona_desc}\n\n"
        "STRICT REALISM RULES:\n"
        "1. Rely ONLY on the news provided below (full articles for your favorite topic, "
        "headlines only for other topics) plus normal everyday vocabulary.\n"
        "2. Do NOT hallucinate obscure details from non-favorite topics that are absent from the headlines.\n"
        "3. Start with clues you feel most confident about (usually your favorite topic) so solved letters "
        "help you unlock crossing clues on later turns.\n"
        "4. Every non-empty guess MUST match the exact letter count and ALL already-revealed letters in its pattern.\n"
        '5. If you genuinely cannot deduce an answer from your reading and revealed letters, return "" (empty string) to pass.'
    )

    for turn in range(1, MAX_TURNS_PER_PERSONA + 1):
        if gave_up or len(solved) == len(puzzle.words):
            break

        # A word is eligible if unsolved AND (never tried yet OR gained new crossing letters)
        eligible_words: List[PuzzleWord] = []
        for w in puzzle.words:
            if w.id in solved:
                continue
            pat = board.pattern_for(w.id)
            if w.id not in last_pattern_tried or last_pattern_tried[w.id] != pat:
                eligible_words.append(w)

        if not eligible_words:
            break

        clue_lines = []
        for w in eligible_words:
            pat = board.pattern_for(w.id)
            spaced_pat = " ".join(pat)
            clue_lines.append(
                f"- {w.id} ({len(w.answer)} letters) | Pattern: {spaced_pat} | Clue: {w.clue}"
            )

        solved_summary = (
            ", ".join(f"{wid}={words_by_id[wid].answer}" for wid in sorted(solved))
            if solved
            else "None yet"
        )

        user_prompt = f"""{news_context}

=== CURRENT CROSSWORD STATE (Turn {turn}) ===
Already solved: {solved_summary}
Consecutive misses so far: {streak} (you give up if you hit {miss_limit} misses in a row!)

UNSOLVED CLUES AVAILABLE TO ATTEMPT:
{chr(10).join(clue_lines)}

INSTRUCTIONS:
Pick between 1 and {min(MAX_MOVES_PER_TURN, len(eligible_words))} clues from the list above to attempt right now, ordered from MOST confident to LEAST confident.
- Prefer attempting your most confident clues first (leave harder clues for the next turn to gain crossing letters).
- If none of the remaining clues are solvable from your news reading and letter patterns, return `""` for them.
- Each `word` must be an exact clue ID from the list above (e.g. "1D").
"""

        turn_result = call_structured_llm(
            model=GROQ_PLAYER_MODEL,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=TurnMoveList,
            temperature=0.0,
        )

        eligible_ids = {w.id for w in eligible_words}
        valid_moves_executed = 0

        for move in turn_result.moves[:MAX_MOVES_PER_TURN]:
            wid = move.word.strip().upper()
            if wid not in eligible_ids or wid in solved:
                continue

            current_pat = board.pattern_for(wid)
            guess = _clean_guess(move.guess)
            true_answer = words_by_id[wid].answer

            attempts.append(AttemptEntry(word=wid, guess=guess))
            last_pattern_tried[wid] = current_pat
            valid_moves_executed += 1

            if guess == true_answer:
                solved.add(wid)
                board.reveal_word(wid)
                streak = 0
            else:
                streak += 1
                if streak >= miss_limit:
                    gave_up = True
                    break

        # Safeguard: if the model returned no valid moves from eligible_ids, break out
        if valid_moves_executed == 0:
            break

        time.sleep(1.2)

    # If the persona stopped early with never-attempted unsolved words left,
    # record them as passes ("") one by one until done or miss_limit is reached.
    if not gave_up:
        for w in puzzle.words:
            if w.id in solved or w.id in last_pattern_tried:
                continue
            attempts.append(AttemptEntry(word=w.id, guess=""))
            last_pattern_tried[w.id] = board.pattern_for(w.id)
            streak += 1
            if streak >= miss_limit:
                gave_up = True
                break

    return PersonaPlay(
        persona=persona,
        attempts=attempts,
        gave_up=gave_up,
        words_solved=len(solved),
    )


def play_all_personas(
    puzzle: PuzzleOutput, news_bundle: DailyNewsBundle
) -> PuzzleOutput:
    """Runs all three frozen personas on the same puzzle and attaches their play logs."""
    plays: List[PersonaPlay] = []
    for persona in ("sports_fan", "entertainment_fan", "current_affairs_fan"):
        print(f"  [Player] Simulating {persona}...")
        play = play_as_persona(puzzle, news_bundle, persona)
        status = "GAVE UP" if play.gave_up else "FINISHED"
        print(
            f"    -> {persona:20s}: solved {play.words_solved}/8 "
            f"({len(play.attempts)} attempts, {status})"
        )
        plays.append(play)
        time.sleep(1.5)

    return puzzle.model_copy(update={"plays": plays})


if __name__ == "__main__":
    import sys
    from config import TRAINING_OUTPUT_DIR
    from src.creator_agent import create_puzzle, load_strategy
    from src.news_fetcher import fetch_daily_news

    test_date = sys.argv[1] if len(sys.argv) > 1 else "2026-12-30"
    print(f"=== End-to-End Phase 2 + Phase 3 Test ({test_date}) ===")

    news = fetch_daily_news(test_date)
    strategy = load_strategy(round_num=0)
    puzzle, _ = create_puzzle("test-1", news, strategy)
    completed_puzzle = play_all_personas(puzzle, news)

    out_path = TRAINING_OUTPUT_DIR / "test-1.json"
    out_path.write_text(completed_puzzle.model_dump_json(indent=2), encoding="utf-8")
    print(f"\nSaved complete puzzle to: {out_path}")
    print(f"Now validate it with:\n  python check_puzzle.py {out_path}")
