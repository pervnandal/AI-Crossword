import re
import time
from typing import Dict, List, Set

from pydantic import BaseModel, Field

from config import API_CALL_PAUSE_SEC, GRID_SIZE, PERSONA_CONFIG, PLAYER_MODEL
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

# Matches the exact article slice the Creator mines from
MAX_ARTICLES_PER_TOPIC_PLAYER = 6
PLAYER_MAX_BODY_CHARS = 700
PASS_1_MAX_MOVES = 3


class SingleMove(BaseModel):
    word: str = Field(description="Clue ID, e.g. '1D' or '5A'")
    evidence: str = Field(
        description="Brief 3-8 word quote from the news above that justifies this guess, or 'none' if passing."
    )
    confidence: int = Field(
        ge=1,
        le=5,
        description="Confidence from 1 (guessing/passing) to 5 (certain match from your reading).",
    )
    guess: str = Field(
        description="UPPERCASE A-Z single-word guess matching the EXACT letter count, or '' to pass."
    )


class TurnMoveList(BaseModel):
    moves: List[SingleMove] = Field(
        description="Moves ordered from most confident to least confident."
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

    idx = 0
    for topic in ("sports", "entertainment", "current_affairs", "other"):
        for art in news_bundle.by_topic(topic)[:MAX_ARTICLES_PER_TOPIC_PLAYER]:
            idx += 1
            if art.topic == favorite_topic:
                full_articles.append(
                    f"[{idx}] {art.title}\n{art.body_text[:PLAYER_MAX_BODY_CHARS]}\n"
                )
            else:
                headlines_only.append(f"[{idx}] ({art.topic}) {art.title}")

    return (
        "=== FULL ARTICLES YOU READ TODAY (YOUR FAVORITE TOPIC) ===\n"
        + ("\n".join(full_articles) if full_articles else "None")
        + "\n\n=== HEADLINES YOU SKIMMED TODAY (OTHER TOPICS — HEADLINES ONLY) ===\n"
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
    Simulates a single frozen persona solving `puzzle` in a 2-pass crossword flow:
      - Pass 1: Attempt 2 to 3 most-confident clues to establish crossing letters.
      - Pass 2: Use revealed crossing letters to solve remaining clues (or pass "").
    Strictly enforces give-up miss streaks in Python; never exposes the answer key.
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
    tried: Set[str] = set()
    streak = 0
    gave_up = False

    # Putting static rules + news in system_prompt improves prefix caching across Pass 1 & 2
    system_prompt = (
        f"You are playing a daily news crossword as persona `{persona}`.\n"
        f"Profile: {persona_desc}\n\n"
        "STRICT REALISM RULES:\n"
        "1. Rely ONLY on the news provided below (full articles for your favorite topic, "
        "headlines only for other topics) plus normal everyday vocabulary.\n"
        "2. Do NOT hallucinate obscure details from non-favorite topics absent from the headlines.\n"
        "3. Every non-empty guess MUST match the exact letter count and ALL revealed letters in its pattern.\n"
        '4. If you genuinely cannot deduce an answer from your reading and revealed letters, return "" to pass.\n\n'
        f"{news_context}"
    )

    for pass_num in (1, 2):
        if gave_up or len(solved) == len(puzzle.words):
            break

        unsolved_words = [w for w in puzzle.words if w.id not in solved]
        if not unsolved_words:
            break

        clue_lines = []
        for w in unsolved_words:
            pat = board.pattern_for(w.id)
            clue_lines.append(
                f"- {w.id} ({len(w.answer)} letters) | Pattern: {' '.join(pat)} | Clue: {w.clue}"
            )

        solved_summary = (
            ", ".join(f"{wid}={words_by_id[wid].answer}" for wid in sorted(solved))
            if solved
            else "None yet"
        )

        if pass_num == 1:
            move_limit = min(PASS_1_MAX_MOVES, len(unsolved_words))
            min_moves = min(2, move_limit)
            pass_instruction = (
                f"PASS 1: Pick ONLY {min_moves} to {move_limit} clues you are genuinely confident about "
                "(prioritize your favorite topic and crystal-clear headline matches). "
                "Do NOT risk wild guesses on unfamiliar topics yet—solving these will reveal crossing letters for Pass 2. "
                "Double-check that every guess has the EXACT letter count shown."
            )
        else:
            move_limit = len(unsolved_words)
            pass_instruction = (
                f"PASS 2 (Final Pass): Using the newly revealed crossing letters above, "
                f"attempt ALL {move_limit} remaining clues, ordered from most confident to least confident. "
                'Return "" for any clue you genuinely cannot solve.'
            )

        user_prompt = f"""=== CROSSWORD STATE (Pass {pass_num}/2) ===
Already solved: {solved_summary}
Consecutive misses so far: {streak} (you give up if you hit {miss_limit} misses in a row!)

UNSOLVED CLUES:
{chr(10).join(clue_lines)}

{pass_instruction}
"""

        turn_result = call_structured_llm(
            model=PLAYER_MODEL,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=TurnMoveList,
            temperature=0.0,
        )

        unsolved_ids = {w.id for w in unsolved_words}
        seen_in_pass: Set[str] = set()

        # Sort moves highest-confidence first so personas always play surest clues before risky ones
        ordered_moves = sorted(
            turn_result.moves,
            key=lambda m: (bool(_clean_guess(m.guess)), m.confidence),
            reverse=True,
        )

        # In Pass 1, avoid burning streaks on low-confidence guesses before crossing letters appear
        if pass_num == 1:
            confident = [
                m for m in ordered_moves if _clean_guess(m.guess) and m.confidence >= 3
            ]
            selected_moves = confident[:move_limit] if confident else ordered_moves[:1]
        else:
            selected_moves = ordered_moves[:move_limit]

        for move in selected_moves:
            wid = move.word.strip().upper()
            if wid not in unsolved_ids or wid in solved or wid in seen_in_pass:
                continue

            seen_in_pass.add(wid)
            tried.add(wid)
            guess = _clean_guess(move.guess)
            true_answer = words_by_id[wid].answer

            attempts.append(AttemptEntry(word=wid, guess=guess))
            if guess == true_answer:
                solved.add(wid)
                board.reveal_word(wid)
                streak = 0
            else:
                streak += 1
                if streak >= miss_limit:
                    gave_up = True
                    break

        if API_CALL_PAUSE_SEC:
            time.sleep(API_CALL_PAUSE_SEC)

    # Record passes ("") for any remaining unattempted words until finished or miss_limit hit
    if not gave_up:
        for w in puzzle.words:
            if w.id in solved or w.id in tried:
                continue
            attempts.append(AttemptEntry(word=w.id, guess=""))
            tried.add(w.id)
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
        if API_CALL_PAUSE_SEC:
            time.sleep(API_CALL_PAUSE_SEC)

    return puzzle.model_copy(update={"plays": plays})
