import re
import time
from pathlib import Path
from typing import List

from config import (
    API_CALL_PAUSE_SEC,
    CREATOR_MODEL,
    MAX_WORD_LENGTH,
    MIN_WORD_LENGTH,
    STRATEGY_DIR,
)
from src.grid_builder import build_crossword_grid
from src.llm_client import call_structured_llm
from src.models import (
    CandidateWord,
    CreatorStrategy,
    DailyNewsBundle,
    NewsArticle,
    PuzzleOutput,
    RawCandidateList,
    TopicType,
)

# Request slightly more candidates per topic so verbatim grounding still leaves a rich pool
CANDIDATES_PER_TOPIC: dict[TopicType, int] = {
    "sports": 12,
    "entertainment": 12,
    "current_affairs": 12,
    "other": 8,
}

# Exact article slice shared with PlayerAgent for 1:1 fairness
MAX_ARTICLES_PER_TOPIC_PROMPT = 6
MAX_BODY_CHARS_FOR_CREATOR = 700

# Prevent low-quality filler words from entering the crossword
STOPWORDS = {
    "THE",
    "AND",
    "FOR",
    "WITH",
    "FROM",
    "THAT",
    "THIS",
    "HAVE",
    "WILL",
    "ABOUT",
    "AFTER",
    "BEFORE",
    "THEIR",
    "THERE",
    "WHERE",
    "WHICH",
    "WOULD",
    "COULD",
    "SHOULD",
    "OVER",
    "INTO",
    "MORE",
    "SOME",
    "WHAT",
    "WHEN",
    "THAN",
    "THEN",
    "THEY",
    "BEEN",
    "WERE",
    "SAID",
    "SAYS",
    "ALSO",
    "JUST",
    "ONLY",
    "VERY",
    "MUCH",
    "MOST",
    "SUCH",
    "EVEN",
    "BACK",
    "DOWN",
    "MAKE",
    "MADE",
    "LIKE",
    "BEING",
    "HERE",
    "THEM",
    "YOUR",
    "OUR",
    "ITS",
    "HIS",
    "HER",
    "HAS",
    "HAD",
    "ARE",
    "WAS",
    "NOT",
    "BUT",
    "ALL",
    "ANY",
    "CAN",
    "OUT",
}


def load_strategy(round_num: int = 0) -> CreatorStrategy:
    path = STRATEGY_DIR / f"round_{round_num}.json"
    if path.exists():
        return CreatorStrategy.model_validate_json(path.read_text(encoding="utf-8"))
    strategy = CreatorStrategy(version=round_num)
    save_strategy(strategy)
    return strategy


def save_strategy(strategy: CreatorStrategy) -> Path:
    path = STRATEGY_DIR / f"round_{strategy.version}.json"
    path.write_text(strategy.model_dump_json(indent=2), encoding="utf-8")
    return path


def _sanitize_answer(raw: str) -> str:
    return re.sub(r"[^A-Z]", "", raw.upper().strip())


def _clue_contains_answer(clue: str, answer: str) -> bool:
    """Mirrors check_puzzle.py's exact containment rule."""
    clean_clue = re.sub(r"[^a-z]", "", clue.lower())
    return answer.lower() in clean_clue


def _word_in_text(answer: str, text: str) -> bool:
    """Returns True if `answer` appears verbatim as a complete whole word in `text`."""
    return bool(re.search(rf"\b{re.escape(answer.lower())}\b", text.lower()))


def _generate_topic_candidates(
    topic: TopicType,
    articles: List[NewsArticle],
    strategy: CreatorStrategy,
) -> List[CandidateWord]:
    if not articles:
        return []

    selected = articles[:MAX_ARTICLES_PER_TOPIC_PROMPT]
    requested_count = CANDIDATES_PER_TOPIC[topic]
    depth_pref = strategy.topic_depth_guidance.get(topic, "mixed")

    article_blocks = []
    for idx, art in enumerate(selected, start=1):
        article_blocks.append(
            f"ARTICLE {idx}:\n"
            f"Headline: {art.title}\n"
            f"Excerpt: {art.body_text[:MAX_BODY_CHARS_FOR_CREATOR]}\n"
        )

    rules_text = "\n".join(f"- {r}" for r in strategy.clue_style_rules)
    notes_text = (
        "\n".join(f"- {n}" for n in strategy.notes_from_previous_rounds[-6:])
        if strategy.notes_from_previous_rounds
        else "- Initial round: aim for fun, fair news clues with clear solvability."
    )

    system_prompt = (
        "You are an expert daily news crossword constructor. "
        "You extract crisp, enjoyable, factually accurate crossword answers and clues "
        "strictly from the provided news articles. Return valid JSON matching the schema."
    )

    headline_pct = int(round(strategy.headline_clue_ratio * 100))
    deep_pct = 100 - headline_pct

    user_prompt = f"""Generate {requested_count} crossword candidate words from these {topic.upper()} articles.

CURRENT STRATEGY RULES:
{rules_text}

LESSONS FROM PREVIOUS ROUNDS:
{notes_text}

REQUIREMENTS FOR THIS TOPIC ({topic}):
1. Answer must be ONE single English word or well-known single name, UPPERCASE letters A-Z ONLY (no spaces, hyphens, apostrophes, or digits).
2. Length between {MIN_WORD_LENGTH} and {MAX_WORD_LENGTH} letters (strongly prefer {strategy.preferred_word_length_min} to {strategy.preferred_word_length_max} letters for easy grid intersections).
3. Spread candidates across different articles (use the exact `article_index` 1..{len(selected)}).
4. Clue depth preference for `{topic}`: **{depth_pref}** (overall target: ~{headline_pct}% `headline` clues, ~{deep_pct}% `deep_article` clues).
   - `headline`: Answer MUST appear verbatim as an exact whole word in the article's Headline, and the clue must be solvable from that Headline alone.
   - `deep_article`: Answer MUST appear verbatim as an exact whole word in the Excerpt (NOT in the Headline), so full-article readers have a clear edge over headline skimmers.
   - If preference is `mixed`, produce roughly {headline_pct}% `headline` and {deep_pct}% `deep_article` candidates.
5. CRITICAL: The answer word must NEVER appear inside the clue text (not even as a substring).
6. Make answers distinct (no duplicate answers, no boring stopwords like WITH/FROM/AFTER).
7. NEVER write meta-references like "in the report", "in the article", or "the player" without naming the specific team, event, film, or person. Every clue must stand cleanly on its own.
8. Every answer MUST be a real, complete word copied verbatim from the Headline or Excerpt — NEVER invent truncated fragments or misspellings.

ARTICLES:
{"".join(article_blocks)}
"""

    raw_list = call_structured_llm(
        model=CREATOR_MODEL,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=RawCandidateList,
        temperature=0.35,
    )

    valid_candidates: List[CandidateWord] = []
    seen_answers: set[str] = set()

    for item in raw_list.candidates:
        if not (1 <= item.article_index <= len(selected)):
            continue

        answer = _sanitize_answer(item.answer)
        clue = item.clue.strip()

        if not (MIN_WORD_LENGTH <= len(answer) <= MAX_WORD_LENGTH):
            continue
        if answer in STOPWORDS or answer in seen_answers or not clue:
            continue
        if _clue_contains_answer(clue, answer):
            continue

        art = selected[item.article_index - 1]
        in_headline = _word_in_text(answer, art.title)
        in_excerpt = _word_in_text(answer, art.body_text[:MAX_BODY_CHARS_FOR_CREATOR])

        # Reject hallucinated words, misspellings, or off-text synonyms not in the article
        if not in_headline and not in_excerpt:
            continue

        # Assign truthful clue_depth based on where the word actually appears
        verified_depth = "headline" if in_headline else "deep_article"

        seen_answers.add(answer)
        valid_candidates.append(
            CandidateWord(
                answer=answer,
                clue=clue,
                topic=topic,
                clue_depth=verified_depth,
                source_title=art.title,
                source_url=art.url,
                published_date=art.published_date,
            )
        )

    return valid_candidates


def create_puzzle(
    puzzle_id: str,
    news_bundle: DailyNewsBundle,
    strategy: CreatorStrategy,
) -> tuple[PuzzleOutput, List[CandidateWord]]:
    """
    Full Creator pipeline:
    1. Mines verbatim-grounded candidate words across all topics via the configured LLM.
    2. Packs 8 connected words into a validated 9x9 grid.
    Returns (PuzzleOutput with empty plays, full candidate pool for logging/debugging).
    """
    all_candidates: List[CandidateWord] = []
    global_seen: set[str] = set()

    for topic in ("sports", "entertainment", "current_affairs", "other"):
        topic_articles = news_bundle.by_topic(topic)
        print(
            f"  [Creator] Mining '{topic}' candidates from {len(topic_articles)} articles..."
        )
        cands = _generate_topic_candidates(topic, topic_articles, strategy)

        for c in cands:
            if c.answer not in global_seen:
                global_seen.add(c.answer)
                all_candidates.append(c)

        if API_CALL_PAUSE_SEC:
            time.sleep(API_CALL_PAUSE_SEC)

    print(
        f"  [Creator] Collected {len(all_candidates)} verbatim-grounded candidates. Packing 9x9 grid..."
    )
    grid_rows, puzzle_words = build_crossword_grid(all_candidates, strategy)

    puzzle = PuzzleOutput(
        puzzle_id=puzzle_id,
        news_date=news_bundle.news_date,
        grid=grid_rows,
        words=puzzle_words,
        plays=[],
    )
    return puzzle, all_candidates


if __name__ == "__main__":
    import sys
    from src.news_fetcher import fetch_daily_news

    test_date = sys.argv[1] if len(sys.argv) > 1 else "2026-12-30"
    print(f"Testing Phase 2 Creator on {test_date}...")

    news = fetch_daily_news(test_date)
    strategy = load_strategy(round_num=0)
    puzzle, candidates = create_puzzle("test-1", news, strategy)

    print("\n=== GENERATED 9x9 GRID ===")
    for row in puzzle.grid:
        print("  " + " ".join(row))

    print("\n=== GENERATED 8 WORDS ===")
    for w in puzzle.words:
        print(f"  {w.id:3s} ({w.topic:15s}) {w.answer:10s} | {w.clue}")
        print(f"       Source: {w.source.title} ({w.source.published_date})")
