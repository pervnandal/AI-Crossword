from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

TopicType = Literal["sports", "entertainment", "current_affairs", "other"]
DirectionType = Literal["across", "down"]
ClueDepthType = Literal["headline", "deep_article"]
PersonaType = Literal["sports_fan", "entertainment_fan", "current_affairs_fan"]


# ---------- Phase 1: News Models ----------


class NewsArticle(BaseModel):
    title: str
    url: str
    published_date: str  # Strictly YYYY-MM-DD
    topic: TopicType
    section: str
    headline_summary: str = ""
    body_text: str


class DailyNewsBundle(BaseModel):
    news_date: str
    articles: List[NewsArticle] = Field(default_factory=list)

    def by_topic(self, topic: TopicType) -> List[NewsArticle]:
        return [a for a in self.articles if a.topic == topic]

    def build_persona_context(self, favorite_topic: TopicType) -> str:
        full_articles = []
        headlines_only = []

        for idx, art in enumerate(self.articles, start=1):
            if art.topic == favorite_topic:
                full_articles.append(
                    f"[{idx}] ({art.topic.upper()}) {art.title}\n"
                    f"Article: {art.body_text}\n"
                )
            else:
                headlines_only.append(f"[{idx}] ({art.topic.upper()}) {art.title}")

        sections = [
            "=== FULL ARTICLES (YOUR FAVORITE TOPIC) ===",
            "\n".join(full_articles) if full_articles else "None",
            "\n=== HEADLINES ONLY (OTHER TOPICS) ===",
            "\n".join(headlines_only) if headlines_only else "None",
        ]
        return "\n".join(sections)


# ---------- Phase 2: Creator & Puzzle Models ----------


class CreatorStrategy(BaseModel):
    """
    The Creator's externalized 'brain' — automatically updated after each round in Phase 4.
    """

    version: int = 0
    topic_targets: Dict[TopicType, int] = Field(
        default_factory=lambda: {
            "sports": 3,
            "entertainment": 2,
            "current_affairs": 2,
            "other": 1,
        }
    )
    # Target share of clues solvable from headlines alone (vs. deep article details)
    headline_clue_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    # Topic-specific clue depth preferences ("headline", "deep_article", or "mixed")
    topic_depth_guidance: Dict[TopicType, str] = Field(
        default_factory=lambda: {
            "sports": "mixed",
            "entertainment": "mixed",
            "current_affairs": "mixed",
            "other": "headline",
        }
    )
    clue_style_rules: List[str] = Field(
        default_factory=lambda: [
            "Anchor every clue to a specific event or detail from that day's news article.",
            "Avoid generic dictionary definitions that anyone could guess without reading the news.",
            "Keep clues concise (6 to 15 words), crisp, and enjoyable to solve.",
            "Never include the answer word or any root variation of it inside the clue.",
            "Prefer common, recognizable English words or well-known names (4 to 7 letters) so words intersect cleanly.",
        ]
    )
    preferred_word_length_min: int = 4
    preferred_word_length_max: int = 7
    min_intersections_target: int = 8
    notes_from_previous_rounds: List[str] = Field(default_factory=list)


class RawCandidate(BaseModel):
    """Schema returned directly by the LLM for a single word candidate."""

    article_index: int
    answer: str
    clue: str
    clue_depth: ClueDepthType


class RawCandidateList(BaseModel):
    candidates: List[RawCandidate]


class CandidateWord(BaseModel):
    """Validated candidate enriched with verified source metadata from NewsArticle."""

    answer: str
    clue: str
    topic: TopicType
    clue_depth: ClueDepthType
    source_title: str
    source_url: str
    published_date: str


class WordSource(BaseModel):
    title: str
    url: str
    published_date: str


class PuzzleWord(BaseModel):
    id: str
    direction: DirectionType
    row: int  # 1-based
    col: int  # 1-based
    answer: str
    clue: str
    topic: TopicType
    source: WordSource


class AttemptEntry(BaseModel):
    word: str
    guess: str


class PersonaPlay(BaseModel):
    persona: PersonaType
    attempts: List[AttemptEntry] = Field(default_factory=list)
    gave_up: bool = False
    words_solved: int = 0


class PuzzleOutput(BaseModel):
    """Matches check_puzzle.py and sample_puzzle.json exactly."""

    puzzle_id: str
    news_date: str
    grid: List[str]
    words: List[PuzzleWord]
    plays: List[PersonaPlay] = Field(default_factory=list)
