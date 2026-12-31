import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from config import GRID_SIZE, WORD_COUNT
from src.models import (
    CandidateWord,
    CreatorStrategy,
    DirectionType,
    PuzzleWord,
    WordSource,
)


@dataclass
class PlacedWord:
    candidate: CandidateWord
    direction: DirectionType
    row: int  # 0-based
    col: int  # 0-based


class GridState:
    def __init__(self, size: int = GRID_SIZE):
        self.size = size
        self.grid: List[List[str]] = [["#"] * size for _ in range(size)]
        self.placed: List[PlacedWord] = []
        self.used_across: Set[Tuple[int, int]] = set()
        self.used_down: Set[Tuple[int, int]] = set()
        self.used_answers: Set[str] = set()

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.size and 0 <= c < self.size

    def cell(self, r: int, c: int) -> str:
        return self.grid[r][c] if self.in_bounds(r, c) else "#"

    def find_valid_placements(
        self, word: str, require_intersection: bool
    ) -> List[Tuple[DirectionType, int, int, int]]:
        """
        Returns list of (direction, row, col, intersection_count) placements
        that strictly preserve crossword validity (no illegal adjacencies or merged runs).
        """
        if word in self.used_answers:
            return []

        n = len(word)
        placements: List[Tuple[DirectionType, int, int, int]] = []

        for direction, dr, dc in (("across", 0, 1), ("down", 1, 0)):
            same_dir_cells = (
                self.used_across if direction == "across" else self.used_down
            )
            max_r = self.size - (n if dr == 1 else 1)
            max_c = self.size - (n if dc == 1 else 1)

            for r in range(max_r + 1):
                for c in range(max_c + 1):
                    # End-cap cells immediately before start and after end must be '#'
                    if self.cell(r - dr, c - dc) != "#":
                        continue
                    if self.cell(r + n * dr, c + n * dc) != "#":
                        continue

                    intersections = 0
                    valid = True
                    for i, ch in enumerate(word):
                        y, x = r + i * dr, c + i * dc
                        if (y, x) in same_dir_cells:
                            valid = False
                            break

                        existing = self.grid[y][x]
                        if existing != "#":
                            if existing != ch:
                                valid = False
                                break
                            intersections += 1
                        else:
                            # Empty cell: perpendicular neighbors MUST be '#'
                            # Prevents creating accidental 2+ letter side-by-side words
                            if (
                                self.cell(y - dc, x - dr) != "#"
                                or self.cell(y + dc, x + dr) != "#"
                            ):
                                valid = False
                                break

                    if valid and (not require_intersection or intersections > 0):
                        placements.append((direction, r, c, intersections))

        return placements

    def place(
        self, candidate: CandidateWord, direction: DirectionType, row: int, col: int
    ) -> List[Tuple[int, int]]:
        """Places a word and returns newly filled cells (for fast backtracking undo)."""
        dr, dc = (0, 1) if direction == "across" else (1, 0)
        same_dir_cells = self.used_across if direction == "across" else self.used_down
        newly_filled: List[Tuple[int, int]] = []

        for i, ch in enumerate(candidate.answer):
            y, x = row + i * dr, col + i * dc
            if self.grid[y][x] == "#":
                self.grid[y][x] = ch
                newly_filled.append((y, x))
            same_dir_cells.add((y, x))

        self.placed.append(PlacedWord(candidate, direction, row, col))
        self.used_answers.add(candidate.answer)
        return newly_filled

    def unplace(self, newly_filled: List[Tuple[int, int]]) -> None:
        pw = self.placed.pop()
        self.used_answers.remove(pw.candidate.answer)
        dr, dc = (0, 1) if pw.direction == "across" else (1, 0)
        same_dir_cells = (
            self.used_across if pw.direction == "across" else self.used_down
        )

        for i in range(len(pw.candidate.answer)):
            y, x = pw.row + i * dr, pw.col + i * dc
            same_dir_cells.discard((y, x))

        for y, x in newly_filled:
            self.grid[y][x] = "#"

    def to_strings(self) -> List[str]:
        return ["".join(row) for row in self.grid]


def _extract_and_verify_words(state: GridState) -> Optional[List[PuzzleWord]]:
    """
    Runs the EXACT numbering and connectivity checks from check_puzzle.py
    and maps placed candidates to official PuzzleWord objects.
    """
    g = state.to_strings()
    size = state.size
    at = lambda r, c: g[r][c] if 0 <= r < size and 0 <= c < size else "#"

    # 1. Verify single connected component
    cells = {(r, c) for r in range(size) for c in range(size) if g[r][c] != "#"}
    if not cells:
        return None
    seen, todo = set(), [next(iter(cells))]
    while todo:
        r, c = todo.pop()
        if (r, c) in seen or (r, c) not in cells:
            continue
        seen.add((r, c))
        todo.extend([(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)])
    if seen != cells:
        return None

    # 2. Scan runs and assign standard crossword numbers
    placed_lookup = {
        (pw.direction, pw.row + 1, pw.col + 1, pw.candidate.answer): pw.candidate
        for pw in state.placed
    }

    puzzle_words: List[PuzzleWord] = []
    num = 0
    for r in range(size):
        for c in range(size):
            if at(r, c) == "#":
                continue
            starts = []
            for d, dr, dc in (("across", 0, 1), ("down", 1, 0)):
                if at(r - dr, c - dc) == "#" and at(r + dr, c + dc) != "#":
                    word_str, y, x = "", r, c
                    while at(y, x) != "#":
                        word_str += at(y, x)
                        y += dr
                        x += dc
                    starts.append((d, word_str))
            if starts:
                num += 1
                for d, word_str in starts:
                    key = (d, r + 1, c + 1, word_str)
                    cand = placed_lookup.get(key)
                    if cand is None:
                        # An unintended run appeared — reject this layout
                        return None
                    puzzle_words.append(
                        PuzzleWord(
                            id=f"{num}{d[0].upper()}",
                            direction=d,
                            row=r + 1,
                            col=c + 1,
                            answer=cand.answer,
                            clue=cand.clue,
                            topic=cand.topic,
                            source=WordSource(
                                title=cand.source_title,
                                url=cand.source_url,
                                published_date=cand.published_date,
                            ),
                        )
                    )

    if len(puzzle_words) != WORD_COUNT:
        return None
    return puzzle_words


def _score_layout(state: GridState, strategy: CreatorStrategy) -> float:
    """Scores a completed 8-word layout against the Creator's strategy targets."""
    score = 0.0

    # 1. Topic distribution match (heavily weighted)
    topic_counts: Dict[str, int] = {
        "sports": 0,
        "entertainment": 0,
        "current_affairs": 0,
        "other": 0,
    }
    headline_count = 0
    across_count = 0
    total_letter_slots = 0

    for pw in state.placed:
        topic_counts[pw.candidate.topic] += 1
        if pw.candidate.clue_depth == "headline":
            headline_count += 1
        if pw.direction == "across":
            across_count += 1
        total_letter_slots += len(pw.candidate.answer)

    topic_error = sum(
        abs(topic_counts[t] - strategy.topic_targets.get(t, 0)) for t in topic_counts
    )
    score -= topic_error * 18.0

    # 2. Headline vs. deep-article ratio match
    actual_ratio = headline_count / WORD_COUNT
    score -= abs(actual_ratio - strategy.headline_clue_ratio) * 20.0

    # 3. Intersection density (total_letter_slots - unique_filled_cells)
    filled_cells = sum(
        1
        for r in range(state.size)
        for c in range(state.size)
        if state.grid[r][c] != "#"
    )
    intersections = total_letter_slots - filled_cells
    score -= abs(intersections - strategy.min_intersections_target) * 1.5
    score += min(intersections, 12) * 1.2

    # 4. Balanced across vs. down mix (prefer 3-5 across)
    score -= abs(across_count - 4) * 2.0

    return score


def build_crossword_grid(
    candidates: List[CandidateWord],
    strategy: CreatorStrategy,
    max_restarts: int = 40,
    seed: Optional[int] = None,
) -> Tuple[List[str], List[PuzzleWord]]:
    """
    Packs 8 connected words from `candidates` into a valid 9x9 crossword grid.
    Runs multiple fast randomized backtracking restarts and keeps the layout
    that best aligns with `strategy`.
    """
    rng = random.Random(seed)
    best_score = float("-inf")
    best_result: Optional[Tuple[List[str], List[PuzzleWord]]] = None

    for restart in range(max_restarts):
        state = GridState(GRID_SIZE)
        topic_counts: Dict[str, int] = {
            "sports": 0,
            "entertainment": 0,
            "current_affairs": 0,
            "other": 0,
        }
        nodes_visited = 0
        max_nodes = 4000

        # Prioritize candidates whose topics are still needed; shuffle within tiers for variety
        pool = list(candidates)
        rng.shuffle(pool)

        def backtrack(depth: int) -> bool:
            nonlocal nodes_visited
            nodes_visited += 1
            if nodes_visited > max_nodes:
                return False

            if depth == WORD_COUNT:
                return True

            # Sort remaining candidates by how strongly their topic is still needed
            def candidate_priority(c: CandidateWord) -> Tuple[int, float]:
                deficit = strategy.topic_targets.get(c.topic, 0) - topic_counts[c.topic]
                return (-deficit, rng.random())

            ordered = sorted(
                [c for c in pool if c.answer not in state.used_answers],
                key=candidate_priority,
            )

            for cand in ordered[:18]:
                placements = state.find_valid_placements(
                    cand.answer, require_intersection=(depth > 0)
                )
                if not placements:
                    continue

                if depth == 0:
                    # Anchor the first word near the center of the 9x9 grid
                    placements.sort(
                        key=lambda p: abs(p[1] - 4) + abs(p[2] - 4) + rng.random() * 2
                    )
                else:
                    # Prefer placements with more intersections, with slight randomness
                    placements.sort(key=lambda p: (-p[3], rng.random()))

                for direction, r, c, _ in placements[:4]:
                    newly_filled = state.place(cand, direction, r, c)
                    topic_counts[cand.topic] += 1

                    if backtrack(depth + 1):
                        return True

                    topic_counts[cand.topic] -= 1
                    state.unplace(newly_filled)

            return False

        if backtrack(0):
            verified_words = _extract_and_verify_words(state)
            if verified_words is not None:
                layout_score = _score_layout(state, strategy)
                if layout_score > best_score:
                    best_score = layout_score
                    best_result = (state.to_strings(), verified_words)

    if best_result is None:
        raise RuntimeError(
            f"Could not pack {WORD_COUNT} connected words into a {GRID_SIZE}x{GRID_SIZE} grid "
            f"from {len(candidates)} candidates."
        )

    return best_result
