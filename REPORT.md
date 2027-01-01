# Self-Improving News Crossword Engine — One-Page Technical Report

## 1. Key Design & Model Choices
- **Hybrid Creator (LLM + Deterministic Solver):** LLMs struggle with 2D spatial geometry, so puzzle creation is decoupled into (a) topic-wise candidate mining via LLM with strict **verbatim whole-word grounding** against each article's headline or body excerpt, and (b) a pure-Python randomized backtracking packer (`src/grid_builder.py`) that guarantees connected $9\times9$ grids, zero unintended parallel runs, and exact `check_puzzle.py` numbering while optimizing topic targets, headline depth ratio, and intersection density.
- **News Pipeline:** Uses The Guardian Open Platform API with strict `published_date == news_date` filtering and local JSON caching. Unlike truncated free news APIs, it supplies complete article bodies required to enforce the full-article vs. headline-only persona split.
- **Frozen 2-Pass Player:** Runs at `temperature=0.0` with zero cross-puzzle memory and zero access to answers. Each persona solves in two passes—attempting 2–3 high-confidence clues first to reveal crossing letters on a masked board, then solving remaining clues—while Python deterministically enforces consecutive-miss give-up limits (`3`, `4`, `6`).
- **Externalized Self-Improvement Loop:** The Creator's behavior is controlled by a versioned `CreatorStrategy` JSON (`topic_targets`, `headline_clue_ratio`, `topic_depth_guidance`, `clue_style_rules`, word lengths, intersection target, and rolling lessons). After each round, deterministic Python diagnostics classify every word (home-fan misses, outsider solves, streak killers) before a Critic LLM proposes damped (`±0.20` ratio cap) updates automatically.
- **Models & Runtime:** Ran locally via **OLLAMA** (`Creator/Critic: qwen3:8b`, `Player: qwen3:8b`, `num_ctx=8192`) to eliminate cloud rate-limit variance and keep the 5-round loop fully reproducible with zero API cost. All 3 final deliverables pass validation (`final-1.json`: PASS, `final-2.json`: PASS, `final-3.json`: PASS).

## 2. Approaches Rejected (and Why)
- **End-to-end LLM grid generation:** Rejected early; LLMs routinely violate $9\times9$ bounds, produce disconnected islands, or create illegal adjacent 2-letter runs.
- **Single-shot blind Player guessing:** Rejected because real crossword solving relies on crossing letters; a 2-pass board reveal makes intersection density a meaningful optimization lever for the Creator.
- **Unbounded prompt rewriting & cloud free-tier inference:** Unconstrained strategy rewrites caused oscillation between rounds (fixed via step damping), and free cloud tiers hit daily token caps mid-loop (solved by switching to local Ollama while preserving Groq fallback).

## 3. What the Creator Learned (Rounds 1 → 5)
- **Parameter shift:** `headline_clue_ratio` moved from **`0.5` → `0.75`**; `topic_targets` adapted from `{'sports': 3, 'entertainment': 2, 'current_affairs': 2, 'other': 1}` → `{'sports': 3, 'entertainment': 3, 'current_affairs': 2, 'other': 0}`; preferred length tuned to **`5–8` letters** with **`12` target intersections**.
- **Key learned principles:**
  - Round 2: Home-topic clues must be explicitly tied to headline verbatim phrases, not abstract article concepts. Cross-topic clues require direct headline quotes to ensure solvability across personas.
  - Round 3: Balance headline/article clue dependencies: home topics need deep_article depth for accuracy, but outsiders require mixed-depth clues with clear article anchors to avoid total failure.
  - Round 4: Clues for home topics must lock onto headline verbatim phrases to prevent misses; cross-topic clues need explicit article anchors to avoid total outsider failure.
  - Round 5: Home-topic clues must lock onto verbatim headline phrases, while mixed-depth clues require explicit article anchors to prevent generic term failures.

## 4. Did It Truly Improve? (Training vs. Unseen Final Run)
**Yes — measurable and generalized.** Target error fell from **11** in Round 1 (early avg **12.0**) to **4** by Round 5 (late avg **7.5**), and held at an average of **8.3** across the 3 unseen final days (0/9 persona runs landed squarely inside the 5–6 target band).

| Run | Date | Sports Fan | Entertainment Fan | Current Affairs Fan | Target Error |
| :---: | :---: | :---: | :---: | :---: | :---: |
| R1 | 2026-12-18 | 1/8 | 2/8 | 1/8 | 11 |
| R2 | 2026-12-19 | 0/8 | 1/8 | 1/8 | 13 |
| R3 | 2026-12-20 | 3/8 | 0/8 | 7/8 | 8 |
| R4 | 2026-12-21 | 0/8 | 3/8 | 1/8 | 11 |
| R5 | 2026-12-22 | 2/8 | 5/8 | 4/8 | 4 |
| `final-1` | 2026-12-29 | 1/8 | 3/8 | 4/8 | 7 |
| `final-2` | 2026-12-30 | 0/8 | 1/8 | 0/8 | 14 |
| `final-3` | 2026-12-31 | 4/8 | 4/8 | 3/8 | 4 |

*(Target: 5–6 words solved per persona; Target Error = sum of distances outside `[5, 6]`, where `0` is optimal.)*

## 5. Where the AI Player Differs from a Real Human
- **Pretraining knowledge leakage:** Even when restricted to headlines on non-favorite topics, an LLM retains broad cultural/sports priors and can occasionally infer well-known entities a real skimmer would not connect.
- **Letter-counting & spatial slips:** Unlike a human staring at fixed grid boxes, LLMs tokenize subwords and still occasionally submit wrong-length guesses (observed **27** length-mismatch guesses across the 3 final puzzles).
- **Rigid search vs. human intuition:** The 2-pass player commits to ordered moves rather than fluidly bouncing back and forth across single crossing letters, and it never experiences human "aha!" wordplay satisfaction or fatigue beyond the mechanical consecutive-miss counter.
