# Self-Improving News Crossword Engine

An automated two-agent system built for the **AI Engineer (Intern – Content Engine)** assignment at **dubdub**:

1. **Self-Improving Creator Agent:** Converts a single day's news into a valid $9 \times 9$, 8-word connected crossword puzzle and automatically improves its own puzzle-making strategy across 5 unattended rounds using *only* play feedback.
2. **Frozen 3-Persona Player Agent:** Plays every puzzle as three distinct readers (`sports_fan`, `entertainment_fan`, `current_affairs_fan`) with strict full-article vs. headline-only knowledge boundaries, zero memory between puzzles, and deterministic consecutive-miss give-up limits (`3`, `4`, and `6`).

**Target:** Calibrate puzzle difficulty so all three personas consistently solve **5 or 6 out of 8 words**.

---

## Architecture Overview

```text
Guardian News API (strict YYYY-MM-DD, cached locally)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ CREATOR AGENT (Versioned CreatorStrategy JSON)           │
│ 1. LLM mines verbatim-grounded candidates per topic      │
│ 2. Pure-Python backtracking packs valid 9x9 connected    │
│    grid matching topic, depth & intersection targets     │
└─────────────────────────┬────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────┐
│ FROZEN PLAYER AGENT (Zero memory, never sees answers)    │
│ • sports_fan          (full sports, else headlines, 3)   │
│ • entertainment_fan   (full ent.,   else headlines, 4)   │
│ • current_affairs_fan (full news,   else headlines, 6)   │
│ 2-pass board reveal + deterministic miss-streak tracker  │
└─────────────────────────┬────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────┐
│ SELF-IMPROVER (Deterministic Diagnostics + Critic LLM)   │
│ Analyzes word-by-word outcomes -> updates round_N.json   │
│ & logs changes to data/outputs/improvement_log.{json,md} │
└──────────────────────────────────────────────────────────┘
```

# Project Structure

crossword-engine/
├── check_puzzle.py              # Official assignment format & rule validator
├── config.py                    # Central paths, persona limits, and LLM settings
├── run_training.py              # Single command: runs all 5 unattended training rounds
├── run_final.py                 # Runs frozen Round 5 Creator on 3 unseen dates
├── generate_report.py           # Generates REPORT.md & puzzle_preview.md
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variable template
├── REPORT.md                    # One-page technical report (generated from final run)
├── src/
│   ├── models.py                # Pydantic schemas (News, Strategy, Puzzle, Plays, Logs)
│   ├── news_fetcher.py          # Guardian Open Platform fetcher + strict date cache
│   ├── llm_client.py            # Unified structured JSON client (Ollama local / Groq cloud)
│   ├── creator_agent.py         # Verbatim-grounded candidate extractor + Creator pipeline
│   ├── grid_builder.py          # Pure-Python 9x9 backtracking crossword grid packer
│   ├── player_agent.py          # Frozen 3-persona 2-pass crossword simulator
│   └── self_improver.py         # Diagnostics + damped strategy reflection loop
└── data/
    ├── news_cache/              # Cached daily news JSON bundles (YYYY-MM-DD.json)
    ├── strategy/                # Evolved strategy snapshots (round_0.json .. round_5.json)
    └── outputs/
        ├── training/            # round-1.json .. round-5.json
        ├── final/               # final-1.json, final-2.json, final-3.json
        ├── improvement_log.json # Machine-readable 5-round improvement log
        ├── improvement_log.md   # Human-readable 5-round improvement log
        └── puzzle_preview.md    # Rendered grids & clues for visual review

# Setup Instructions

1. Prerequisites

* **Python 3.10+**
* **Ollama** installed and running locally ([ollama.com](https://ollama.com))  *(recommended — zero rate limits)* , **or** a Groq API key.
* A free Guardian Open Platform API key ([open-platform.theguardian.com/access](https://www.google.com/search?q=https%3A%2F%2Fopen-platform.theguardian.com%2Faccess%2F)) — `"test"` works out of the box for light usage.

2. Install Dependencies

```Shell
git clone <your-repo-url>
cd crossword-engine

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

3. Pull the Local Model (Recommended Default)

```Shell
ollama pull qwen3:8b
```

4. Configure .env
   Copy .env.example to .env:

```Shell
# Windows:
copy .env.example .env
# macOS / Linux:
cp .env.example .env
```

Default `.env` for local Ollama:

```Shell
GUARDIAN_API_KEY=test

LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CREATOR_MODEL=qwen3:8b
OLLAMA_PLAYER_MODEL=qwen3:8b
OLLAMA_NUM_CTX=8192
```

# How to Run

1. Run the 5-Round Unattended Self-Improvement Loop (Single Command)
   No manual edits occur between rounds. The Creator starts at default Strategy v0 and updates itself after every round:

```Shell
python run_training.py
```

Optional custom dates:

```Shell
python run_training.py --dates 2026-12-18 2026-12-19 2026-12-20 2026-12-21 2026-12-22
```

Outputs:

* `data/outputs/training/round-1.json` … `round-5.json`
* `data/strategy/round_0.json` … `round_5.json`
* `data/outputs/improvement_log.json` and `data/outputs/improvement_log.md`

2. Run Final Evaluation on 3 Unseen Days
   Loads the frozen Round 5 strategy (data/strategy/round_5.json) and generates final-1.json, final-2.json, and final-3.json (including the day before submission):

```Shell
python run_final.py --dates 2026-12-29 2026-12-30 2026-12-31
```

3. Validate All Final Puzzles

```Shell
python check_puzzle.py data/outputs/final/final-1.json data/outputs/final/final-2.json data/outputs/final/final-3.json
```

Every file must output `PASS`.

4. Generate the One-Page Report & Visual Preview

```Shell
python generate_report.py
```

Generates `REPORT.md` and `data/outputs/puzzle_preview.md` directly from your run artifacts.

5. Create `.gitignore` (Root Folder)

```Shell
# Python & virtual environments
__pycache__/
*.py[cod]
.venv/
venv/

# Secrets
.env

# OS / Editor files
.DS_Store
Thumbs.db
.vscode/
.idea/

# Raw cached Guardian API articles (re-fetched automatically by news_fetcher.py)
data/news_cache/
Final One-Shot Execution & Submission Checklist
Once you save the files above (and verify player_agent_2.py is saved as src/player_agent.py), run this exact 4-command sequence once:

Bash
# 1. Run all 5 training rounds unattended (zero manual edits)
python run_training.py

# 2. Run final frozen Creator on 3 unseen dates (includes yesterday, 2026-12-31)
python run_final.py --dates 2026-12-29 2026-12-30 2026-12-31

# 3. Official validator check on all 3 final JSON files
python check_puzzle.py data/outputs/final/final-1.json data/outputs/final/final-2.json data/outputs/final/final-3.json

# 4. Auto-generate REPORT.md and data/outputs/puzzle_preview.md
python generate_report.py
```

```Shell
python run_training.py
```
