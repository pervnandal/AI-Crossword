# Crossword Engine — 5-Round Self-Improvement Log

| Round | Date | Sports Fan | Entertainment Fan | Current Affairs Fan | Target Error |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 2026-12-18 | 1/8 (quit) | 2/8 (quit) | 1/8 (quit) | 11 |
| 2 | 2026-12-19 | 0/8 (quit) | 1/8 (quit) | 1/8 | 13 |
| 3 | 2026-12-20 | 3/8 (quit) | 0/8 (quit) | 7/8 | 8 |
| 4 | 2026-12-21 | 0/8 (quit) | 3/8 (quit) | 1/8 (quit) | 11 |
| 5 | 2026-12-22 | 2/8 (quit) | 5/8 | 4/8 | 4 |

## Round 1 — 2026-12-18 (`round-1`)
- **Scores:** sports_fan=1/8, entertainment_fan=2/8, current_affairs_fan=1/8 (target error: 11)
- **Diagnosis:** Home personas failed to solve their own topic clues due to vague clues and insufficient headline focus. Outsiders solved zero clues, indicating poor cross-topic accessibility. Current_affairs_fan missed CHERNOBYL (headline-based) and sports_fan missed BOWLER (headline-based), showing need for clearer headline-driven clues.
- **Changes made for next round:**
  - Increase headline_clue_ratio to 0.75 to prioritize headline-based clues for home topics
  - Set 'current_affairs' and 'sports' to 'deep_article' depth to ensure home fans solve their own clues
  - Add rule: 'Use headline-specific terminology in clues for home topics'
  - Raise min_intersections_target to 10 for better grid connectivity
  - Adjust preferred word lengths to 5-8 to accommodate longer headline-based answers

## Round 2 — 2026-12-19 (`round-2`)
- **Scores:** sports_fan=0/8, entertainment_fan=1/8, current_affairs_fan=1/8 (target error: 13)
- **Diagnosis:** Home personas failed to solve their own topic clues due to ambiguous clues and insufficient headline anchoring. Outsiders solved zero clues because cross-topic clues relied on obscure article excerpts, not verbatim headlines. Current_affairs and entertainment topics were over-locked to 'deep_article' depth, making them inaccessible even to home fans.
- **Changes made for next round:**
  - Increase headline_clue_ratio to 0.8 to prioritize headline-based clues for all topics
  - Set 'entertainment' and 'current_affairs' to 'headline' depth to ensure clues are solvable from headlines alone
  - Revise clue_style_rules to mandate verbatim headline phrases for cross-topic clues and eliminate abstract metaphors
  - Raise min_intersections_target to 12 to improve grid connectivity without increasing word length

## Round 3 — 2026-12-20 (`round-3`)
- **Scores:** sports_fan=3/8, entertainment_fan=0/8, current_affairs_fan=7/8 (target error: 8)
- **Diagnosis:** Home personas missed their own topic clues due to overly rigid headline-only constraints (e.g., entertainment_fan failed 3D BENNET, sports_fan missed 4D GREAVES). Current_affairs_fan solved 7/8 but missed 7A TORIES due to ambiguous clue. Outsiders solved zero clues, indicating need for mixed-depth clues and clearer non-home topic anchors.
- **Changes made for next round:**
  - Lower headline_clue_ratio to 0.7 to allow mixed-depth clues for outsider topics
  - Set 'entertainment' to 'mixed' depth to enable partial headline/article clue solving
  - Revise clue_style_rules to permit non-home topic clues to reference article excerpts when headlines are ambiguous
  - Reduce min_intersections_target to 10 to avoid over-constraining grid complexity

## Round 4 — 2026-12-21 (`round-4`)
- **Scores:** sports_fan=0/8, entertainment_fan=3/8, current_affairs_fan=1/8 (target error: 11)
- **Diagnosis:** Home personas missed their own topics due to vague clues lacking headline anchors; outsiders failed entirely because clues relied on article excerpts without clear headline references. Current_affairs_fan struggled with ambiguous clues (ROW, TOXIC) despite topic depth being set to 'headline'.
- **Changes made for next round:**
  - Increase headline_clue_ratio to 0.8 to prioritize headline-based clues for all topics, improving outsider solvability
  - Set 'current_affairs' to 'mixed' depth to balance headline/article clues, preventing total failure for outsiders
  - Require home-topic clues to include verbatim headline phrases for unambiguous solving
  - Prohibit generic terms in cross-topic clues; mandate specific article excerpt references for outsiders

## Round 5 — 2026-12-22 (`round-5`)
- **Scores:** sports_fan=2/8, entertainment_fan=5/8, current_affairs_fan=4/8 (target error: 4)
- **Diagnosis:** Sports_fan and current_affairs_fan struggled due to home-topic clues lacking clear headline anchors (e.g., 7A XAVIER, 5D ARTIST), while entertainment_fan succeeded with precise headline-based clues. Mixed-depth clues for sports and current_affairs caused inconsistent solving, and some clues used generic terms (e.g., 'artist' instead of named entities).
- **Changes made for next round:**
  - Lower headline_clue_ratio to 0.75 to allow mixed-depth clues for sports and current_affairs, balancing home-topic accuracy with outsider solvability
  - Set 'sports' to 'deep_article' depth to ensure home fans solve their own clues with verbatim article excerpts
  - Require all clues to explicitly reference named entities from headlines/articles, banning generic terms like 'artist' or 'professor'
  - Increase min_intersections_target to 12 to improve grid connectivity for cross-topic clues
