# Precision check before estimation

No estimate from the actual data was computed or viewed. Each figure is the effect
the primary test would detect with 80 percent power (5 percent, two-sided), from
placebo histories (block 1), placebo dates (block 2) or resampled countries (block 3).

First draft of the specification (`power_first_draft.json`):

| Block | Detectable effect | Verdict |
|---|---|---|
| 1. Policy mix, hikes under pressure, 6 months | 7.9 points; 44 cases with rising claims | Fails the stop rule (5 points, set beforehand) |
| 2. Mean 5-day move over nine adverse events | 0.6 points | Adequate |
| 3. Change in the 2025 gap, governance plus claims | 17 points, against a gap of 10.5 | Not informative |

Alternatives (300 placebo histories or 200 resamples each):

| Design | Detectable effect | Cases with rising claims |
|---|---|---|
| Block 1, all rate increases | 3.0 | 116 |
| Block 1, all increases, without Turkey and Russia | 3.6 | 107 |
| Block 1, pressure, without Turkey and Russia | 7.6 | 40 |
| Block 1, pressure, without them, any rise in claims | 4.7 | 93 |
| Block 3, claims only | 3.0 | |
| Block 3, government effectiveness only, 19 countries | 8.7 | |
| Block 3, both, without Turkey and Russia | 6.5 | |


## Decision (author, 26 December 2026, before any estimate)

Block 1 compares all rate increases; the pressure-only contrast is reported as
imprecise. Block 3 tests central bank claims only; governance is descriptive.
Final precision (`power_final.json`, 1,000 placebo histories; 500 resamples): block 1
3.3 points, block 1 under pressure 7.9, block 2 0.6 points, block 3 3.6 points.
