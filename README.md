# Legal Document Verification

**Neuro-symbolic rule generation from tax statutes with Qwen3-8B, evaluated against gold Prolog rules using LLM-as-a-judge**

M.Tech project (CS57003), Department of Computer Science and Engineering, IIT Kharagpur
Author: Deepesh Singh (22CS30020)
Supervisor: Prof. Sourangshu Bhattacharya
Autumn Semester 2026-27 (November 2026)

---

## Overview

Statutes contain nested conditions, numerical constraints, exceptions and cross-references, which makes them hard to turn into logically consistent, machine-interpretable rules. This project builds an algorithm that uses **Qwen3-8B** (run locally through Ollama) to convert statute text into **variables, predicates, rules and exact supporting spans**, and evaluates the output on the **SARA** dataset of United States tax law.

The project covers two questions:

1. Can a small open-weight LLM write a usable first version of a legal rule benchmark?
2. How reliable is LLM-as-a-judge for measuring how close generated rules are to gold rules?

The work is limited to statute text and the hand-written Prolog encoding that ships with SARA. The SARA cases are not used, and the system does not extract case facts or answer legal questions.

## Key Results

| Item | Value |
|---|---|
| Statute units | 29 (from 9 IRC sections) |
| Generated variables / predicates / rules | 193 / 153 / 108 |
| Failed units | 0 |
| Gold rules (extracted from Prolog) | 190 (28 units; section 63(g) has none) |
| Gold-generated pairs judged | 1,091 |
| Krippendorff's alpha (4 judges, interval) | 0.134 (low agreement) |

**Mean rule similarity of the best-matching pair per unit (0-100), 28 units:**

| Judge | Mean | Median | SD | Min | Max |
|---|---|---|---|---|---|
| Qwen3-8B (primary) | 88.3 | 95.0 | 17.6 | 40 | 100 |
| Claude Sonnet 5.5 | 74.0 | 78.5 | 14.9 | 42 | 95 |
| GPT-6 | 78.9 | 82.0 | 11.5 | 55 | 94 |
| Gemini 2.5 Flash | 92.2 | 92.0 | 3.0 | 87 | 98 |

These numbers describe how each judge scored in this experiment. They do not show that one judge is more accurate than another. The main finding is that the outcome of the evaluation depends strongly on the judge.

## Method

### 1. Generation pipeline (three stages)

Each unit goes through three stages, each with its own prompt. The output of a stage is checked before it is passed on.

1. **Variables**: reusable legal concepts in PascalCase (persons, money, time, categories, outcomes, exceptions). Numeric values are not variables.
2. **Predicates**: facts about the variables, in snake_case, of one of six types: `status`, `relationship`, `datatype`, `definition`, `cross_reference`, `exception`. A trigger and its outcome must be separate predicates.
3. **Rules**: IF all conditions (joined by AND) THEN conclusion, with constants, an exact supporting span and an explanation. One rule is written per separate provision, bracket or exception.

All prompts demand JSON-only output and spans copied exactly from the statute. The full prompts are in the thesis report (Appendix A).

### 2. Validation and repair

| Check | Action |
|---|---|
| Broken or malformed JSON | Parsed and repaired; repair prompt if parsing fails |
| Undefined predicate | Model reconciles rules and predicate list (up to 3 times); rule stage restarts if it fails |
| Circular rule | Rewritten (up to 3 rounds); removed with a warning if still circular |
| Weak predicate set | Retried with a stronger prompt, then a targeted correction |
| Possible missing rules | Warning; unit is rerun in the retry pass |
| Near-circular rule, no shared argument, placeholder conclusion, number not in statute, inexact span | Warning stored with the unit |

Units that fail or are flagged as possibly missing rules go through a **retry pass** with a larger budget (8 outer attempts and 5 reconciliation attempts instead of 4 and 3), for up to 5 rounds.

### 3. Gold rules from Prolog

A program with no LLM reads the SARA Prolog statutes and converts **one clause into one gold rule**. The head becomes the conclusion, each body part joined by AND becomes a condition, numbers are collected into constants, and the supporting span is taken from the statute comments above the clause. Seven section-level dispatcher rules and five helper-predicate rules are kept separately and are not compared.

### 4. LLM-as-a-judge

For each unit, every gold rule is paired with every generated rule (n x m pairs, 1,091 in total). The judge scores each pair from 0 to 100 using a rubric with seven score bands and ceilings (for example, a different conclusion gives at most 40, and a different decisive constant gives at most 50). The score comes from the judge prompt and is not a mathematical formula. The best pair of each unit is selected, and means are taken over these 28 best pairs.

- **Qwen3-8B** is the primary judge, run by script (temperature 0, seed 0, top_p 0.9, 8,192-token context, 450 max generated tokens, cached responses).
- **Claude Sonnet 5.5, GPT-6 and Gemini 2.5 Flash** were run manually with the same prompts, scales and files.

## Data

| IRC section | Title | Units | Gold rules | Generated rules |
|---|---|---|---|---|
| 1 | Tax imposed | (a), (b), (c), (d) | 27 | 20 |
| 2 | Definitions and special rules | (a), (b) | 21 | 12 |
| 63 | Taxable income defined | (a), (b), (c), (d), (f), (g) | 32 | 15 |
| 68 | Limitation on itemized deductions | (a), (b), (f) | 9 | 7 |
| 151 | Personal exemptions | (a), (b), (c), (d) | 14 | 8 |
| 152 | Dependent defined | (a), (b), (c), (d) | 30 | 13 |
| 3301 | Rate of tax | full section | 1 | 1 |
| 3306 | Definitions | (a), (b), (c) | 48 | 26 |
| 7703 | Determination of marital status | (a), (b) | 8 | 6 |
| **Total** | | **29 units** | **190** | **108** |

Unit 63(g) has no gold rule, so no pair can be formed. It is a gap in the data, not a score of zero.

## Setup

### Requirements

- Python 3.9+
- [Ollama](https://ollama.com) with the `qwen3:8b` model
- Python packages: `requests`, `pandas`, `openpyxl`, `python-dotenv`

```bash
pip install requests pandas openpyxl python-dotenv
ollama pull qwen3:8b
```

### Environment variables

Create a `.env` file:

```
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen3:8b
```

### Generation settings

| Setting | Generator | Judge |
|---|---|---|
| Temperature | 0.1 | 0 (seed 0) |
| top_p | 0.9 | 0.9 |
| Context window | 8,192 tokens | 8,192 tokens |
| Max generated tokens | 4,096 | 450 |
| Request timeout | 600 s (3 retries, 5 s wait) | up to 3 attempts per prompt |

## Pipeline Steps

1. Clean and split the SARA statute text into 29 units.
2. Generate variables, predicates and rules for every unit with Qwen3-8B (one JSON file per unit).
3. Convert the Prolog statutes into gold rules (one JSON file per unit).
4. Pair every gold rule with every generated rule of the same unit and judge them with Qwen3-8B.
5. Give the same files to the other three judges.
6. Compare the judges and compute Krippendorff's alpha.

Add the exact script names and commands for each step here, matching the files in this repository.

## Findings

- **What works:** All 29 units produced rules. The checks leave no circular rule, no placeholder conclusion and no invented number in the final output.
- **Where it falls short:** Generated rules are shorter than gold rules (1.5 against 4.6 conditions on average), contain no groups of alternatives and rarely contain calculations. In 22 of 28 scored units the generator wrote fewer rules than the gold set. The gap is largest in long, multi-provision units such as 3306(c) (23 gold vs 13 generated), 63(c) (18 vs 6) and 152(d) (14 vs 3).
- **Lowest-scoring units across judges:** 1(a), 151(b), 63(d), 151(c) and 3301.
- **Judge dependence:** The same rules score 74.0, 78.9, 88.3 or 92.2 depending on the judge. Gemini 2.5 Flash uses a very narrow score range (SD 3.0) and its scores correlate weakly or negatively with the other judges.

## Limitations

- Qwen3-8B judges rules it generated itself, which may introduce self-style bias.
- Claude Sonnet 5.5, GPT-6 and Gemini 2.5 Flash were run manually, so those results are not fully repeatable.
- Means are over the best pair of each unit, not over all 1,091 pairs.
- Gold rules are written to execute on case facts (dates, events), so part of their structure does not appear in the statute text.
- The study covers one dataset (SARA, US tax law).

## Future Work

- Extend to more statutory sections and other areas of law.
- Integrate the generated rules into LLM reasoning so conclusions are backed by explicit logical conditions.
- Combine generated rules with facts extracted from case documents for legal reasoning and decision support.
- Standardise judging criteria to improve agreement between judges.

## References

1. N. Holzenberger, A. Blair-Stanek, and B. Van Durme, "A dataset for statutory reasoning in tax law entailment and question answering," NLLP Workshop, 2020.
2. R. Kowalski, "Predicate logic as programming language," IFIP Congress, 1974.
3. M. J. Sergot et al., "The British Nationality Act as a logic program," Communications of the ACM, 29(5), 1986.
4. L. Zheng et al., "Judging LLM-as-a-judge with MT-Bench and Chatbot Arena," NeurIPS Datasets and Benchmarks Track, 2023.
5. K. Krippendorff, *Content Analysis: An Introduction to Its Methodology*, 4th ed., SAGE, 2018.
6. A. Yang et al., "Qwen3 technical report," arXiv:2505.09388, 2025.
7. G. Comanici et al., "Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities," arXiv:2507.06261, 2025.
8. Ollama: https://ollama.com

## Author

Deepesh Singh (22CS30020), Department of Computer Science and Engineering, IIT Kharagpur
