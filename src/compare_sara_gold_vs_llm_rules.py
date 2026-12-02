#!/usr/bin/env python3
"""
compare_sara_gold_vs_llm_rules.py

Compares the LLM-generated SARA rules with the gold rules (parsed from the Prolog
statutes) using an LLM as the semantic judge.

WHAT IT DOES
------------
1. SECTION-WISE.  Gold and LLM rules are only ever compared inside the same section
   (unit, e.g. section_1_a).  A section with n gold rules and m LLM rules has n x m
   pairs; every one of them gets a combined score from the judge.  Nothing is pre-filtered.

2. THREE SCORES, each given directly by the LLM on a 0-100 scale (no formula, no
   weighting, no string-similarity metric is used anywhere to produce a score):

     rule_similarity      the two rules WITHOUT their spans
     span_similarity      the two spans WITHOUT their rules
     combined_similarity  the two (rule + span) records, judged together

   Each score comes from its own prompt, and each prompt only contains what that score
   is about: the rule prompt has no span text, the span prompt has no rule text.

3. SELECTION (per section).  ONE pair per section: the (gold rule, LLM rule) pair of that
   section with the highest COMBINED similarity (judged for all n x m pairs; ties -> higher
   rule similarity, then higher span similarity, then file order).  The three means
   (rule, span, combined) are taken over these selected pairs.
   LLM cost: one combined call per pair, then rule + span for the winner only.

JUDGE SETTINGS (this script only; llm_client.py and the rule generator are not touched)
   The judge calls Ollama directly with its own request: temperature 0 and a fixed seed (--seed / JUDGE_SEED, default 0).
   Model: --judge-model, else JUDGE_MODEL, else OLLAMA_MODEL, else qwen3:8b.  Host: OLLAMA_HOST.
   --combined-prompt v1 (default) is the original combined wording.  v2 makes the judge classify the rules and the spans
   first and caps the combined score by the weaker part; with qwen3:8b it did not help (scores saturate), so use it only with a
   stronger judge.  Rule and span prompts do not depend on this choice, so their cached replies stay valid.

4. AVERAGES (rule, span, combined) are taken over the selected pairs only:
   one pair per section (29 pairs on the current data).

OUTPUT
   reports/sara_gold_vs_llm_comparison.json   the report (selected pairs + summary)
   reports/sara_gold_vs_llm_judge_cache.jsonl every judge reply, so that repeating or
                                              resuming a run asks the LLM nothing twice.
                                              Keep it: with it, re-running takes seconds
                                              instead of hours.

USAGE (from Legal_Benchmark_Generation/)
   python src/compare_sara_gold_vs_llm_rules.py --dry-run          # how many LLM calls are still needed
   python src/compare_sara_gold_vs_llm_rules.py                    # run (resumable)
   python src/compare_sara_gold_vs_llm_rules.py --workers 4        # parallel requests
   python src/compare_sara_gold_vs_llm_rules.py --sections section_1_a section_63_c
   python src/compare_sara_gold_vs_llm_rules.py --print-prompts    # show the 3 prompts of one pair
   python src/compare_sara_gold_vs_llm_rules.py --self-test        # tests that need no LLM

Interrupting (Ctrl-C) is safe: every reply is cached as it arrives.  The cache key contains
the full prompt text and the model name, so editing a prompt or switching model re-asks
exactly the prompts that changed (PROMPT_VERSION is an extra label you can bump to force a
full re-run).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (same layout as the rest of the project; run from Legal_Benchmark_Generation/)
# ---------------------------------------------------------------------------
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent

GOLD_DIR = PROJECT_ROOT / "Grounded_rules" / "sara_rules_prolog_gold"
LLM_DIR = PROJECT_ROOT / "benchmark_v3" / "final_outputs" / "units"
SECTIONS_FILE = PROJECT_ROOT / "data" / "sara" / "sara_sections.json"
REPORTS_DIR = PROJECT_ROOT / "reports"

JSON_OUT = REPORTS_DIR / "sara_gold_vs_llm_comparison.json"
CACHE_FILE = REPORTS_DIR / "sara_gold_vs_llm_judge_cache.jsonl"
SELECTION_MODE = "per-section"
SELECTION_TEXT = ("per section: the single (gold rule, LLM rule) pair with the highest combined similarity; "
                  "ties broken by rule similarity, then span similarity, then file order")

SCHEMA_VERSION = "sara-gold-vs-llm-2"
PROMPT_VERSION = "sara-semantic-sim-v1"           # part of every cache key; bumping it re-asks EVERYTHING
COMBINED_PROMPT_VERSION = "combined-v1"            # default wording; --combined-prompt v2 switches (the prompt text itself is in the cache key)
DEFAULT_OLLAMA_HOST = "http://10.14.20.23:11434"
DEFAULT_JUDGE_MODEL = "qwen3:8b"
DEFAULT_JUDGE_SEED = 0
JUDGE_CTX_TOKENS = 8192
TEMPERATURE = 0.0          # deterministic judging
MAX_TOKENS = 450           # a reply is one short JSON object
MAX_ATTEMPTS = 3

# =============================================================================
# 1. THE EVALUATION PROMPTS
# =============================================================================
# Static instruction text comes FIRST and is identical for every pair, then the
# section's statute text (identical for every pair of that section), and the pair
# itself comes LAST.  Servers that cache a common prompt prefix (Ollama does) then
# only have to process the pair-specific tail.
#
# The prompts never say which rule is "gold" or "LLM": the judge sees only RULE A
# and RULE B (A is always the gold rule, B the LLM rule), so the source cannot bias it.

_ROLE = """\
You are a senior reviewer with expert knowledge of U.S. federal tax law (the Internal Revenue Code) and of formal logic and Prolog-style encodings of legal rules. You are evaluating a benchmark of legal rules that were extracted from statutes in two different ways.

Your task is to judge how SEMANTICALLY SIMILAR two items are: similar in meaning and legal effect, NOT in wording, spelling, ordering or notation. Answer with one integer score from 0 to 100. Your scores will be compared across thousands of pairs, so apply the scale below strictly and consistently, use the whole range, and never inflate a score because the two items merely look related."""

_RULE_SCALE = """\
SCORE SCALE
  100     Equivalent. Same legal effect and same logical structure: either rule could replace the other without changing any legal outcome. Differences are only names, variable spelling, ordering, formatting or number notation.
  90-99   Equivalent in effect; only immaterial differences (an implied or redundant condition, harmless rewording).
  75-89   Same provision, same conclusion and same core conditions; one minor detail is missing, extra or different and rarely changes an outcome.
  50-74   Same provision and conclusion, but a material condition, exception, connective (AND/OR/NOT) or constant differs or is missing, or one rule is clearly broader or narrower than the other.
  25-49   Same general subject but a different legal effect: the conclusion differs in substance, or major parts of the logic are missing.
  1-24    Barely related: they share only a topic, a term or a predicate name.
  0       Unrelated, or they reach contradictory results.

CEILINGS (apply every one that holds)
  - Contradictory or opposite legal effect (for example taxed vs. not taxed, or a condition and its negation): score 20 or less.
  - Different conclusion or legal outcome: score 40 or less.
  - Same conclusion but a decisive constant differs (a threshold, rate, amount, age, count or time period), or the rules cover disjoint ranges or classes: score 50 or less.
  - A mandatory condition of one rule has no counterpart in the other: score 74 or less, and lower when several are missing.
  - Same topic or keywords only: score 24 or less.
  - Never reward length, detail or legal-sounding wording, and never assume content that is not written."""

_RULE_CRITERIA = """\
HOW TO COMPARE TWO RULES (work through all eight points before you decide)
  1. Legal meaning: which provision and which legal question does each rule encode? Is the interpretation of the statute the same?
  2. Conclusion (the part after IF ... THEN): same outcome, same subject, same polarity?
  3. Conditions: map every condition of A to the condition of B that means the same thing, and vice versa. Note conditions that exist in only one rule. A condition that merely restates another condition, or is implied by the conclusion, is not a real difference.
  4. Logical structure: AND / OR / NOT, if-then-else, nesting; the scope of a negation; quantification (any / every / at least one); exceptions.
  5. Numbers and comparisons: thresholds, rates, amounts, periods; strict vs. non-strict bounds (< vs =<, "over" vs "not over"). Notation differences are not differences: $36,900 = 36900, and 36, 36% and 0.36 are the same value when it is a rate.
  6. Predicates and arguments: judge what each predicate MEANS (use its name, any notes provided, the statute and the notation guide), not how it is spelled. A predicate that points to another provision is a reference to that provision. If one rule states inline what the other delegates to a referenced provision, give partial credit only to the extent the content plausibly corresponds; never assume content you cannot see.
  7. Variables: names are arbitrary. Compare the ROLE each variable plays: what it denotes, which conditions bind it, where else it is used and in which argument position.
  8. Granularity: if one rule is only a fragment of what the other expresses, or the two split the provision differently, score the overlap in meaning, not equivalence."""

_NOTATION = """\
NOTATION GUIDE
  - A rule reads: IF all CONDITIONS hold THEN the CONCLUSION holds. Inside a condition AND, OR, NOT and (IF c THEN t ELSE e) can be nested. Comparisons and assignments are Prolog-style (=<, >=, =\\=, =, is); "_" is an anonymous variable.
  - A predicate named like s63, s7703, s2_a or s152_c_1_A stands for the Internal Revenue Code provision with that citation (section 63, section 7703, section 2(a), section 152(c)(1)(A)); it holds when that provision applies.
  - Some rules use an event vocabulary. A name ending in an underscore is an event or entity type: marriage_(E), death_(E), joint_return_(E), nonresident_alien_(X). agent_(E, P), patient_(E, X), purpose_(E, X), location_(E, X), amount_(E, N) attach participants and properties to the event E; start_(E, D) and end_(E, D) give its dates (strings "YYYY-MM-DD").
  - Date and relationship helpers: is_before(D1, D2) is true when D1 is earlier than D2; first_day_year(Y, D) and last_day_year(Y, D) give 1 January and 31 December of year Y; duration(D1, D2, N) is the length from D1 to D2; earliest and latest pick the earliest or latest date of a list; is_child_of(X, Y, From, To) and similar kinship helpers hold over the interval From..To.
  - Standard Prolog list and arithmetic built-ins (findall, member, length, sum_list, round, max, min, between) have their usual meaning."""

_RULE_EXAMPLES = """\
CALIBRATION EXAMPLES (invented; they only illustrate the scale)
  97  A: IF filer(X) AND income =< 20000 THEN credit(X, C), C is income * 0.10
      B: IF files(X) AND taxable income is not over $20,000 THEN credit is 10% of that income
      -> the same rule; only wording and notation differ.
  70  A: IF married(X) AND resident(X) AND lived_together(X, Y, 6 months or more) THEN joint_status(X)
      B: IF married(X) AND lived_together(X, Y, 6 months or more) THEN joint_status(X)
      -> same conclusion; one mandatory condition (residency) is missing.
  45  A: IF income =< 20000 THEN rate is 10%
      B: IF income > 20000 AND income =< 50000 THEN rate is 12%
      -> same shape, but disjoint ranges and a different rate: a different bracket.
   5  A: IF eligible(X) THEN deduction_allowed(X)
      B: IF eligible(X) THEN deduction_disallowed(X)
      -> contradictory legal effect."""

_RULE_OUTPUT = """\
OUTPUT: reply with ONE JSON object and nothing else, with the keys in exactly this order:
{"matches": "<at most 35 words: what the two rules share>", "differences": "<at most 35 words: the material differences, or 'none'>", "score": <integer from 0 to 100>}"""

# ----- span-only prompt ------------------------------------------------------
_SPAN_TASK = """\
You will compare two EXCERPTS OF STATUTORY TEXT. Each excerpt was quoted by a different rule extractor as the passage that supports one of its rules. You see only the excerpts, not the rules.

Judge how much the two excerpts express the SAME statutory content: the same legal provision, the same requirement, the same numbers and legal terms. Do not judge wording similarity: a paraphrase of the same passage is the same content. Passages that sit next to each other but state different requirements are NOT the same content.

Consider: (1) is it the same passage? (2) overlap: does one excerpt contain the other, or do they share only part? (3) coverage: what does each contain that the other lacks (extra clauses, amounts, conditions, headings, citations)? (4) do the numbers and the operative legal terms agree?"""

_SPAN_SCALE = """\
SCORE SCALE
  100     The same passage, or an equivalent paraphrase; only trivial boundary differences (a leading heading, list marker, citation or punctuation).
  90-99   The same passage; one adds or omits only an incidental phrase.
  70-89   The same operative content; one omits or adds a minor clause or detail.
  50-69   One excerpt is a substantial part of the other, or they overlap on about half of their content.
  25-49   They overlap in only a small part, or concern the same provision but different requirements.
  1-24    Different passages that share only vocabulary or the general topic.
  0       Unrelated, or an excerpt is empty or missing.
A short excerpt that is entirely contained in a long one is a partial match: the more of the long excerpt's content it leaves out, the lower the score. Never reward length."""

_SPAN_EXAMPLES = """\
CALIBRATION EXAMPLES (invented; they only illustrate the scale)
  98  A: "(a) a credit of 10 percent of taxable income not over $20,000;"
      B: "a credit of 10% of the taxable income if it is not over $20,000"   -> the same passage, reworded.
  60  A: "a credit of 10 percent of taxable income if the taxable income is not over $20,000, plus $500 for each qualifying child"
      B: "the taxable income is not over $20,000"   -> B is one condition fragment of A.
  20  A: "a credit of 10 percent of taxable income not over $20,000"
      B: "the credit shall not exceed $2,000 in any taxable year"   -> different requirements of the same section.
   0  A: "a credit of 10 percent of taxable income not over $20,000"
      B: "the term 'child' means an individual who has not attained age 19"   -> unrelated."""

_SPAN_OUTPUT = """\
OUTPUT: reply with ONE JSON object and nothing else, with the keys in exactly this order:
{"matches": "<at most 30 words: the content the two excerpts share>", "differences": "<at most 30 words: content only one of them has, or 'none'>", "score": <integer from 0 to 100>}"""

# ----- combined (rule + span) prompt ----------------------------------------
_COMBINED_TASK_V2 = """\
You will compare two complete RULE RECORDS. A record has two parts: a RULE (a logical IF-THEN rule) and the SPAN (the excerpt of statutory text that the rule's author cites as the passage the rule comes from).

Judge how closely the two records match AS A WHOLE: do they state the same legal rule AND are they grounded in the same statutory passage?
  - Assess the rules with the RULE SCALE and the eight-point method below (meaning, conclusion, conditions, logic, numbers, predicates, variables, granularity).
  - Assess the spans with the SPAN SCALE: do they cover the same statutory content, and is each span really the passage its rule derives from?
  - A high score needs BOTH parts to match. If either the rule or the span shows a material mismatch the overall score must drop clearly: an equivalent rule citing a different passage is not an equivalent record, and neither is the same passage with a different rule.
  - Do not average mechanically; judge the two records as a whole."""

_COMBINED_STEPS_V2 = """\
HOW TO SCORE THE WHOLE RECORD (work in this order)
  Step 1. Compare the two RULES with the RULE SCALE and the eight points, and classify them:
          equivalent (90-100) | minor_difference (75-89) | material_difference (50-74) | different_effect (25-49) | unrelated (0-24, includes contradictory rules)
  Step 2. Compare the two SPANS with the SPAN SCALE and classify them:
          same_passage (90-100) | minor_difference (70-89) | partial_overlap (50-69) | different_requirement (25-49) | unrelated (0-24)
  Step 3. Give the combined score. A record is only as close as its WEAKER part: an identical span never rescues a rule that differs, and an equivalent rule never rescues a span that quotes a different passage.

COMBINED CEILINGS (apply every one that holds; they only cap the score, they never raise it)
  - rules unrelated, or spans unrelated: 24 or less.
  - rules with a different effect, or spans that state different requirements: 40 or less.
  - rules with a material difference, or spans that only partly overlap: 74 or less.
  - rules or spans with a minor difference: 89 or less.
  - 90 or more is allowed only when the rules are equivalent AND the spans are the same passage.
  - Never reward length, detail or legal-sounding wording, and never assume content that is not written."""

_COMBINED_EXAMPLES_V2 = """\
CALIBRATION EXAMPLES (invented; they only illustrate the scale)
  96  rules equivalent, spans the same passage (reworded)                              -> an equivalent record.
  82  rules equivalent, spans the same passage but one omits a minor clause            -> minor difference in the grounding.
  65  rules with a material difference (a mandatory condition missing), same passage   -> same source, weaker rule.
  35  rules equivalent, but the spans quote different paragraphs stating different requirements -> same rule, different grounding.
  35  spans quote the same passage, but one rule has a different conclusion or a different decisive threshold -> same source, different rule.
   8  different provisions with contradictory effects and unrelated passages."""

_COMBINED_OUTPUT_V2 = """\
OUTPUT: reply with ONE JSON object and nothing else, with the keys in exactly this order (decide the two classes BEFORE the score):
{"rule_assessment": "<at most 30 words on how the two rules compare>", "rule_match": "<equivalent | minor_difference | material_difference | different_effect | unrelated>", "span_assessment": "<at most 30 words on how the two spans compare>", "span_match": "<same_passage | minor_difference | partial_overlap | different_requirement | unrelated>", "score": <integer from 0 to 100>}"""

# ---- combined prompt, version 1 (the original wording) -------------------------------------
_COMBINED_TASK_V1 = """\
You will compare two complete RULE RECORDS. A record has two parts: a RULE (a logical IF-THEN rule) and the SPAN (the excerpt of statutory text that the rule's author cites as the passage the rule comes from).

Judge how closely the two records match AS A WHOLE: do they state the same legal rule AND are they grounded in the same statutory passage?
  - Assess the rules with the eight-point method below (meaning, conclusion, conditions, logic, numbers, predicates, variables, granularity).
  - Assess the spans: do they cover the same statutory content, and is each span really the passage its rule derives from?
  - A high score needs BOTH parts to match. If either the rule or the span shows a material mismatch the overall score must drop clearly: an equivalent rule citing a different passage is not an equivalent record, and neither is the same passage with a different rule.
  - Do not average mechanically; judge the two records as a whole."""

_COMBINED_EXAMPLES_V1 = """\
CALIBRATION EXAMPLES (invented; they only illustrate the scale)
  96  equivalent rules, and spans that quote the same passage (reworded) -> an equivalent record.
  55  equivalent rules, but the spans quote different paragraphs of the section -> same rule, different grounding.
  40  spans quote the same passage, but one rule has a different conclusion or a different decisive threshold -> same source, different rule.
   8  different provisions with contradictory effects and unrelated passages."""

_COMBINED_OUTPUT_V1 = """\
OUTPUT: reply with ONE JSON object and nothing else, with the keys in exactly this order:
{"rule_assessment": "<at most 30 words on how the two rules compare>", "span_assessment": "<at most 30 words on how the two spans compare>", "score": <integer from 0 to 100>}"""

RETRY_SUFFIX = ("\n\nYour previous reply could not be used. Reply with ONLY the JSON object described under OUTPUT; "
                "\"score\" must be a whole number from 0 to 100 (not a fraction between 0 and 1).")


def _statute_block(statute_text: str) -> str:
    return ("STATUTORY PROVISION (shared context for both items; use it only to understand legal terms and abbreviations. "
            "Do NOT score how close either item is to the statute; score how close the two items are to each other.)\n"
            "<<<\n" + (statute_text or "(not available)").strip() + "\n>>>")


def render_rule(rule: dict) -> str:
    """Neutral text of a rule (conditions, conclusion, constants). No span, no source info."""
    lines = []
    if rule["conditions"]:
        lines.append("CONDITIONS (all must hold):")
        lines += [f"  {i}. {c}" for i, c in enumerate(rule["conditions"], 1)]
    else:
        lines.append("CONDITIONS: none (the conclusion holds unconditionally)")
    lines.append(f"CONCLUSION: {rule['conclusion']}")
    consts = rule["constants"]
    lines.append("CONSTANTS: " + ("; ".join(f"{k} = {v}" for k, v in consts.items()) if consts else "none"))
    return "\n".join(lines)


def _notes_block(glossary: list[str]) -> str:
    if not glossary:
        return ""
    return ("\nNOTES BY THE AUTHOR OF RULE B ON ITS PREDICATES (hints only; they may be imprecise)\n"
            + "\n".join(f"  {g}" for g in glossary) + "\n")


def build_rule_prompt(statute: str, a: dict, b: dict, glossary_b: list[str]) -> str:
    """Rule-only prompt. Contains NO span text."""
    return "\n\n".join([
        _ROLE, _RULE_SCALE, _RULE_CRITERIA, _NOTATION, _RULE_EXAMPLES, _RULE_OUTPUT,
        _statute_block(statute),
        "Now compare these two rules.\n\nRULE A\n" + render_rule(a) + "\n\nRULE B\n" + render_rule(b) + "\n" + _notes_block(glossary_b),
        "Reply with the JSON object now.",
    ])


def build_span_prompt(span_a: str, span_b: str) -> str:
    """Span-only prompt. Contains NO rule text and no statute."""
    return "\n\n".join([
        _ROLE, _SPAN_TASK, _SPAN_SCALE, _SPAN_EXAMPLES, _SPAN_OUTPUT,
        "Now compare these two excerpts.\n\nEXCERPT A\n\"\"\"\n" + (span_a or "(empty)") + "\n\"\"\"\n\nEXCERPT B\n\"\"\"\n" + (span_b or "(empty)") + "\n\"\"\"",
        "Reply with the JSON object now.",
    ])


def set_combined_prompt(version: str) -> None:
    """Choose the wording of the COMBINED prompt (rule and span prompts do not depend on it)."""
    global COMBINED_PROMPT_VERSION
    if version not in ("combined-v1", "combined-v2"):
        raise ValueError(f"unknown combined prompt version {version!r}")
    COMBINED_PROMPT_VERSION = version


def build_combined_prompt(statute: str, a: dict, b: dict, glossary_b: list[str]) -> str:
    """Rule + span prompt: both records in full."""
    if COMBINED_PROMPT_VERSION == "combined-v2":
        head = [_ROLE, _COMBINED_TASK_V2,
                _RULE_SCALE.replace("SCORE SCALE", "RULE SCALE (for the two rules)", 1),
                _RULE_CRITERIA,
                _SPAN_SCALE.replace("SCORE SCALE", "SPAN SCALE (for the two spans)", 1),
                _NOTATION, _COMBINED_STEPS_V2, _COMBINED_EXAMPLES_V2, _COMBINED_OUTPUT_V2]
    else:
        head = [_ROLE, _COMBINED_TASK_V1, _RULE_SCALE, _RULE_CRITERIA, _NOTATION, _COMBINED_EXAMPLES_V1, _COMBINED_OUTPUT_V1]
    return "\n\n".join(head + [
        _statute_block(statute),
        "Now compare these two records.\n\nRECORD A\nRULE:\n" + render_rule(a) + "\nSPAN:\n\"\"\"\n" + (a["span"] or "(empty)")
        + "\n\"\"\"\n\nRECORD B\nRULE:\n" + render_rule(b) + "\nSPAN:\n\"\"\"\n" + (b["span"] or "(empty)") + "\n\"\"\"\n" + _notes_block(glossary_b),
        "Reply with the JSON object now.",
    ])


# =============================================================================
# 2. LOADING
# =============================================================================
def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _norm(s) -> str:
    return " ".join(str(s or "").split())


def clean_rule(r: dict, where: str) -> dict:
    if "conditions" not in r and "conclusion" not in r:
        raise SystemExit(f"{where}: rule {r.get('rule_id')} has no 'conditions'/'conclusion'. This looks like the OLD "
                         f"Prolog-text gold format -- regenerate the gold with extract_sara_gold_rules_from_prolog.py.")
    conds = r.get("conditions") or []
    if isinstance(conds, str):
        conds = [conds]
    consts = r.get("constants") or {}
    return {
        "rule_id": str(r["rule_id"]),
        "conditions": [_norm(c) for c in conds if _norm(c)],
        "conclusion": _norm(r.get("conclusion")),
        "constants": {str(k): _norm(v) for k, v in consts.items()} if isinstance(consts, dict) else {},
        "span": _norm(r.get("supporting_span")),
    }


def load_units(directory: Path) -> dict:
    """{unit_id: {unit_id, unit_label, statute_text, rules[], predicates[]}} from <dir>/section_*.json (not sub-folders)."""
    units = {}
    for path in sorted(Path(directory).glob("section_*.json")):
        data = read_json(path)
        if isinstance(data, list):
            data = {"unit_id": path.stem, "rules": data}
        uid = data.get("unit_id") or path.stem
        units[uid] = {
            "unit_id": uid,
            "unit_label": data.get("unit_label", ""),
            "statute_text": data.get("statute_text", ""),
            "predicates": data.get("predicates") or [],
            "rules": [clean_rule(r, path.name) for r in data.get("rules", [])],
        }
    return units


def count_not_compared(gold_dir: Path) -> dict:
    out = {}
    for sub in ("section_level_dispatchers", "helper_predicates"):
        d = Path(gold_dir) / sub
        out[sub] = sum(len(read_json(p).get("rules", [])) for p in sorted(d.glob("*.json"))) if d.is_dir() else 0
    return out


def section_order(units_gold: dict, units_llm: dict, only: list[str] | None) -> list[str]:
    ids = set(units_gold) | set(units_llm)
    if only:
        missing = [s for s in only if s not in ids]
        if missing:
            raise SystemExit(f"Unknown section(s): {missing}")
        ids = set(only)
    if SECTIONS_FILE.exists():
        canon = {u["unit_id"]: i for i, u in enumerate(read_json(SECTIONS_FILE))}
        return sorted(ids, key=lambda s: (canon.get(s, 10 ** 6), s))
    return sorted(ids)


PRED_CALL = re.compile(r"\b([a-z][A-Za-z0-9_]*)\s*\(")


def llm_glossary(rule: dict, predicates: list) -> list[str]:
    """Definitions (written by the rule's author) of the predicates the LLM rule uses. No spans."""
    by_name = {p.get("predicate_name"): p for p in predicates if isinstance(p, dict)}
    seen, out = set(), []
    for m in PRED_CALL.finditer(" ".join(rule["conditions"] + [rule["conclusion"]])):
        name = m.group(1)
        p = by_name.get(name)
        if p and name not in seen:
            seen.add(name)
            args = ", ".join(str(a) for a in (p.get("arguments") or []))
            desc = _norm(p.get("description"))
            out.append(f"{name}({args})" + (f": {desc}" if desc else ""))
    return out


# =============================================================================
# 3. THE JUDGE: calling the LLM, parsing and validating replies, caching
# =============================================================================
def iter_json_objects(text: str):
    """Yield every top-level {...} in text that parses as a JSON object."""
    i = 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return
        depth, in_str, esc, end = 0, False, False, -1
        for j in range(i, len(text)):
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end < 0:
            return
        try:
            obj = json.loads(text[i:end + 1])
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            yield obj
        i = end + 1


def coerce_score(v) -> int:
    """A valid score is a number from 0 to 100. A fraction such as 0.85 is rejected (ambiguous scale)."""
    if isinstance(v, bool):
        raise ValueError("score is a boolean")
    if isinstance(v, str):
        try:
            v = float(v.strip().rstrip("%"))
        except ValueError:
            raise ValueError(f"score {v!r} is not a number")
    if not isinstance(v, (int, float)):
        raise ValueError(f"score has type {type(v).__name__}")
    x = float(v)
    if not 0 <= x <= 100:
        raise ValueError(f"score {x} is outside 0-100")
    if x != int(x):
        if 0 < x < 1:
            raise ValueError(f"score {x} looks like a 0-1 fraction")
        x = int(x + 0.5)
    return int(x)


REASON_KEYS = {"rule": ("matches", "differences"), "span": ("matches", "differences"),
               "combined": ("rule_assessment", "rule_match", "span_assessment", "span_match")}


def parse_judge_reply(raw: str, kind: str) -> dict:
    """-> {"score": int, "reason": {...}}.  Raises ValueError when no valid score can be read."""
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S | re.I).strip()
    text = re.sub(r"```(?:json)?", "", text)
    objs = [o for o in iter_json_objects(text) if "score" in o]
    if objs:
        obj = objs[-1]
        score = coerce_score(obj["score"])
        reason = {k: _norm(obj.get(k))[:400] for k in REASON_KEYS[kind] if obj.get(k) is not None}
        return {"score": score, "reason": reason}
    m = re.search(r'"?score"?\s*[:=]\s*"?(-?\d+(?:\.\d+)?)', text)      # truncated / malformed JSON
    if m:
        return {"score": coerce_score(float(m.group(1))), "reason": {}}
    raise ValueError("no JSON object with a 'score' in the reply")


class Judge:
    """Sends prompts to the LLM, validates the replies and caches them (JSONL, append-only)."""

    def __init__(self, call_llm, model: str, cache_path: Path, workers: int = 1,
                 max_attempts: int = MAX_ATTEMPTS, quiet: bool = False):
        self.call_llm, self.model = call_llm, model
        self.cache_path, self.workers, self.max_attempts, self.quiet = Path(cache_path), max(1, workers), max_attempts, quiet
        self.lock = threading.Lock()
        self.cache: dict[str, dict] = {}
        self.failures: dict[str, str] = {}
        self.calls_made = 0
        self.cache_hits = 0
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue          # a half-written last line from an interrupted run

    def key(self, kind: str, prompt: str) -> str:
        return hashlib.sha256(f"{PROMPT_VERSION}\n{self.model}\n{kind}\n{prompt}".encode("utf-8")).hexdigest()

    def _query(self, kind: str, prompt: str) -> dict:
        last = "no attempt made"
        for attempt in range(1, self.max_attempts + 1):
            try:
                raw = self.call_llm(prompt if attempt == 1 else prompt + RETRY_SUFFIX,
                                    temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
            except Exception as e:                       # network / server error
                last = f"LLM call failed: {type(e).__name__}: {e}"
                time.sleep(min(2 * attempt, 10))
                continue
            with self.lock:
                self.calls_made += 1
            try:
                return parse_judge_reply(raw, kind)
            except ValueError as e:
                last = f"unusable reply ({e}): {str(raw)[:160]!r}"
        raise RuntimeError(last)

    def _run(self, key: str, kind: str, prompt: str):
        try:
            res = self._query(kind, prompt)
        except RuntimeError as e:
            with self.lock:
                self.failures[key] = str(e)
            return key, None
        rec = {"key": key, "kind": kind, "score": res["score"], "reason": res["reason"],
               "model": self.model, "prompt_version": PROMPT_VERSION}
        with self.lock:
            self.cache[key] = rec
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return key, rec

    def evaluate(self, jobs: dict) -> dict:
        """jobs: {key: (kind, prompt)} -> {key: record or None}. Cached keys are not re-asked."""
        todo = [k for k in jobs if k not in self.cache]
        self.cache_hits += len(jobs) - len(todo)
        if todo:
            t0, done = time.time(), 0
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                futures = [pool.submit(self._run, k, jobs[k][0], jobs[k][1]) for k in todo]
                try:
                    for fut in as_completed(futures):
                        done += 1
                        if not self.quiet and (done % 25 == 0 or done == len(todo)):
                            el = time.time() - t0
                            eta = el / done * (len(todo) - done)
                            print(f"  LLM calls {done}/{len(todo)}  ({el / 60:.1f} min elapsed, ~{eta / 60:.1f} min left)", flush=True)
                except KeyboardInterrupt:
                    for f in futures:
                        f.cancel()
                    print("\nInterrupted. Replies received so far are cached; run again to continue.")
                    raise
        return {k: self.cache.get(k) for k in jobs}


# =============================================================================
# 4. PER-SECTION COMPARISON PIPELINE  (scores are never recomputed here)
# =============================================================================
def mean(xs: list) -> float | None:
    return round(sum(xs) / len(xs), 2) if xs else None


def public_rule(r: dict) -> dict:
    return {"conditions": r["conditions"], "conclusion": r["conclusion"], "constants": r["constants"]}


def section_data(sec: str, gold: dict, llm: dict) -> dict:
    g = gold.get(sec, {"rules": [], "unit_label": ""})
    l = llm.get(sec, {"rules": [], "unit_label": ""})
    return {"g": g, "l": l, "n": len(g["rules"]), "m": len(l["rules"]),
            "label": g.get("unit_label") or l.get("unit_label") or "",
            "statute": g.get("statute_text") or l.get("statute_text") or "",
            "gloss": [llm_glossary(lr, l.get("predicates", [])) for lr in l["rules"]]}


def pair_prompts(statute: str, gr: dict, lr: dict, glossary: list[str], kinds=("rule", "span", "combined")) -> dict:
    out = {}
    if "rule" in kinds:
        out["rule"] = build_rule_prompt(statute, gr, lr, glossary)
    if "span" in kinds:
        out["span"] = build_span_prompt(gr["span"], lr["span"])
    if "combined" in kinds:
        out["combined"] = build_combined_prompt(statute, gr, lr, glossary)
    return out


def collect_jobs(sections: list[str], gold: dict, llm: dict, keyfn, kinds=("rule", "span", "combined")) -> tuple[dict, dict]:
    """-> (jobs {key: (kind, prompt)}, pair_keys {(section, gi, li): {kind: key}}) for ALL n x m pairs.
    keyfn(kind, prompt) -> cache key (Judge.key)."""
    jobs, pair_keys = {}, {}
    for sec in sections:
        sd = section_data(sec, gold, llm)
        for li, lr in enumerate(sd["l"]["rules"]):
            for gi, gr in enumerate(sd["g"]["rules"]):
                ks = {}
                for kind, pr in pair_prompts(sd["statute"], gr, lr, sd["gloss"][li], kinds).items():
                    k = keyfn(kind, pr)
                    jobs[k] = (kind, pr)
                    ks[kind] = k
                pair_keys[(sec, gi, li)] = ks
    return jobs, pair_keys


def selected_record(sec, label, gr, lr, rule_s, span_s, comb_s, notes) -> dict:
    return {"section": sec, "unit_label": label,
            "gold_rule_id": gr["rule_id"], "llm_rule_id": lr["rule_id"],
            "gold_rule": public_rule(gr), "llm_rule": public_rule(lr),
            "gold_span": gr["span"], "llm_span": lr["span"],
            "rule_similarity": rule_s, "span_similarity": span_s, "combined_similarity": comb_s,
            "judge_notes": notes}


def explanation_text(sec, gr, lr, rule_s, span_s, comb_s, notes) -> str:
    """One readable explanation assembled from the judge's own comments (no scoring here)."""
    r, sp, c = notes.get("rule", {}), notes.get("span", {}), notes.get("combined", {})
    parts = [f"Selected because it has the highest combined similarity ({comb_s}) of all pairs in {sec}.",
             f"Rule similarity {rule_s}: matches - {r.get('matches', 'n/a')} | differences - {r.get('differences', 'n/a')}",
             f"Span similarity {span_s}: matches - {sp.get('matches', 'n/a')} | differences - {sp.get('differences', 'n/a')}",
             f"Combined similarity {comb_s}: rules - {c.get('rule_assessment', 'n/a')} [{c.get('rule_match', 'n/a')}] | "
             f"spans - {c.get('span_assessment', 'n/a')} [{c.get('span_match', 'n/a')}]"]
    return "\n".join(parts)


def section_levels(comb_sec: list[list]) -> list[list[tuple[int, int]]]:
    """ALL pairs of one section grouped by combined score, highest first (file order inside a level)."""
    by: dict[int, list] = {}
    for gi, row in enumerate(comb_sec):
        for li, v in enumerate(row):
            if v is not None:
                by.setdefault(v, []).append((gi, li))
    return [by[v] for v in sorted(by, reverse=True)]


def run_best_per_section(gold: dict, llm: dict, sections: list[str], judge: Judge) -> dict:
    """For every section: the single (gold rule, LLM rule) pair with the highest combined similarity.

    Stage 1 asks the judge for the combined score of every pair of the section.
    Stage 2 asks for the rule-only and span-only score of the pair(s) at the top combined level
    (several pairs can share the top score; they are separated by rule similarity, then span
    similarity, then file order).  If a reply is missing, the next-highest combined level is used."""
    sd = {sec: section_data(sec, gold, llm) for sec in sections}
    jobs1, ck = collect_jobs(sections, gold, llm, judge.key, kinds=("combined",))
    res1 = judge.evaluate(jobs1)
    comb = {sec: [[None] * sd[sec]["m"] for _ in range(sd[sec]["n"])] for sec in sections}
    crec, incomplete = {}, []
    for (sec, gi, li), ks in ck.items():
        rec = res1.get(ks["combined"])
        if rec:
            comb[sec][gi][li] = rec["score"]
            crec[(sec, gi, li)] = rec
        else:
            incomplete.append({"section": sec, "gold_rule_id": sd[sec]["g"]["rules"][gi]["rule_id"],
                               "llm_rule_id": sd[sec]["l"]["rules"][li]["rule_id"], "missing": ["combined"]})
    live = [sec for sec in sections if sd[sec]["n"] and sd[sec]["m"]]
    levels = {sec: section_levels(comb[sec]) for sec in live}
    nxt = {sec: 0 for sec in live}
    chosen: dict[str, tuple] = {}
    jobs_total = len(jobs1)
    while True:
        round_jobs, round_keys, active = {}, {}, []
        for sec in live:
            if sec in chosen or nxt[sec] >= len(levels[sec]):
                continue
            active.append(sec)
            s = sd[sec]
            for gi, li in levels[sec][nxt[sec]]:
                ks = {}
                for kind, pr in pair_prompts(s["statute"], s["g"]["rules"][gi], s["l"]["rules"][li], s["gloss"][li], ("rule", "span")).items():
                    k = judge.key(kind, pr)
                    round_jobs[k] = (kind, pr)
                    ks[kind] = k
                round_keys[(sec, gi, li)] = ks
        if not active:
            break
        jobs_total += len(round_jobs)
        res = judge.evaluate(round_jobs)
        for sec in active:
            best = None
            for gi, li in levels[sec][nxt[sec]]:
                r, sp_ = res.get(round_keys[(sec, gi, li)]["rule"]), res.get(round_keys[(sec, gi, li)]["span"])
                if r and sp_:
                    cand = (comb[sec][gi][li], r["score"], sp_["score"], -gi, -li)   # combined, then rule, then span, then file order
                    if best is None or cand > best[0]:
                        best = (cand, gi, li, r, sp_)
                else:
                    incomplete.append({"section": sec, "gold_rule_id": sd[sec]["g"]["rules"][gi]["rule_id"],
                                       "llm_rule_id": sd[sec]["l"]["rules"][li]["rule_id"],
                                       "missing": [k for k, v in (("rule", r), ("span", sp_)) if not v]})
            if best:
                chosen[sec] = best
            else:
                nxt[sec] += 1

    selected, per_section, no_pair = [], [], []
    for sec in sections:
        s = sd[sec]
        if sec not in chosen:
            no_pair.append({"section": sec, "gold_rules": s["n"], "llm_rules": s["m"],
                            "reason": "no rules on one side" if not (s["n"] and s["m"]) else "no complete judgement"})
            per_section.append({"section": sec, "unit_label": s["label"], "gold_rules": s["n"], "llm_rules": s["m"],
                                "pairs_compared": s["n"] * s["m"], "selected": False})
            continue
        (c, r, sp_, _, _), gi, li, rrec, srec = chosen[sec]
        notes = {"rule": rrec["reason"], "span": srec["reason"], "combined": crec[(sec, gi, li)]["reason"]}
        rec = selected_record(sec, s["label"], s["g"]["rules"][gi], s["l"]["rules"][li], r, sp_, c, notes)
        rec["pairs_compared_in_section"] = s["n"] * s["m"]
        rec["explanation"] = explanation_text(sec, s["g"]["rules"][gi], s["l"]["rules"][li], r, sp_, c, notes)
        selected.append(rec)
        per_section.append({"section": sec, "unit_label": s["label"], "gold_rules": s["n"], "llm_rules": s["m"],
                            "pairs_compared": s["n"] * s["m"], "selected": True,
                            "gold_rule_id": rec["gold_rule_id"], "llm_rule_id": rec["llm_rule_id"],
                            "rule_similarity": r, "span_similarity": sp_, "combined_similarity": c})
    summary = {
        "selection_mode": SELECTION_MODE,
        "sections_compared": len(sections),
        "sections_with_a_selected_pair": len(selected),
        "sections_without_a_pair": no_pair,
        "total_gold_rules": sum(sd[x]["n"] for x in sections), "total_llm_rules": sum(sd[x]["m"] for x in sections),
        "pairs_evaluated": sum(sd[x]["n"] * sd[x]["m"] for x in sections),
        "mean_rule_similarity": mean([p["rule_similarity"] for p in selected]),
        "mean_span_similarity": mean([p["span_similarity"] for p in selected]),
        "mean_combined_similarity": mean([p["combined_similarity"] for p in selected]),
        "mean_basis": "mean over the selected pairs only: one pair per section, the one with the highest combined similarity",
        "per_section": per_section,
    }
    summary["average_rule_similarity"] = summary["mean_rule_similarity"]
    summary["average_span_similarity"] = summary["mean_span_similarity"]
    summary["average_combined_similarity"] = summary["mean_combined_similarity"]
    return {"summary": summary, "selected_pairs": selected, "incomplete_pairs": incomplete, "jobs_total": jobs_total}


def plan_best_per_section(gold: dict, llm: dict, sections: list[str], judge: Judge) -> dict:
    """What a run still has to ask the LLM (reads the cache only, never calls the LLM)."""
    jobs1, ck = collect_jobs(sections, gold, llm, judge.key, kinds=("combined",))
    plan = {"stage1_total": len(jobs1), "stage1_todo": sum(1 for k in jobs1 if k not in judge.cache)}
    if plan["stage1_todo"] == 0:
        need, total = set(), set()
        for sec in sections:
            sd = section_data(sec, gold, llm)
            if not (sd["n"] and sd["m"]):
                continue
            comb = [[judge.cache[ck[(sec, gi, li)]["combined"]]["score"] for li in range(sd["m"])] for gi in range(sd["n"])]
            lv = section_levels(comb)
            for gi, li in (lv[0] if lv else []):
                for kind, pr in pair_prompts(sd["statute"], sd["g"]["rules"][gi], sd["l"]["rules"][li], sd["gloss"][li], ("rule", "span")).items():
                    key = judge.key(kind, pr)
                    total.add(key)
                    if key not in judge.cache:
                        need.add(key)
        plan.update({"stage2_total": len(total), "stage2_todo": len(need)})
    return plan


# =============================================================================
# 5. OUTPUT
# =============================================================================
def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=2, ensure_ascii=False))


def backup_if_foreign(path: Path, new_mode: str | None = None) -> None:
    """Keep an older report (other schema, other selection mode, or other combined-prompt version) instead of overwriting it."""
    if not path.exists():
        return
    tag = None
    try:
        old = read_json(path)
        if old.get("schema_version") == SCHEMA_VERSION:
            md = old.get("metadata") or {}
            mode, cpv = md.get("selection_mode"), md.get("combined_prompt_version", "combined-v1")
            if mode is None or (mode == new_mode and cpv == COMBINED_PROMPT_VERSION):
                return
            tag = f"{mode}.{cpv}"
    except Exception:
        pass
    bak = path.with_name(f"{path.stem}.{tag}{path.suffix}.bak") if tag else path.with_suffix(path.suffix + ".bak")
    if bak.exists():
        bak = bak.with_name(bak.name + datetime.now().strftime(".%Y%m%d-%H%M%S"))
    path.replace(bak)
    print(f"Existing {path.name} kept as {bak.name}")


def _short(rule_id) -> str:
    m = re.search(r"(\d+)$", rule_id or "")
    return m.group(1) if m else "-"


def print_summary(res: dict) -> None:
    s = res["summary"]
    print("\n" + "=" * 100)
    print(f"{'section':18s} {'gold':>5s} {'llm':>5s} {'pairs':>6s}  {'gold rule':>10s} {'llm rule':>9s}  {'rule':>6s} {'span':>6s} {'comb':>6s}")
    for r in s["per_section"]:
        if r["selected"]:
            print(f"{r['section']:18s} {r['gold_rules']:5d} {r['llm_rules']:5d} {r['pairs_compared']:6d}  {_short(r['gold_rule_id']):>10s} {_short(r['llm_rule_id']):>9s}  "
                  f"{r['rule_similarity']:6d} {r['span_similarity']:6d} {r['combined_similarity']:6d}")
        else:
            print(f"{r['section']:18s} {r['gold_rules']:5d} {r['llm_rules']:5d} {r['pairs_compared']:6d}  {'(no pair)':>10s}")
    print("-" * 100)
    print(f"Sections compared                  : {s['sections_compared']}   (with a selected pair: {s['sections_with_a_selected_pair']})")
    print(f"Pairs scored (all n x m, combined) : {s['pairs_evaluated']}")
    print(f"MEAN rule similarity               : {s['mean_rule_similarity']}")
    print(f"MEAN span similarity               : {s['mean_span_similarity']}")
    print(f"MEAN combined similarity           : {s['mean_combined_similarity']}   (over the {s['sections_with_a_selected_pair']} selected pairs, one per section)")
    print("=" * 100)


# =============================================================================
# 6. SELF-TESTS (no LLM needed: a scripted fake judge replaces the model)
# =============================================================================
def run_self_tests() -> int:
    failures = []

    def check(name, cond):
        print(("  ok    " if cond else "  FAIL  ") + name)
        if not cond:
            failures.append(name)

    # -- score parsing: scores are taken as the judge wrote them, never recomputed
    check("coerce_score accepts 0 and 100", coerce_score(0) == 0 and coerce_score(100) == 100)
    check("coerce_score accepts '85'", coerce_score("85") == 85)
    for bad in (0.85, 101, -3, True, "abc"):
        try:
            coerce_score(bad)
            check(f"coerce_score rejects {bad!r}", False)
        except ValueError:
            check(f"coerce_score rejects {bad!r}", True)
    p = parse_judge_reply('<think>x</think>```json\n{"matches": "m", "differences": "d", "score": 72}\n```', "rule")
    check("parse_judge_reply reads fenced JSON", p["score"] == 72 and p["reason"]["matches"] == "m")
    check("parse_judge_reply reads combined keys",
          parse_judge_reply('{"rule_assessment": "r", "span_assessment": "s", "score": 41}', "combined")["reason"]["span_assessment"] == "s")

    check("parse_judge_reply keeps the combined prompt's rule_match / span_match classes",
          parse_judge_reply('{"rule_assessment": "r", "rule_match": "equivalent", "span_assessment": "s", "span_match": "partial_overlap", "score": 70}',
                            "combined")["reason"].get("span_match") == "partial_overlap")
    pl = build_ollama_payload("some-model", "hi", 0.0, 450, 7)
    check("judge request carries model, seed 7, temperature 0 and the 8192 context",
          pl["model"] == "some-model" and pl["options"]["seed"] == 7 and pl["options"]["temperature"] == 0.0 and pl["options"]["num_ctx"] == 8192)

    # -- prompt isolation: the rule prompt never shows a span, the span prompt never shows a rule
    def mk(rid, concl, span):
        return clean_rule({"rule_id": rid, "conditions": [f"cond_{rid}(X)"], "conclusion": concl, "constants": {}, "supporting_span": span}, "test")
    ga, la = mk("G1", "concl_G1(X)", "span_G1 text"), mk("L1", "concl_L1(X)", "span_L1 text")
    rp, sp_, cp = build_rule_prompt("statute", ga, la, []), build_span_prompt(ga["span"], la["span"]), build_combined_prompt("statute", ga, la, [])
    check("rule prompt contains no span text", "span_G1" not in rp and "span_L1" not in rp)
    check("span prompt contains no rule text", "concl_G1" not in sp_ and "cond_G1" not in sp_ and "concl_L1" not in sp_)
    check("combined prompt contains rule and span of both records", all(t in cp for t in ("concl_G1", "span_G1", "concl_L1", "span_L1")))
    check("prompts never reveal which side is gold or LLM", all("gold" not in x.lower().split("now compare")[-1] for x in (rp, sp_, cp)))

    # -- selection: ONE pair per section, highest combined similarity; ties -> rule, then span
    gold = {"s1": {"unit_id": "s1", "unit_label": "s1", "statute_text": "", "predicates": [], "rules": [mk("G1", "cG1", "span_G1"), mk("G2", "cG2", "span_G2")]},
            "s2": {"unit_id": "s2", "unit_label": "s2", "statute_text": "", "predicates": [], "rules": [mk("H1", "cH1", "span_H1")]},
            "s3": {"unit_id": "s3", "unit_label": "s3", "statute_text": "", "predicates": [], "rules": [mk("K1", "cK1", "span_K1")]}}
    llm = {"s1": {"unit_id": "s1", "unit_label": "s1", "statute_text": "", "predicates": [], "rules": [mk("L1", "cL1", "span_L1"), mk("L2", "cL2", "span_L2")]},
           "s3": {"unit_id": "s3", "unit_label": "s3", "statute_text": "", "predicates": [], "rules": [mk("M1", "cM1", "span_M1")]}}
    COMB = {("cG1", "cL1"): 60, ("cG1", "cL2"): 80, ("cG2", "cL1"): 80, ("cG2", "cL2"): 30, ("cK1", "cM1"): 55}
    RULE = {("cG1", "cL2"): 50, ("cG2", "cL1"): 70, ("cK1", "cM1"): 20}
    SPAN = {("span_G1", "span_L2"): 90, ("span_G2", "span_L1"): 10, ("span_K1", "span_M1"): 99}
    asked = []

    def fake(prompt, temperature=0.0, max_tokens=0):
        tail = prompt.split("Now compare")[-1]
        asked.append(tail[:40])
        if "EXCERPT A" in tail:
            a, b = re.findall(r"span_\w+", tail)[:2]
            return json.dumps({"matches": "m", "differences": "d", "score": SPAN[(a, b)]})
        a, b = re.findall(r"CONCLUSION: (\w+)", tail)[:2]
        if "RECORD A" in tail:
            return json.dumps({"rule_assessment": "r", "span_assessment": "s", "score": COMB[(a, b)]})
        return json.dumps({"matches": "m", "differences": "d", "score": RULE[(a, b)]})

    with tempfile.TemporaryDirectory() as tmp:
        judge = Judge(fake, "fake-model", Path(tmp) / "cache.jsonl", quiet=True)
        res = run_best_per_section(gold, llm, ["s1", "s2", "s3"], judge)
        sel = {p["section"]: p for p in res["selected_pairs"]}
        check("one selected pair per section that has rules on both sides", set(sel) == {"s1", "s3"} and len(res["selected_pairs"]) == 2)
        check("highest combined wins; the 80/80 tie is decided by rule similarity (G2,L1)",
              sel["s1"]["gold_rule_id"] == "G2" and sel["s1"]["llm_rule_id"] == "L1" and sel["s1"]["combined_similarity"] == 80)
        check("scores of the selected pair are the judge's own numbers",
              (sel["s1"]["rule_similarity"], sel["s1"]["span_similarity"]) == (70, 10))
        check("section without an LLM counterpart is reported, not silently dropped",
              [x["section"] for x in res["summary"]["sections_without_a_pair"]] == ["s2"])
        check("all n x m pairs of a section were judged (s1: 4 pairs, s3: 1 pair)", res["summary"]["pairs_evaluated"] == 5)
        check("every selected pair carries both IDs, both rules, both spans and an explanation",
              all(p.get(k) for p in res["selected_pairs"] for k in ("gold_rule_id", "llm_rule_id", "gold_rule", "llm_rule", "gold_span", "llm_span", "explanation")))
        sm = res["summary"]
        check("means are plain means of the selected pairs' scores",
              (sm["mean_combined_similarity"], sm["mean_rule_similarity"], sm["mean_span_similarity"]) == (67.5, 45.0, 54.5))
        n_first = len(asked)
        run_best_per_section(gold, llm, ["s1", "s2", "s3"], judge)
        check("a repeated run is served entirely from the cache (no new LLM calls)", len(asked) == n_first)
    # -- an older report is kept, never overwritten
    with tempfile.TemporaryDirectory() as tmp:
        rp_ = Path(tmp) / "report.json"
        other = "combined-v2" if COMBINED_PROMPT_VERSION == "combined-v1" else "combined-v1"
        write_json(rp_, {"schema_version": SCHEMA_VERSION, "metadata": {"selection_mode": "per-section", "combined_prompt_version": other}})
        backup_if_foreign(rp_, "per-section")
        check("a report made with another combined prompt is moved to a .bak file", not rp_.exists() and any(Path(tmp).glob(f"report.per-section.{other}.json.bak")))
        write_json(rp_, {"schema_version": SCHEMA_VERSION, "metadata": {"selection_mode": "per-section", "combined_prompt_version": COMBINED_PROMPT_VERSION}})
        backup_if_foreign(rp_, "per-section")
        check("a report from the same mode and prompt version is simply overwritten later", rp_.exists())
    # -- combined prompt versions: v1 (default) and v2 differ; the rule and span prompts do not depend on the choice
    set_combined_prompt("combined-v2")
    cp2, rp2, sp2 = build_combined_prompt("statute", ga, la, []), build_rule_prompt("statute", ga, la, []), build_span_prompt(ga["span"], la["span"])
    set_combined_prompt("combined-v1")
    cp1 = build_combined_prompt("statute", ga, la, [])
    check("v1 combined prompt has no ceilings/class keys; v2 has them", "COMBINED CEILINGS" not in cp1 and "span_match" not in cp1
          and "COMBINED CEILINGS" in cp2 and "span_match" in cp2 and cp1 != cp2)
    check("rule and span prompts are identical under v1 and v2 (their cached replies stay valid)", rp2 == rp and sp2 == sp_)
    try:
        set_combined_prompt("combined-v9")
        check("unknown combined prompt version is rejected", False)
    except ValueError:
        check("unknown combined prompt version is rejected", True)
    check("default combined prompt on the command line is v1", parse_args([]).combined_prompt == "v1")
    print("\nAll self-tests passed." if not failures else f"\n{len(failures)} self-test(s) FAILED.")
    return 1 if failures else 0


# =============================================================================
# 7. CLI
# =============================================================================
def build_ollama_payload(model: str, prompt: str, temperature: float, max_tokens: int, seed: int) -> dict:
    """Request body for Ollama /api/generate.  The seed is set here and nowhere else:
    the rule generator keeps using llm_client.py, which is unchanged."""
    return {"model": model, "prompt": prompt, "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": JUDGE_CTX_TOKENS,
                        "top_p": 0.9, "seed": seed}}


def make_ollama_caller(host: str, model: str, seed: int):
    import requests
    url = f"{host}/api/generate"

    def call(prompt: str, temperature: float = TEMPERATURE, max_tokens: int = MAX_TOKENS) -> str:
        payload = build_ollama_payload(model, prompt, temperature, max_tokens, seed)
        last = None
        for attempt in range(1, 4):
            try:
                try:
                    r = requests.post(url, json={**payload, "format": "json"}, timeout=600)
                    r.raise_for_status()
                    out = r.json().get("response", "")
                    if out.strip() and not out.strip().startswith('{"error"'):
                        return out
                except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
                    raise
                except Exception:
                    pass                                   # fall back to a plain (non-JSON-mode) request
                r = requests.post(url, json=payload, timeout=600)
                r.raise_for_status()
                return r.json().get("response", "")
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                last = e
                if attempt < 3:
                    print(f"  Network error reaching {host} (attempt {attempt}/3): {type(e).__name__}. Waiting 5s...", flush=True)
                    time.sleep(5)
        raise last

    call.seed = seed
    return call


def load_llm(model: str | None = None, seed: int | None = None):
    """The judge's LLM.  Model: --judge-model, else JUDGE_MODEL, else OLLAMA_MODEL (the generator's model),
    else qwen3:8b.  Seed: --seed, else JUDGE_SEED, else 0.  Host: OLLAMA_HOST.  Read from .env / environment only."""
    import os
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT / ".env")
        load_dotenv()
    except ImportError:
        pass
    host = os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
    model = model or os.getenv("JUDGE_MODEL") or os.getenv("OLLAMA_MODEL") or DEFAULT_JUDGE_MODEL
    if seed is None:
        seed = int(os.getenv("JUDGE_SEED", DEFAULT_JUDGE_SEED))
    return make_ollama_caller(host, model, seed), model


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="LLM semantic comparison of gold rules vs LLM-generated rules "
                                             "(section-wise, all pairs scored, one best pair per section).")
    ap.add_argument("--gold-dir", type=Path, default=GOLD_DIR)
    ap.add_argument("--llm-dir", type=Path, default=LLM_DIR)
    ap.add_argument("--out", type=Path, default=None, help="the report (default reports/sara_gold_vs_llm_comparison.json)")
    ap.add_argument("--combined-prompt", choices=("v1", "v2"), default="v1",
                    help="wording of the COMBINED prompt. v1 (default) is the original; v2 asks for rule/span classes and caps the score by the weaker part, but qwen3:8b ignores the classes (scores saturate at 96) - try it only with a stronger judge. Rule and span prompts are not affected.")
    ap.add_argument("--cache", type=Path, default=CACHE_FILE,
                    help="judge replies are stored here so an interrupted or repeated run asks the LLM nothing twice")
    ap.add_argument("--sections", nargs="+", metavar="SECTION", help="only these sections (the summary then covers only them)")
    ap.add_argument("--workers", type=int, default=1, help="parallel LLM requests (default 1)")
    ap.add_argument("--judge-model", default=None, metavar="NAME",
                    help="Ollama model that judges (default: JUDGE_MODEL, else OLLAMA_MODEL, else qwen3:8b). Used by this script only; "
                         "the cache key contains the model, so a different model re-asks everything.")
    ap.add_argument("--seed", type=int, default=None,
                    help="Ollama sampling seed for the judge (default: JUDGE_SEED, else 0). Fresh calls only; cached replies are never re-asked.")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="if some LLM calls keep failing, still write the report; affected pairs are left out and listed")
    ap.add_argument("--dry-run", action="store_true", help="count sections / pairs / LLM calls still needed; do not call the LLM")
    ap.add_argument("--print-prompts", action="store_true", help="print the three prompts of the first pair; do not call the LLM")
    ap.add_argument("--self-test", action="store_true", help="run the built-in tests (no LLM needed)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    args = parse_args(argv)
    if args.self_test:
        return run_self_tests()
    set_combined_prompt("combined-" + args.combined_prompt)
    args.out = args.out or JSON_OUT

    gold, llm = load_units(args.gold_dir), load_units(args.llm_dir)
    sections = section_order(gold, llm, args.sections)
    if not sections:
        raise SystemExit(f"No section_*.json found in {args.gold_dir} / {args.llm_dir}")

    if args.print_prompts:
        for sec in sections:
            g, l = gold.get(sec), llm.get(sec)
            if g and l and g["rules"] and l["rules"]:
                gr, lr = g["rules"][0], l["rules"][0]
                gloss = llm_glossary(lr, l["predicates"])
                statute = g["statute_text"] or l["statute_text"]
                print(f"##### SECTION {sec}   gold {gr['rule_id']}  vs  llm {lr['rule_id']}\n")
                for name, p in (("RULE-ONLY PROMPT", build_rule_prompt(statute, gr, lr, gloss)),
                                ("SPAN-ONLY PROMPT", build_span_prompt(gr["span"], lr["span"])),
                                ("RULE + SPAN (COMBINED) PROMPT", build_combined_prompt(statute, gr, lr, gloss))):
                    print("=" * 100 + f"\n{name}\n" + "=" * 100 + "\n" + p + "\n")
                return 0
        raise SystemExit("No section with rules on both sides.")

    n_pairs = sum(len(gold.get(s, {"rules": []})["rules"]) * len(llm.get(s, {"rules": []})["rules"]) for s in sections)
    if args.dry_run:
        print(f"{'section':18s} {'gold n':>7s} {'llm m':>6s} {'pairs':>6s}")
        for sec in sections:
            n, m = len(gold.get(sec, {"rules": []})["rules"]), len(llm.get(sec, {"rules": []})["rules"])
            print(f"{sec:18s} {n:7d} {m:6d} {n * m:6d}")
        try:
            _, model = load_llm(args.judge_model, args.seed)
        except Exception:
            model = "(judge model unknown: could not load .env)"
        j = Judge(lambda *a, **k: "", model, args.cache, quiet=True)
        print(f"\nPairs (all n x m)                : {n_pairs}")
        plan = plan_best_per_section(gold, llm, sections, j)
        print(f"Stage 1 - combined score of every pair        : {plan['stage1_total']} calls, {plan['stage1_total'] - plan['stage1_todo']} already cached for model {model}, {plan['stage1_todo']} to make")
        if "stage2_todo" in plan:
            print(f"Stage 2 - rule + span of each section's best  : {plan['stage2_total']} calls, {plan['stage2_todo']} to make")
            print(f"\nLLM CALLS STILL TO MAKE: {plan['stage1_todo'] + plan['stage2_todo']}")
        else:
            print(f"Stage 2 - rule + span of each section's best  : about 2 per section = ~{2 * len(sections)} (a few more when scores tie)")
            print(f"\nLLM CALLS STILL TO MAKE: {plan['stage1_todo']} + about {2 * len(sections)}")
        print(f"Not compared (no LLM counterpart): {count_not_compared(args.gold_dir)}")
        return 0

    call_llm, model = load_llm(args.judge_model, args.seed)
    judge = Judge(call_llm, model, args.cache, workers=args.workers)
    print(f"Model: {model} | seed: {getattr(call_llm, 'seed', None)} | sections: {len(sections)} | pairs: {n_pairs} | workers: {args.workers}")
    plan = plan_best_per_section(gold, llm, sections, judge)
    print(f"Stage 1: combined score of every pair - {plan['stage1_total']} LLM calls ({plan['stage1_total'] - plan['stage1_todo']} cached, {plan['stage1_todo']} to make)")
    print("Stage 2: rule and span score of the best pair(s) only")
    try:
        res = run_best_per_section(gold, llm, sections, judge)
    except KeyboardInterrupt:
        return 130            # replies received so far are already cached; re-run to continue

    if judge.failures:
        print(f"\n{len(judge.failures)} LLM call(s) got no usable reply after {MAX_ATTEMPTS} attempts, e.g.:")
        for e in list(judge.failures.values())[:3]:
            print("   -", e[:200])
        print(f"{len(res['incomplete_pairs'])} pair(s) lack a score.")
        if not args.allow_incomplete:
            print("No report written. Run again to retry just those calls (everything else is cached), "
                  "or use --allow-incomplete to write the report without those pairs.")
            return 2

    meta = {"schema_version": SCHEMA_VERSION, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "judge_model": model, "judge_seed": getattr(call_llm, "seed", None), "prompt_version": PROMPT_VERSION,
            "combined_prompt_version": COMBINED_PROMPT_VERSION, "temperature": TEMPERATURE,
            "selection_mode": SELECTION_MODE,
            "gold_dir": str(args.gold_dir), "llm_dir": str(args.llm_dir), "sections": sections,
            "llm_calls_this_run": judge.calls_made, "cache_hits_this_run": judge.cache_hits,
            "selection": SELECTION_TEXT,
            "scores": "rule/span/combined similarity are integers 0-100 given directly by the judge model; none is computed by formula"}
    report = {"schema_version": SCHEMA_VERSION, "metadata": meta, "summary": res["summary"], "selected_pairs": res["selected_pairs"],
              "not_compared": {"note": "gold rules with no LLM counterpart section", **count_not_compared(args.gold_dir)},
              "incomplete_pairs": res["incomplete_pairs"]}
    backup_if_foreign(args.out, SELECTION_MODE)
    write_json(args.out, report)
    print_summary(res)
    print(f"LLM calls made this run: {judge.calls_made}   (served from the cache: {judge.cache_hits})")
    print(f"Saved: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())