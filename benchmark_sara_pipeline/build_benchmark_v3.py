from pathlib import Path
import argparse
import difflib
import json
import sys
import re
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
INPUT_EXCEL = BASE / "outputs" / "sara" / "final" / "sara_dataset.xlsx"
SECTIONS_JSON = BASE / "data" / "sara" / "sara_sections.json"

V3 = BASE / "benchmark_v3"
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
RAW_DIR = V3 / "raw_outputs"
OUT_DIR = V3 / "final_outputs"
REPORT_DIR = V3 / "reports"

for p in [
    RAW_DIR / "variables",
    RAW_DIR / "predicates",
    RAW_DIR / "rules",
    OUT_DIR / "units",
    REPORT_DIR,
]:
    p.mkdir(parents=True, exist_ok=True)

sys.path.append(str(BASE / "src"))

try:
    from llm_client import call_llm
except ImportError:
    try:
        from llm_client import generate as call_llm
    except ImportError:
        from llm_client import query_llm as call_llm

TEST_UNITS = None

TAUTOLOGY_ISSUE_TYPE = "tautology"
MAX_TAUTOLOGY_RETRY_ATTEMPTS = 3
MAX_RECONCILE_RETRY_ATTEMPTS = 3

def read_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")

def render_prompt(template: str, **kwargs) -> str:
    for key, value in kwargs.items():
        template = template.replace("{{" + key + "}}", str(value))
    return template

def extract_json(text: str):
    text = str(text).strip()
    text = text.replace("```json", "").replace("```", "").strip()

    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found")

    text = text[start:]

    try:
        return json.loads(text)
    except Exception:
        pass

    for end in range(len(text) - 1, 0, -1):
        if text[end] == "}":
            candidate = text[: end + 1]
            try:
                return json.loads(candidate)
            except Exception:
                continue

    repaired = text
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    def _escape_control_chars_in_strings(match):
        return match.group(0).replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
    repaired = re.sub(r'"(?:[^"\\]|\\.)*"', _escape_control_chars_in_strings, repaired)

    if repaired != text:
        try:
            return json.loads(repaired)
        except Exception:
            for end in range(len(repaired) - 1, 0, -1):
                if repaired[end] == "}":
                    candidate = repaired[: end + 1]
                    try:
                        return json.loads(candidate)
                    except Exception:
                        continue

    raise ValueError("Could not parse JSON")

CORE_REQUIRED_FIELDS = {
    "variables": {"variable_name", "description", "supporting_span"},
    "predicates": {"predicate_name", "predicate_type", "arguments"},
    "rules": {"rule_id", "conditions", "conclusion"},
}

# The fields each stage's prompt asks for -- and nothing else.
#   rules      : "explanation" is the model's own one-line restatement of the rule
#                (shown to the judge by compare_sara_gold_vs_llm_rules.py); rules have no "description".
#   predicates : "description" is what the predicate means; predicates have no "explanation".
#   variables  : "description" is what the variable means.
STAGE_SCHEMA = {
    "variables": ("variable_name", "description", "supporting_span"),
    "predicates": ("predicate_name", "predicate_type", "arguments", "description", "supporting_span", "constants"),
    "rules": ("rule_id", "conditions", "conclusion", "constants", "supporting_span", "explanation"),
}

# Defaults are PER STAGE.  (A single shared table used to give every rule an empty
# "description" and every predicate an empty "explanation" -- fields nobody asked for,
# nobody fills and nothing reads.)
FIELD_DEFAULTS = {
    "predicates": {"constants": {}, "supporting_span": "", "description": ""},
    "rules": {"constants": {}, "supporting_span": "", "explanation": ""},
}

# The model occasionally files the text under the OTHER stage's key (a rule's explanation
# under "description", a predicate's description under "explanation").  Move it to the
# right key before the stray one is dropped, so no model-written text is lost.
MISPLACED_TEXT_FIELD = {
    "rules": ("description", "explanation"),
    "predicates": ("explanation", "description"),
}

def _recover_missing_fields(stage: str, item: dict) -> dict:
    if stage not in ("rules", "predicates"):
        return item

    wrong, right = MISPLACED_TEXT_FIELD[stage]
    if not str(item.get(right) or "").strip() and isinstance(item.get(wrong), str) and item[wrong].strip():
        item[right] = item[wrong].strip()

    nested_source = item.get("constants")
    nested_source = nested_source if isinstance(nested_source, dict) else {}

    for field, default in FIELD_DEFAULTS[stage].items():
        if field in item:
            continue
        if field != "constants" and field in nested_source and nested_source[field]:
            item[field] = nested_source[field]
        else:
            item[field] = default

    return item

def _prune_to_schema(stage: str, item: dict) -> dict:
    """Keep only the fields the stage defines.  Drops stray keys the model sometimes
    adds -- but first rescues a MISSPELLED key ("support,span", "supporting_zpan"): its
    value is copied into the real field when that field is empty."""
    allowed = STAGE_SCHEMA.get(stage)
    if allowed is None:
        return item
    for key in [k for k in item if k not in allowed]:
        match = difflib.get_close_matches(key, allowed, n=1, cutoff=0.8)
        value = item[key]
        if match and value not in ("", None, [], {}) and item.get(match[0]) in ("", None, [], {}):
            item[match[0]] = value
    return {k: item[k] for k in allowed if k in item}

def validate_stage_json(stage: str, parsed: dict):
    if not isinstance(parsed, dict):
        raise ValueError(f"{stage}: output is not JSON object")

    if stage == "variables":
        key = "variables"
        required = CORE_REQUIRED_FIELDS["variables"]

    elif stage == "predicates":
        key = "predicates"
        required = CORE_REQUIRED_FIELDS["predicates"]

    elif stage == "rules":
        key = "rules"
        required = CORE_REQUIRED_FIELDS["rules"]

    else:
        return parsed

    items = parsed.get(key, [])

    if not isinstance(items, list):
        raise ValueError(f"{stage}: {key} is not a list")

    cleaned = []

    for item in items:
        if not isinstance(item, dict):
            continue

        item = _recover_missing_fields(stage, item)
        item = _prune_to_schema(stage, item)

        if not required.issubset(set(item.keys())):
            continue

        if stage == "predicates":
            if not isinstance(item.get("arguments"), list):
                continue

            if item.get("predicate_type") not in [
                "status",
                "relationship",
                "datatype",
                "definition",
                "cross_reference",
                "exception",
            ]:
                continue

        if stage == "rules":
            if not isinstance(item.get("conditions"), list):
                continue

            if not item.get("conclusion"):
                continue

            item["conditions"] = [str(c).strip() for c in item["conditions"] if str(c).strip()]
            item["conclusion"] = str(item["conclusion"]).strip()

            if not item["conditions"]:
                continue

            bad_text = json.dumps(item).lower()
            if "per_son" in bad_text or "undersigned by" in bad_text:
                continue

        cleaned.append(item)

    parsed[key] = cleaned
    return parsed

def save_raw(stage: str, name: str, raw: str):
    path = RAW_DIR / stage / f"{name}_{stage}_raw.txt"
    path.write_text(str(raw), encoding="utf-8")

def repair_json(stage: str, unit_id: str, raw: str):
    repair_prompt = f"""
Return ONLY valid JSON.
No markdown.
No explanation.
No comments.
No reasoning.

Repair the broken output into valid JSON for stage "{stage}".

For variables:
{{
  "unit_id": "{unit_id}",
  "variables": [
    {{
      "variable_name": "",
      "description": "",
      "supporting_span": ""
    }}
  ]
}}

For predicates:
{{
  "unit_id": "{unit_id}",
  "predicates": [
    {{
      "predicate_name": "",
      "predicate_type": "status|relationship|datatype|definition|cross_reference|exception",
      "arguments": [],
      "description": "",
      "supporting_span": "",
      "constants": {{}}
    }}
  ]
}}

For rules:
{{
  "unit_id": "{unit_id}",
  "rules": [
    {{
      "rule_id": "{unit_id}_rule_1",
      "conditions": [],
      "conclusion": "",
      "constants": {{}},
      "supporting_span": "",
      "explanation": ""
    }}
  ]
}}

Broken output:
{raw}
"""
    fixed = call_llm(repair_prompt)
    save_raw(stage, f"{unit_id}_repair", fixed)
    parsed = extract_json(fixed)
    return validate_stage_json(stage, parsed)

def call_stage(stage: str, unit_id: str, prompt: str, max_attempts: int = 2):
    last_error = None

    for attempt in range(1, max_attempts + 1):
        print(f"Calling LLM for {stage}... attempt {attempt}")
        raw = call_llm(prompt)
        save_raw(stage, f"{unit_id}_attempt{attempt}", raw)

        try:
            parsed = extract_json(raw)
            return validate_stage_json(stage, parsed)
        except Exception as e:
            last_error = e
            print(f"Parse/validation failed for {unit_id}/{stage}, trying repair...")
            try:
                return repair_json(stage, unit_id, raw)
            except Exception as repair_error:
                last_error = repair_error
                print(f"Repair failed for {unit_id}/{stage}: {repair_error}")

    raise ValueError(f"Failed {stage} for {unit_id}: {last_error}")

BUNDLING_NAME_MARKERS = ("_for_", "_exclude", "_except_", "_unless_", "_when_")

def predicate_looks_bundled(predicate_name: str) -> bool:
    name = str(predicate_name).lower()
    return any(marker in name for marker in BUNDLING_NAME_MARKERS)

def flag_weak_predicate_sets(unit_id: str, predicates: list) -> list:
    issues = []
    if not predicates:
        return issues

    trigger_types = {"status", "relationship"}
    outcome_types = {"definition", "datatype"}

    has_trigger_type = any(p.get("predicate_type") in trigger_types for p in predicates)
    has_outcome_type = any(p.get("predicate_type") in outcome_types for p in predicates)
    bundled_names = [p.get("predicate_name") for p in predicates if predicate_looks_bundled(p.get("predicate_name", ""))]

    if not has_trigger_type:
        issues.append({
            "unit_id": unit_id,
            "issue": "No status/relationship (trigger-shaped) predicate in the approved set",
            "issue_type": "no_trigger_predicate",
            "predicate_types_present": sorted({p.get("predicate_type") for p in predicates}),
        })

    if not has_outcome_type:
        issues.append({
            "unit_id": unit_id,
            "issue": "No definition/datatype (outcome-shaped) predicate in the approved set",
            "issue_type": "no_outcome_predicate",
            "predicate_types_present": sorted({p.get("predicate_type") for p in predicates}),
        })

    if bundled_names and len(bundled_names) == len(predicates):
        issues.append({
            "unit_id": unit_id,
            "issue": "Every approved predicate name appears to bundle a trigger and an outcome together",
            "issue_type": "all_predicates_bundled",
            "bundled_predicate_names": bundled_names,
        })

    return issues

ENUM_MARKER_PATTERN = re.compile(r'^\s*\((\d{1,2})\)')

def count_enumerated_provisions(statute_text: str) -> int:
    markers = set()
    for line in str(statute_text or "").split("\n"):
        m = ENUM_MARKER_PATTERN.match(line.strip())
        if m:
            markers.add(m.group(1))
    return len(markers)

def flag_possible_rule_undercount(unit_id: str, statute_text: str, rules: list) -> list:
    n_items = count_enumerated_provisions(statute_text)
    n_rules = len(rules)

    if n_items >= 2 and n_rules < n_items - 1:
        return [{
            "unit_id": unit_id,
            "issue": (
                f"Statute text has {n_items} distinct numbered provisions "
                f"but only {n_rules} rule(s) were shipped -- likely missing "
                "coverage of some provisions, not just a rewording choice."
            ),
            "issue_type": "possible_rule_undercount",
            "n_enumerated_provisions": n_items,
            "n_rules_shipped": n_rules,
        }]
    return []

def extract_predicate_names(expr: str):
    return re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", str(expr))

def validate_rule_predicates(unit_id, rules, defined_predicates):
    allowed_builtin = {"min", "max", "not", "NOT"}
    issues = []

    for rule in rules:
        names = []

        for c in rule.get("conditions", []):
            names.extend(extract_predicate_names(c))

        names.extend(extract_predicate_names(rule.get("conclusion", "")))

        bad = sorted(set(
            n for n in names
            if n not in defined_predicates and n not in allowed_builtin
        ))

        if bad:
            issues.append({
                "unit_id": unit_id,
                "rule_id": rule.get("rule_id"),
                "undefined_predicates": bad,
                "rule": rule,
            })

    return issues

def extract_args(expr: str):
    args = []
    for inside in re.findall(r"\(([^()]*)\)", str(expr)):
        for x in inside.split(","):
            x = x.strip()
            if x:
                args.append(x)
    return args

def is_literal_arg(x: str):
    x = str(x).strip()

    if x in {"true", "false", "True", "False"}:
        return True

    try:
        float(x)
        return True
    except Exception:
        return False

def validate_rule_variable_binding(unit_id, rules):
    issues = []

    for rule in rules:
        lhs_args = set()
        rhs_args = set()

        for condition in rule.get("conditions", []):
            lhs_args.update(extract_args(condition))

        rhs_args.update(extract_args(rule.get("conclusion", "")))

        lhs_args = {x for x in lhs_args if not is_literal_arg(x)}
        rhs_args = {x for x in rhs_args if not is_literal_arg(x)}

        if rhs_args and lhs_args and not (rhs_args & lhs_args):
            issues.append({
                "unit_id": unit_id,
                "rule_id": rule.get("rule_id"),
                "issue": "No shared argument between conditions and conclusion",
                "lhs_args": sorted(lhs_args),
                "rhs_args": sorted(rhs_args),
                "rule": rule,
            })

    return issues

def validate_supporting_spans(unit_id, items, statute_text, stage):
    issues = []

    for idx, item in enumerate(items):
        span = str(item.get("supporting_span", "")).strip()

        if span and span not in statute_text:
            issues.append({
                "unit_id": unit_id,
                "stage": stage,
                "index": idx,
                "supporting_span": span,
                "issue": "supporting_span not found exactly in statute_text",
            })

    return issues

def normalize_predicate_expr(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())

def is_tautological_rule(rule: dict) -> bool:
    conclusion = str(rule.get("conclusion", "")).strip()
    conditions = [str(c).strip() for c in rule.get("conditions", [])]

    if not conclusion or not conditions:
        return False
    if conclusion in conditions:
        return True
    if len(conditions) == 1:
        if normalize_predicate_expr(conditions[0]) == normalize_predicate_expr(conclusion):
            return True

    return False

NEAR_TAUTOLOGY_ROUGE_THRESHOLD = 0.6

def is_near_tautological_rule(rule: dict) -> bool:
    conclusion = str(rule.get("conclusion", "")).strip()
    conditions = [str(c).strip() for c in rule.get("conditions", [])]

    if not conclusion or len(conditions) != 1 or is_tautological_rule(rule):
        return False

    cond_tokens = set(re.findall(r"[a-zA-Z]+", conditions[0].lower()))
    concl_tokens = set(re.findall(r"[a-zA-Z]+", conclusion.lower()))
    if not cond_tokens or not concl_tokens:
        return False

    containment = len(cond_tokens & concl_tokens) / len(cond_tokens)
    return containment >= NEAR_TAUTOLOGY_ROUGE_THRESHOLD

def find_ungrounded_constants(rule: dict, statute_text: str):
    constants = rule.get("constants", {}) or {}
    if not isinstance(constants, dict) or not constants:
        return []

    text = str(statute_text or "")
    ungrounded = []
    for key, value in constants.items():
        if not isinstance(value, (int, float)):
            continue
        as_int_str = str(int(value)) if float(value).is_integer() else None
        as_plain_str = str(value)
        candidates = {as_plain_str}
        if as_int_str:
            candidates.add(as_int_str)
            candidates.add(f"{int(value):,}")
        if 0 < value < 1:
            candidates.add(f"{value * 100:g}%")
            candidates.add(f"{value * 100:g} percent")

        if not any(c in text for c in candidates):
            ungrounded.append((key, value))

    return ungrounded

def validate_rule_quality(unit_id, rules, statute_text=""):
    issues = []

    bad_tokens = [
        "P_S_R_E_D_I_C_A_T_E",
        "PREDICATE_",
        "CONDITION_",
        "UNKNOWN",
        "undefined",
    ]

    for rule in rules:
        conclusion = str(rule.get("conclusion", "")).strip()

        for token in bad_tokens:
            if token.lower() in conclusion.lower():
                issues.append({
                    "unit_id": unit_id,
                    "rule_id": rule.get("rule_id"),
                    "issue": "Placeholder or invalid conclusion",
                    "issue_type": "placeholder_conclusion",
                    "conclusion": conclusion,
                })

        if is_tautological_rule(rule):
            issues.append({
                "unit_id": unit_id,
                "rule_id": rule.get("rule_id"),
                "issue": "Tautological rule P -> P",
                "issue_type": TAUTOLOGY_ISSUE_TYPE,
                "conclusion": conclusion,
            })
        elif is_near_tautological_rule(rule):
            issues.append({
                "unit_id": unit_id,
                "rule_id": rule.get("rule_id"),
                "issue": "Near-tautological rule (high condition/conclusion wording overlap)",
                "issue_type": "near_tautology",
                "conclusion": conclusion,
            })

        ungrounded = find_ungrounded_constants(rule, statute_text)
        if ungrounded:
            issues.append({
                "unit_id": unit_id,
                "rule_id": rule.get("rule_id"),
                "issue": (
                    f"Constant(s) not found anywhere in this unit's own statute "
                    f"text -- possible hallucination carried over from a "
                    f"different section: {ungrounded}"
                ),
                "issue_type": "ungrounded_constant",
                "conclusion": conclusion,
            })

    return issues

def fix_tautological_rules(unit_id, statute_text, predicates, rules, tautology_issues):
    flagged_ids = {i["rule_id"] for i in tautology_issues}
    flagged_rules = [r for r in rules if r.get("rule_id") in flagged_ids]
    kept_rules = [r for r in rules if r.get("rule_id") not in flagged_ids]

    if not flagged_rules:
        return rules

    prompt = f"""
Return ONLY valid JSON.
No markdown.
No explanation.
No reasoning.
No notes.
No text outside JSON.

Task:
The following rules are TAUTOLOGICAL: each one's conclusion asserts nothing beyond what its own condition already states (shape "X -> X"), so it captures no real legal logic.

For EACH tautological rule below, do ONE of the following:
1. Rewrite it into a real conditional rule: identify a genuine TRIGGERING FACT from the statute text (a status, eligibility test, or input value) to use as the condition, and a genuinely DIFFERENT resulting fact, status, or calculation as the conclusion. Use ONLY the approved predicates already listed below; do NOT invent new predicate names.
2. If the approved predicates given cannot express a real triggering condition for this content (rare), return an EMPTY conditions list and an empty conclusion for that rule_id, signaling it should be dropped -- do NOT force a fake condition just to avoid an empty result.

Do NOT change the rule_id.
Do NOT touch any rule not listed below.

TAUTOLOGICAL_RULES_TO_FIX:
{json.dumps(flagged_rules, indent=2)}

APPROVED_PREDICATES:
{json.dumps(predicates, indent=2)}

STATUTE:
{statute_text}

Return this JSON, with exactly one entry per rule_id listed above (in the same order):
{{
  "unit_id": "{unit_id}",
  "rules": [
    {{
      "rule_id": "",
      "conditions": [],
      "conclusion": "",
      "constants": {{}},
      "supporting_span": "",
      "explanation": ""
    }}
  ]
}}
"""
    raw = call_llm(prompt)
    save_raw("rules", f"{unit_id}_tautology_fix", raw)

    try:
        parsed = extract_json(raw)
        fixed_part = validate_stage_json("rules", {"unit_id": unit_id, "rules": parsed.get("rules", [])})
        fixed_rules = fixed_part.get("rules", [])
    except Exception as e:
        print(f"Tautology-fix JSON invalid for {unit_id}: {e}. Dropping flagged rules instead.")
        return kept_rules

    fixed_by_id = {r.get("rule_id"): r for r in fixed_rules}

    result = list(kept_rules)
    for rule_id in flagged_ids:
        fixed = fixed_by_id.get(rule_id)
        if fixed is None:
            continue
        if not fixed.get("conditions") or not str(fixed.get("conclusion", "")).strip():
            continue
        if is_tautological_rule(fixed):
            continue
        result.append(fixed)

    return result

def reconcile_rule_predicates(unit_id, statute_text, variables, predicates, rules, issues, previously_rejected_names=None):
    previously_rejected_names = sorted(set(previously_rejected_names or []))
    avoid_block = ""
    if previously_rejected_names:
        avoid_block = f"""
PREVIOUSLY REJECTED PREDICATE NAMES -- DO NOT REUSE OR RE-INVENT THESE:
You (or an earlier attempt at this same task) already introduced the predicate names below in a previous try, and they were still not usable (either never added to the predicate list, or added but not actually reused correctly). Do NOT propose any of these names again -- either map the rule to an EXISTING approved predicate from CURRENT_PREDICATES instead, or choose a genuinely new, distinct name and make sure it appears in BOTH your returned "predicates" list AND the rule that uses it:
{json.dumps(previously_rejected_names, indent=2)}
"""

    prompt = f"""
Return ONLY valid JSON.
No markdown.
No explanation.
No reasoning.
No notes.
No self-correction.
No text outside JSON.

Task:
Fix undefined predicates in rules.

For each undefined predicate:
1. If an existing predicate means the same thing, rewrite the rule to use the existing predicate.
2. If no existing predicate means the same thing, add that predicate to the predicate list.

Rules:
- Predicate names in rules must exactly match the final predicates list.
- Do not remove all rules.
- Do not return empty rules.
- CRITICAL -- your OWN returned "predicates" list must contain every predicate name your OWN returned "rules" use in their conditions/conclusion (and vice versa: do not list a predicate you don't actually use). A mismatch between the two is the single most common reason this task is rejected and retried, costing an extra call -- double check this before returning.
- If a rule's fix is "add a new predicate", that new predicate MUST then appear as one of the rule's conditions -- do NOT add a predicate to the predicate list and then leave the rule's own conditions empty. An added-but-unused predicate does not fix anything.
- Added predicates must use only approved variables or primitives: integer, decimal, date, string, boolean.
- supporting_span should be copied from statute.
- The conclusion should share at least one symbolic argument with the conditions.
{avoid_block}
APPROVED_VARIABLES:
{json.dumps(variables, indent=2)}

CURRENT_PREDICATES:
{json.dumps(predicates, indent=2)}

CURRENT_RULES:
{json.dumps(rules, indent=2)}

VALIDATION_ISSUES:
{json.dumps(issues, indent=2)}

STATUTE:
{statute_text}

Return this JSON:
{{
  "unit_id": "{unit_id}",
  "predicates": [
    {{
      "predicate_name": "",
      "predicate_type": "status|relationship|datatype|definition|cross_reference|exception",
      "arguments": [],
      "description": "",
      "supporting_span": "",
      "constants": {{}}
    }}
  ],
  "rules": [
    {{
      "rule_id": "{unit_id}_rule_1",
      "conditions": [],
      "conclusion": "",
      "constants": {{}},
      "supporting_span": "",
      "explanation": ""
    }}
  ]
}}
"""
    raw = call_llm(prompt)
    save_raw("rules", f"{unit_id}_predicate_reconcile", raw)

    try:
        parsed = extract_json(raw)
    except Exception:
        print("Predicate reconciliation JSON invalid. Trying rule-only repair...")
        try:
            repaired = repair_json("rules", unit_id, raw)
            return {
                "unit_id": unit_id,
                "predicates": predicates,
                "rules": repaired.get("rules", []),
            }
        except Exception as e:
            print(f"Predicate reconciliation JSON repair failed: {e}")
            return {
                "unit_id": unit_id,
                "predicates": predicates,
                "rules": [],
            }

    predicate_part = {
        "unit_id": unit_id,
        "predicates": parsed.get("predicates", []),
    }

    rule_part = {
        "unit_id": unit_id,
        "rules": parsed.get("rules", []),
    }

    try:
        predicate_part = validate_stage_json("predicates", predicate_part)
        rule_part = validate_stage_json("rules", rule_part)
    except Exception as e:
        print(f"Predicate reconciliation schema invalid: {e}")
        return {
            "unit_id": unit_id,
            "predicates": predicates,
            "rules": [],
        }

    new_predicates = predicate_part.get("predicates", [])

    if not new_predicates:
        new_predicates = predicates

    return {
        "unit_id": unit_id,
        "predicates": new_predicates,
        "rules": rule_part.get("rules", []),
    }

def process_unit(row, outer_attempts=4, reconcile_attempts=MAX_RECONCILE_RETRY_ATTEMPTS):
    unit_id = row["unit_id"]
    statute_text = row["statute_text"]

    warnings = []

    print("\n" + "=" * 70)
    print(f"Processing {unit_id}")
    print("=" * 70)

    variable_prompt = render_prompt(
        read_prompt("variable_prompt.txt"),
        unit_id=unit_id,
        statute_text=statute_text,
    )

    variable_json = call_stage("variables", unit_id, variable_prompt)
    variables = variable_json.get("variables", [])

    print("Variables:", len(variables))

    predicate_prompt = render_prompt(
        read_prompt("predicate_prompt.txt"),
        unit_id=unit_id,
        statute_text=statute_text,
        variables_json=json.dumps(variables, indent=2),
    )

    predicate_json = call_stage("predicates", unit_id, predicate_prompt)
    predicates = predicate_json.get("predicates", [])

    print("Predicates:", len(predicates))

    structure_issues = flag_weak_predicate_sets(unit_id, predicates)
    if len(predicates) < 2 or structure_issues:
        if len(predicates) < 2:
            print("Predicate count too low. Retrying predicate generation...")
        if structure_issues:
            print(f"Predicate set structurally weak ({[i['issue_type'] for i in structure_issues]}). Retrying predicate generation...")

        stronger_predicate_prompt = predicate_prompt + """

        IMPORTANT:
        The predicate list is too small, or does not separate triggering conditions from their outcomes.
    Return at least 3 useful predicates if supported by the statute.
    Include:
    1. subject/status predicate (a TRIGGER: an eligibility test, category, or status that can be TRUE or FALSE independently of any outcome)
    2. input amount/property predicate
    3. resulting definition/calculation predicate (an OUTCOME: an amount, consequence, or result that follows FROM the trigger, expressed as a SEPARATE predicate -- never bundle the trigger and the outcome into one predicate name)
    Do NOT create a predicate whose name already contains both a condition and its outcome (e.g. "applicable_amount_for_joint_return" or "special_rules_for_taxable_years") -- split any such concept into a trigger predicate and a distinct outcome predicate instead.
    """

        retry_predicate_json = call_stage("predicates", unit_id, stronger_predicate_prompt, max_attempts=2)
        retry_predicates = retry_predicate_json.get("predicates", [])
        retry_structure_issues = flag_weak_predicate_sets(unit_id, retry_predicates)
        print("Predicates after retry:", len(retry_predicates))

        retry_is_better = (
            len(retry_structure_issues) < len(structure_issues)
            or (len(retry_structure_issues) == len(structure_issues)
                and len(retry_predicates) > len(predicates))
        )
        if retry_predicates and retry_is_better:
            predicates = retry_predicates
            structure_issues = retry_structure_issues
        else:
            print(f"Retry did not improve the predicate set "
                  f"(had {len(predicates)} predicates / {len(structure_issues)} issues, "
                  f"retry gave {len(retry_predicates)} predicates / {len(retry_structure_issues)} issues) "
                  f"-- keeping the original set.")

    if structure_issues:
        bundled = [p for p in predicates if predicate_looks_bundled(p.get("predicate_name", ""))]
        print(f"Predicate set still structurally weak after first retry "
              f"({[i['issue_type'] for i in structure_issues]}). "
              f"Attempting one targeted correction...")

        targeted_predicate_prompt = predicate_prompt + f"""

        IMPORTANT -- YOUR PREVIOUS ANSWER WAS STILL WRONG:
    You previously returned these predicates, which STILL bundle a triggering condition and its outcome into one predicate name (this is not allowed -- see CRITICAL RULE above):
    {json.dumps([p.get("predicate_name") for p in bundled], indent=2)}

    For EACH bundled predicate name listed above, split it into exactly two predicates:
    1. A trigger predicate capturing ONLY the eligibility/category/status condition (no outcome, no amount, no result).
    2. An outcome predicate capturing ONLY the resulting amount, consequence, or result (no condition baked into its name).
    Every other predicate you returned that was NOT listed above as bundled may stay as-is if it is not itself bundled.
    Return the FULL corrected predicate list (not just the split ones).
    """

        targeted_predicate_json = call_stage("predicates", unit_id, targeted_predicate_prompt, max_attempts=2)
        retried_predicates = targeted_predicate_json.get("predicates", [])
        retried_structure_issues = flag_weak_predicate_sets(unit_id, retried_predicates) if retried_predicates else structure_issues

        retry_is_better = retried_predicates and (
            len(retried_structure_issues) < len(structure_issues)
            or (len(retried_structure_issues) == len(structure_issues)
                and len(retried_predicates) > len(predicates))
        )
        if retry_is_better:
            predicates = retried_predicates
            structure_issues = retried_structure_issues
            print("Predicates after targeted correction:", len(predicates))
        else:
            print(f"Targeted correction did not improve the predicate set "
                  f"(had {len(predicates)} predicates / {len(structure_issues)} issues, "
                  f"correction gave {len(retried_predicates)} predicates / "
                  f"{len(retried_structure_issues) if retried_predicates else 'n/a'} issues) "
                  f"-- keeping the previous set.")

    if not predicates:
        print("No predicates generated after retry. Attempting one "
              "last-resort predicate generation with simplified framing...")

        fallback_predicate_prompt = predicate_prompt + """

        IMPORTANT -- YOUR PREVIOUS ATTEMPTS RETURNED ZERO PREDICATES:
    Two previous attempts at this task returned an empty predicate list for this statute. This can happen when a statute is a DEFINITIONAL or ENUMERATED-CATEGORY list (e.g. a list of relationship types, a list of exempt categories, a list of named exceptions) rather than an explicit if-then rule -- the earlier instructions asked you to find a trigger/outcome PAIR, which this statute's text may not obviously contain.

    For THIS attempt only, if the statute is such a list:
    1. It is acceptable to represent the list itself as ONE relationship-type or status-type predicate whose argument set captures which category/member applies (e.g. a single predicate like "bears_qualifying_relationship(Individual, Taxpayer)" standing in for the whole enumerated list, rather than one predicate per list item) -- do not leave the predicate list empty just because the statute enumerates many alternatives.
    2. You must STILL include at least one definition/datatype (OUTCOME-shaped) predicate representing what follows once an item in the list applies (e.g. the status/classification/consequence that results) -- an all-category, no-outcome predicate set is not sufficient either.
    3. Return AT LEAST 2 predicates total: at least one status/relationship predicate per the above, and at least one definition/datatype predicate for the outcome.
    Do NOT return an empty list. If truly nothing in this statute can be expressed as a predicate, return your best attempt rather than nothing -- an imperfect predicate set can still be corrected in a later step, but an empty one cannot.
    """

        fallback_predicate_json = call_stage("predicates", unit_id, fallback_predicate_prompt, max_attempts=2)
        fallback_predicates = fallback_predicate_json.get("predicates", [])
        print("Predicates after last-resort attempt:", len(fallback_predicates))

        if fallback_predicates:
            predicates = fallback_predicates
            structure_issues = flag_weak_predicate_sets(unit_id, predicates)

    if not predicates:
        raise ValueError("No predicates generated. Cannot generate rules safely.")

    if structure_issues:
        print(f"WARNING: proceeding with structurally weak predicate set for {unit_id}: "
              f"{[i['issue_type'] for i in structure_issues]}. Tautologies are likely; "
              "Step 1's rule-level detection/fix will act as a backstop.")
        warnings.extend(structure_issues)

    rule_prompt = render_prompt(
        read_prompt("rule_prompt.txt"),
        unit_id=unit_id,
        statute_text=statute_text,
        variables_json=json.dumps(variables, indent=2),
        predicates_json=json.dumps(predicates, indent=2),
    )

    rules = []
    defined_predicates = {p["predicate_name"] for p in predicates}

    rejected_predicate_names = set()

    for attempt in range(outer_attempts):
        current_rule_prompt = rule_prompt
        if rejected_predicate_names:
            current_rule_prompt = rule_prompt + f"""IMPORTANT -- PREDICATE NAMES ALREADY TRIED AND REJECTED FOR THIS STATUTE: An earlier attempt at this same task used the predicate names below in a rule's conditions/conclusion, but they are not in the approved PREDICATES list above and were rejected. Do NOT use any of these names again -- use ONLY predicate_name values that appear in the approved PREDICATES list above:{json.dumps(sorted(rejected_predicate_names), indent=2)}"""

        rule_json = call_stage("rules", unit_id, current_rule_prompt, max_attempts=1)
        rules = rule_json.get("rules", [])

        if not rules:
            print("No rules generated. Retrying...")
            continue

        predicate_issues = validate_rule_predicates(
            unit_id,
            rules,
            defined_predicates,
        )

        for issue in predicate_issues:
            rejected_predicate_names.update(issue.get("undefined_predicates", []))

        for _ in range(reconcile_attempts):
            if not predicate_issues:
                break

            print("Reconciling undefined predicates...")

            reconciled = reconcile_rule_predicates(
                unit_id,
                statute_text,
                variables,
                predicates,
                rules,
                predicate_issues,
                previously_rejected_names=rejected_predicate_names,
            )

            reconciled_predicates = reconciled.get("predicates", predicates)
            reconciled_rules = reconciled.get("rules", rules)

            if not reconciled_predicates:
                print("Predicate reconciliation returned 0 predicates. Retrying...")
                continue

            if not reconciled_rules:
                print("Predicate reconciliation returned 0 rules. Retrying...")
                continue

            predicates = reconciled_predicates
            rules = reconciled_rules
            defined_predicates = {p["predicate_name"] for p in predicates}

            predicate_issues = validate_rule_predicates(
                unit_id,
                rules,
                defined_predicates,
            )

            for issue in predicate_issues:
                rejected_predicate_names.update(issue.get("undefined_predicates", []))

            if predicate_issues:
                print("Predicate reconciliation unsuccessful. Retrying...")
                continue
            else:
                break
        else:
            if predicate_issues:
                print("Predicate reconciliation did not converge after "
                      f"{reconcile_attempts} in-place attempts. "
                      "Restarting rule generation for this outer attempt...")
                continue

        binding_issues = validate_rule_variable_binding(unit_id, rules)
        if binding_issues:
            print("Binding warning:", len(binding_issues))
            warnings.extend(binding_issues)

        quality_issues = validate_rule_quality(unit_id, rules, statute_text)
        tautology_issues = [i for i in quality_issues if i["issue_type"] == TAUTOLOGY_ISSUE_TYPE]
        other_quality_issues = [i for i in quality_issues if i["issue_type"] != TAUTOLOGY_ISSUE_TYPE]

        for _ in range(MAX_TAUTOLOGY_RETRY_ATTEMPTS):
            if not tautology_issues:
                break
            print(f"Fixing {len(tautology_issues)} tautological rule(s)...")
            rules = fix_tautological_rules(unit_id, statute_text, predicates, rules, tautology_issues)
            quality_issues = validate_rule_quality(unit_id, rules, statute_text)
            tautology_issues = [i for i in quality_issues if i["issue_type"] == TAUTOLOGY_ISSUE_TYPE]
            other_quality_issues = [i for i in quality_issues if i["issue_type"] != TAUTOLOGY_ISSUE_TYPE]

        if tautology_issues:
            dropped_ids = {i["rule_id"] for i in tautology_issues}
            print(f"Dropping {len(dropped_ids)} rule(s) still tautological after retries: {sorted(dropped_ids)}")
            rules = [r for r in rules if r.get("rule_id") not in dropped_ids]
            for issue in tautology_issues:
                warnings.append({**issue, "action": "dropped_after_retries"})

        if other_quality_issues:
            print("Rule quality warning:", len(other_quality_issues))
            warnings.extend(other_quality_issues)

        span_issues = []
        span_issues += validate_supporting_spans(unit_id, variables, statute_text, "variables")
        span_issues += validate_supporting_spans(unit_id, predicates, statute_text, "predicates")
        span_issues += validate_supporting_spans(unit_id, rules, statute_text, "rules")

        if span_issues:
            print("Supporting span warning:", len(span_issues))
            warnings.extend(span_issues)

        break

    else:
        raise ValueError("Failed to generate valid rules after all attempts.")

    print("Rules:", len(rules))
    if not rules:
        zero_rule_note = {
            "unit_id": unit_id,
            "issue": (
                f"Unit shipped with ZERO rules. This can happen when every "
                f"generated rule was tautological and none survived "
                f"correction (see any 'tautology'/'dropped_after_retries' "
                f"warnings above in this same list for that case), when the "
                f"statute text itself contains no independent computable "
                f"logic (e.g. a pure cross-reference to another section, "
                f"such as 'marital status shall be determined under section "
                f"7703'), or when rule generation returned nothing across "
                f"all retry attempts for another reason. Check this unit's "
                f"statute_text and predicates above to determine which."
            ),
            "issue_type": "zero_rules_shipped",
        }
        warnings.append(zero_rule_note)
        print(f"WARNING: {unit_id} has ZERO rules -- see 'zero_rules_shipped' "
              "in this unit's warnings for possible causes; check whether "
              "the statute text has any independent computable logic at all.")

    undercount_issues = flag_possible_rule_undercount(unit_id, statute_text, rules)
    if undercount_issues:
        print(f"WARNING: {unit_id} may be missing rule coverage -- "
              f"{undercount_issues[0]['n_enumerated_provisions']} numbered "
              f"provisions found in statute text vs "
              f"{undercount_issues[0]['n_rules_shipped']} rule(s) shipped.")
        warnings.extend(undercount_issues)

    result = {
        "unit_id": unit_id,
        "section_id": row["section_id"],
        "unit_label": row["unit_label"],
        "statute_text": statute_text,
        "variables": variables,
        "predicates": predicates,
        "rules": rules,
        "warnings": warnings,
    }

    out_path = OUT_DIR / "units" / f"{unit_id}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result

def is_hard_unit(unit_output: dict) -> bool:
    return any(
        w.get("issue_type") == "possible_rule_undercount"
        for w in unit_output.get("warnings", [])
    )

def score_unit_completeness(unit_output: dict) -> tuple:
    return (len(unit_output.get("rules", [])), -len(unit_output.get("warnings", [])))

def run_hard_unit_retry_pass(summary_df, outputs: list, failed_units: list, outer_attempts=8, reconcile_attempts=5):

    unit_ids = summary_df["unit_id"].tolist() if TEST_UNITS is None else TEST_UNITS

    outputs_by_id = {o["unit_id"]: o for o in outputs}
    failed_ids = {f["unit_id"] for f in failed_units}

    hard_unit_ids = [
        uid for uid in unit_ids
        if uid in failed_ids or (uid in outputs_by_id and is_hard_unit(outputs_by_id[uid]))
    ]

    if not hard_unit_ids:
        print("\nNo hard units identified for the retry pass (no hard "
              "failures, and no successful unit flagged with "
              "possible_rule_undercount).")
        return outputs, failed_units

    print(f"\n{'=' * 70}")
    print(f"HARD UNIT RETRY PASS: {len(hard_unit_ids)} unit(s) flagged as "
          f"failed or clearly under-delivered on the first pass.")
    print(f"Retrying with a raised budget: outer_attempts={outer_attempts}, "
          f"reconcile_attempts={reconcile_attempts} (first-pass defaults "
          f"were 4 and {MAX_RECONCILE_RETRY_ATTEMPTS}).")
    print(f"{'=' * 70}")

    still_failed = [f for f in failed_units if f["unit_id"] not in hard_unit_ids]

    for idx, unit_id in enumerate(hard_unit_ids, start=1):
        print(f"\nRetrying hard unit {idx}/{len(hard_unit_ids)}: {unit_id}")

        match = summary_df[summary_df["unit_id"] == unit_id]
        if match.empty:
            print(f"Skipping missing unit: {unit_id}")
            continue

        original = outputs_by_id.get(unit_id)

        try:
            retried = process_unit(
                match.iloc[0],
                outer_attempts=outer_attempts,
                reconcile_attempts=reconcile_attempts,
            )
        except Exception as e:
            print(f"Retry also FAILED for {unit_id}: {e}")
            if original is None:
                still_failed.append({"unit_id": unit_id, "error": str(e)})
            continue

        if original is None:
            print(f"Retry SUCCEEDED for {unit_id} (previously hard-failed): "
                  f"{len(retried.get('rules', []))} rule(s) shipped.")
            outputs_by_id[unit_id] = retried
        elif score_unit_completeness(retried) > score_unit_completeness(original):
            print(f"Retry IMPROVED {unit_id}: "
                  f"{len(original.get('rules', []))} -> {len(retried.get('rules', []))} "
                  f"rule(s), {len(original.get('warnings', []))} -> "
                  f"{len(retried.get('warnings', []))} warning(s). Replacing.")
            outputs_by_id[unit_id] = retried
        else:
            print(f"Retry did NOT clearly improve {unit_id} "
                  f"({len(retried.get('rules', []))} rule(s) vs original's "
                  f"{len(original.get('rules', []))}) -- keeping the "
                  f"original first-pass result.")

    final_outputs = [outputs_by_id[uid] for uid in unit_ids if uid in outputs_by_id]
    return final_outputs, still_failed

def run_until_converged_or_stuck(summary_df, outputs: list, failed_units: list, max_rounds=5, stall_rounds=2, outer_attempts=8, reconcile_attempts=5):
    consecutive_stalls = 0

    for round_num in range(1, max_rounds + 1):
        failed_before = {f["unit_id"] for f in failed_units}
        outputs_by_id_before = {o["unit_id"]: o for o in outputs}
        hard_before = {
            uid for uid in outputs_by_id_before
            if is_hard_unit(outputs_by_id_before[uid])
        } | failed_before

        if not hard_before:
            print(f"\nAll units clear -- stopping after {round_num - 1} "
                  f"retry round(s) (0 hard units remaining).")
            break

        print(f"\n{'#' * 70}")
        print(f"RETRY ROUND {round_num}/{max_rounds}")
        print(f"{'#' * 70}")

        outputs, failed_units = run_hard_unit_retry_pass(
            summary_df, outputs, failed_units,
            outer_attempts=outer_attempts, reconcile_attempts=reconcile_attempts,
        )

        failed_after = {f["unit_id"] for f in failed_units}
        outputs_by_id_after = {o["unit_id"]: o for o in outputs}
        hard_after = {
            uid for uid in outputs_by_id_after
            if is_hard_unit(outputs_by_id_after[uid])
        } | failed_after

        recovered = hard_before - hard_after
        still_hard = hard_before & hard_after

        improved_but_still_hard = set()
        for uid in still_hard:
            before_out = outputs_by_id_before.get(uid)
            after_out = outputs_by_id_after.get(uid)
            if before_out is None or after_out is None:
                continue
            if score_unit_completeness(after_out) > score_unit_completeness(before_out):
                improved_but_still_hard.add(uid)

        made_progress = bool(recovered) or bool(improved_but_still_hard)

        if not hard_after:
            print(f"\nRound {round_num} cleared every remaining hard unit. Stopping.")
            break

        if not made_progress:
            consecutive_stalls += 1
            print(f"\nRound {round_num} made no progress on any of "
                  f"{len(still_hard)} remaining hard unit(s) "
                  f"({sorted(still_hard)}). Consecutive no-progress "
                  f"rounds: {consecutive_stalls}/{stall_rounds}.")
            if consecutive_stalls >= stall_rounds:
                print(f"Stopping further rounds -- {stall_rounds} rounds "
                      f"in a row recovered nothing, which is real "
                      f"evidence (not just one unlucky attempt) that "
                      f"this looks like a genuine capability limit for "
                      f"this content on this model. These units remain "
                      f"in failed_units/flagged as under-delivered for "
                      f"manual review.")
                break
        else:
            consecutive_stalls = 0
            print(f"\nRound {round_num} recovered {len(recovered)} unit(s) "
                  f"({sorted(recovered)}) and improved "
                  f"{len(improved_but_still_hard)} unit(s) still flagged "
                  f"({sorted(improved_but_still_hard)}); "
                  f"{len(still_hard - improved_but_still_hard)} unchanged "
                  f"and still hard "
                  f"({sorted(still_hard - improved_but_still_hard)}). "
                  f"Consecutive-stall counter reset.")
    else:
        print(f"\nReached max_rounds={max_rounds} with hard units still "
              f"remaining. Stopping -- see failed_units for what's left.")

    return outputs, failed_units


def load_units_table():
    """The Summary sheet, PLUS every unit that sara_sections.json defines but the sheet lacks
    (the sheet has 28 rows; sara_sections.json has 29 -- section_63_c was lost when the sheet
    was built, so the pipeline never tried it).  Only unit_id / section_id / unit_label /
    statute_text are used downstream, and the JSON has all four."""
    summary_df = pd.read_excel(INPUT_EXCEL, sheet_name="Summary")
    if not SECTIONS_JSON.exists():
        return summary_df
    sections = json.loads(SECTIONS_JSON.read_text(encoding="utf-8"))
    have = set(summary_df["unit_id"])
    extra = [{k: u[k] for k in ("unit_id", "section_id", "unit_label", "statute_text")}
             for u in sections if u["unit_id"] not in have]
    if extra:
        print(f"Adding {len(extra)} unit(s) defined in {SECTIONS_JSON.name} but missing from the "
              f"Summary sheet: {[e['unit_id'] for e in extra]}")
        summary_df = pd.concat([summary_df, pd.DataFrame(extra)], ignore_index=True)
    order = {u["unit_id"]: i for i, u in enumerate(sections)}
    summary_df["_order"] = summary_df["unit_id"].map(lambda x: order.get(x, 10 ** 6))
    return summary_df.sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Generate variables, predicates and rules for the SARA units with the LLM.")
    ap.add_argument("--units", nargs="+", metavar="UNIT_ID",
                    help="generate ONLY these units (e.g. --units section_63_c). Results are MERGED into "
                         "pilot_outputs.json / failed_units.json instead of replacing them.")
    ap.add_argument("--missing", action="store_true",
                    help="generate only the units that have no final_outputs/units/<unit_id>.json yet "
                         "(merged the same way).")
    return ap.parse_args(argv)

def _read_json_list(path: Path) -> list:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

def main(argv=None):
    args = parse_args(argv)
    full_table = load_units_table()

    partial = bool(args.units or args.missing)
    if partial:
        known = set(full_table["unit_id"])
        wanted = list(args.units or [])
        if args.missing:
            wanted += [u for u in full_table["unit_id"] if not (OUT_DIR / "units" / f"{u}.json").exists()]
        unknown = [u for u in wanted if u not in known]
        if unknown:
            raise SystemExit(f"Unknown unit id(s): {unknown}")
        wanted = list(dict.fromkeys(wanted))
        if not wanted:
            print("Nothing to do: every unit already has an output file.")
            return
        print(f"Partial run -- generating only: {wanted}")
        summary_df = full_table[full_table["unit_id"].isin(wanted)].reset_index(drop=True)
    else:
        summary_df = full_table

    outputs = []

    unit_ids = summary_df["unit_id"].tolist() if TEST_UNITS is None else TEST_UNITS
    failed_units = []
    for idx, unit_id in enumerate(unit_ids, start=1):
        print(f"\nProcessing unit {idx}/{len(unit_ids)}: {unit_id}")

        match = summary_df[summary_df["unit_id"] == unit_id]

        if match.empty:
            print(f"Skipping missing unit: {unit_id}")
            continue

        try:
            outputs.append(process_unit(match.iloc[0]))
        except Exception as e:
            print(f"FAILED {unit_id}: {e}")
            failed_units.append({
                "unit_id": unit_id,
                "error": str(e)
            })

    outputs, failed_units = run_until_converged_or_stuck(summary_df, outputs, failed_units)

    pilot_path = OUT_DIR / "pilot_outputs.json"
    failed_path = REPORT_DIR / "failed_units.json"
    if partial:
        # MERGE: keep every other unit's result; replace only the units this run produced.
        order = {u: i for i, u in enumerate(full_table["unit_id"])}
        done = {o["unit_id"] for o in outputs}
        refailed = {f["unit_id"] for f in failed_units}
        kept = [o for o in _read_json_list(pilot_path) if o.get("unit_id") not in done]
        outputs_to_write = sorted(kept + outputs, key=lambda o: order.get(o.get("unit_id"), 10 ** 6))
        failed_to_write = [f for f in _read_json_list(failed_path)
                           if f.get("unit_id") not in done and f.get("unit_id") not in refailed] + failed_units
    else:
        outputs_to_write, failed_to_write = outputs, failed_units

    pilot_path.write_text(json.dumps(outputs_to_write, indent=2), encoding="utf-8")

    print("\nPilot complete.")
    failed_path.write_text(json.dumps(failed_to_write, indent=2), encoding="utf-8")
    print("Failed units:", len(failed_to_write))
    print("Failed report:", failed_path)
    print("Successful units this run:", len(outputs), "/", len(unit_ids))
    if partial:
        print(f"pilot_outputs.json now holds {len(outputs_to_write)} unit(s) (merged, not replaced).")
    print("Output:", pilot_path)

if __name__ == "__main__":
    main()