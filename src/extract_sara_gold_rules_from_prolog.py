"""
extract_sara_gold_rules_from_prolog.py

Builds the SARA gold-standard rules DIRECTLY from the dataset's own Prolog
statute files (sara/sara/statutes/prolog/*.pl) -- no LLM involved -- and
writes them in the SAME SCHEMA the LLM rule-generation stage produces
(benchmark_v3/final_outputs/units/*.json -> "rules"), so gold and candidate
rules can be compared like-for-like.

OUTPUT SCHEMA (one JSON file per unit, e.g. section_1_a.json)
-------------------------------------------------------------
    {
      "unit_id": "section_1_a",  "section_id": "section_1",  "unit_label": "1(a)",
      "statute_text": "...",                       # from data/sara/sara_sections.json
      "source": "prolog_gold",
      "rules": [
        {
          "rule_id": "section_1_a_rule_6",
          "conditions": ["Taxinc =< 89150", "36900 < Taxinc", "Tax is round(5535 + (Taxinc - 36900) * 0.28)"],
          "conclusion": "s1_a_ii(Taxinc, Tax)",
          "constants": {"threshold_low": "36900", "threshold_high": "89150", "base_amount": "5535",
                        "excess_over": "36900", "rate": "0.28"},
          "supporting_span": "(ii) $5,535, plus 28% of the excess over $36,900 if ...",
          "span_source": "comment",                # comment | same_predicate:p | parent_predicate:p | child_predicate:p | none
          # provenance (not in the LLM schema):
          "predicate": "s1_a_ii/2", "source": "prolog_gold", "source_file": "section1.pl"
          # (--keep-prolog adds "prolog": the original clause, comments removed, over several lines)
        }
      ]
    }

  "explanation" and "description" are deliberately NOT written: the LLM's "explanation" is
  the candidate's own commentary (compare_sara_gold_vs_llm_rules.py reads it from
  candidates only), a gold rule has nothing honest to put there, and "description" is
  empty in every LLM rule and read by nothing.

ONE PROLOG CLAUSE  ==  ONE RULE
    head                 ->  "conclusion"
    body, top-level ','  ->  one string in "conditions" per conjunct (AND)
    facts (no body)      ->  "conditions": []

CONDITION STRINGS (the LLM grammar, extended only where Prolog needs it)
    pred(A, B)            a call            NOT pred(A, B)     \\+ pred(A, B)
    (x OR y OR z)         ( x ; y ; z )     I =< 36900   Tax is round(...)   comparison / assignment
  Real bodies nest, so AND may appear inside a group:
    NOT (a(X) AND (b(X) OR c(X)))           \\+ ( a(X), ( b(X) ; c(X) ) )
  If-then-else  ( C -> T ; E )  becomes   (IF C THEN T ELSE E)
    (--ite expand writes it as ((C AND T) OR (NOT C AND E)) instead.)
  Cuts (!) and 'true' are dropped.  --pretty N lays conditions longer than N
  characters out over indented lines.  Nothing is simplified: the text is
  logically equivalent to the Prolog body (proved by --verify).

COMMENTS
  * Every %-comment and /* */ comment is REMOVED from "conditions" and "conclusion"
    (and from "prolog" with --keep-prolog) -- including trailing comments after ':-'
    and notes in the middle of a body.  A '%' inside a string literal such as "%Y-%m-%d" is code and stays.
  * The ONE use of comments is "supporting_span": SARA's authors typed the statute
    text on the lines above each clause, and that text is the excerpt the rule
    encodes.  span = every statute comment block between the previous clause and
    this one (so the chapeau "There is hereby imposed ... of-" travels with
    "(1) every married individual ...").  Removed from it: commented-out code
    (%s151_c_applies(Taxp,...).), author notes written under statute text, and --
    for blocks not touching the clause -- anything that does not match the unit's
    statute_text.  A clause with no comment of its own borrows, in order, the span
    of: the previous clause of the same predicate; its parent paragraph
    (s3306_a_1_A -> s3306_a_1); its child (s151_b -> s151_b_applies); a bare
    subsection predicate -- and "span_source" says which.  Otherwise it is "".
    --no-supporting-span leaves every span empty.

CONSTANTS  (numbers kept exactly as written: "35928.50")
      threshold / threshold_low / threshold_high    comparison bounds
      base_amount, excess_over, rate, multiplier, divisor, minimum, maximum,
      exponent, modulus, range_start/range_end      arithmetic / between/3 roles
      amount / rate / age / days / months / years   what the STATUTE SPAN calls a
                                                    number that has no structural role
      <helper>_<key>                                amount("A",Aa) -> "amount_A": "300000"
  Left out on purpose: +-1 year/index offsets (Y - 1), and the numbers inside
  date(...) / sub_atom(...) / date_time_stamp(...) -- plumbing, not law.
  Constant-lookup helpers (section68.pl's amount/2: every clause is
  p(<literal>, V) :- V is <arithmetic>) are evaluated so the value is visible.

UNITS WITH NO PROLOG CLAUSE  (section_63_g)
    sara_sections.json defines 29 units; the Prolog implements 28.  63(g) -- "marital status
    shall be determined under section 7703" -- has no s63_g predicate: section63.pl ends with
    its text as a bare comment and nothing follows it.  SARA applies it implicitly, by calling
    s7703(...) inside the clauses of 63(c) and 63(f).  There is nothing to parse, and an invented
    rule would not be gold, so the unit is written as an EMPTY gold unit ("rules": [], plus a
    "no_rules_reason" naming the implementing clauses) -- listed, not silently missing.
    compare_sara_gold_vs_llm_rules.py reports such a unit as "no gold rules available".

UNIT MAPPING
    s<section>[_<letter>[_...]]  ->  section_<section>_<letter>
    s<section>                   ->  section_<section>_full
    Helpers not named s<digits> (amount/2, total_wages_employer/6) go to
    helper_predicates/; a section-level dispatcher (s1 :- s1_a ; s1_b ...) goes to
    section_level_dispatchers/.  utils.pl, events.pl, init.pl are skipped: shared
    plumbing (date helpers, `:- discontiguous` declarations, load directives).

USAGE (from Legal_Benchmark_Generation/)
    python src/extract_sara_gold_rules_from_prolog.py              # write all unit files
    python src/extract_sara_gold_rules_from_prolog.py --verify     # ... and PROVE them (exit 1 on failure)
    python src/extract_sara_gold_rules_from_prolog.py --out-dir Grounded_rules/sara_rules_prolog_gold
    python src/extract_sara_gold_rules_from_prolog.py --input some_file.pl --print
    python src/extract_sara_gold_rules_from_prolog.py --demo       # the s1_a example
    options: --pretty N   --ite {keyword,expand}   --no-supporting-span   --keep-prolog
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (script lives in Legal_Benchmark_Generation/src/, sara/ sits next to
# Legal_Benchmark_Generation/ -- same layout as before)
# ---------------------------------------------------------------------------
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent
REPO_ROOT = PROJECT_ROOT.parent

PROLOG_DIR = REPO_ROOT / "sara" / "sara" / "statutes" / "prolog"
SECTIONS_JSON = PROJECT_ROOT / "data" / "sara" / "sara_sections.json"
# New folder by default so the old Prolog-text gold (read by
# compare_sara_gold_vs_llm_rules.py) is not overwritten until you decide to.
OUTPUT_DIR = PROJECT_ROOT / "Grounded_rules" / "sara_rules_prolog_gold"

SKIP_FILES = {"utils.pl", "events.pl", "init.pl"}   # shared infrastructure

RULE_ID_TEMPLATE = "{unit_id}_rule_{n}"             # LLM style; old gold used _R{n}
SOURCE_TAG = "prolog_gold"
KEEP_PROLOG = False          # --keep-prolog: also write each rule's original clause (comments removed, multi-line)


# ===========================================================================
# 1. Tokenizer
# ===========================================================================
class ParseError(Exception):
    pass


class Tok:
    __slots__ = ("kind", "text", "start", "end", "pre_ws", "line")

    def __init__(self, kind, text, start, end, pre_ws, line):
        self.kind, self.text, self.start, self.end = kind, text, start, end
        self.pre_ws, self.line = pre_ws, line

    def __repr__(self):
        return f"Tok({self.kind},{self.text!r})"


class Comment:
    __slots__ = ("start", "end", "text", "own_line", "line", "end_line")

    def __init__(self, start, end, text, own_line, line, end_line):
        self.start, self.end, self.text = start, end, text
        self.own_line, self.line, self.end_line = own_line, line, end_line


SYMBOL_CHARS = set("+-*/\\^<>=~:.?@#&$")
NAME_RE = re.compile(r"[^\W\d]\w*", re.UNICODE)
NUM_RE = re.compile(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _end_ish(text: str, i: int) -> bool:
    return i >= len(text) or text[i].isspace() or text[i] == "%"


def _read_quoted(text: str, i: int):
    q, j, n = text[i], i + 1, len(text)
    while j < n:
        ch = text[j]
        if ch == "\\":
            j += 2
            continue
        if ch == q:
            if j + 1 < n and text[j + 1] == q:
                j += 2
                continue
            return j + 1
        j += 1
    raise ParseError(f"unterminated quoted item starting at offset {i}")


def tokenize(text: str):
    """Return (tokens, comments).  Comments are collected, never tokenised."""
    toks, comments = [], []
    i, n, line, pre_ws = 0, len(text), 1, True
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1; i += 1; pre_ws = True; continue
        if c.isspace():
            i += 1; pre_ws = True; continue
        if c == "%":
            j = text.find("\n", i)
            j = n if j == -1 else j
            ls = text.rfind("\n", 0, i) + 1
            comments.append(Comment(i, j, text[i:j], text[ls:i].strip() == "", line, line))
            i = j; pre_ws = True; continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j == -1 else j + 2
            ls = text.rfind("\n", 0, i) + 1
            nl = text.count("\n", i, j)
            comments.append(Comment(i, j, text[i:j], text[ls:i].strip() == "", line, line + nl))
            line += nl; i = j; pre_ws = True; continue

        start, sl = i, line
        if c.isdigit():
            if c == "0" and i + 1 < n and text[i + 1] == "'" and i + 2 < n:     # 0'c
                j = i + 3 if text[i + 2] != "\\" else i + 4
                toks.append(Tok("num", str(ord(text[i + 2])), start, j, pre_ws, sl))
                i = j
            else:
                m = NUM_RE.match(text, i)
                toks.append(Tok("num", m.group(0), start, m.end(), pre_ws, sl))
                i = m.end()
        elif c == "_" or c.isalpha():
            m = NAME_RE.match(text, i)
            word = m.group(0)
            kind = "var" if (word[0] == "_" or word[0].isupper()) else "atom"
            toks.append(Tok(kind, word, start, m.end(), pre_ws, sl))
            i = m.end()
        elif c in "'\"`":
            j = _read_quoted(text, i)
            kind = "qatom" if c == "'" else "str"
            toks.append(Tok(kind, text[i:j], start, j, pre_ws, sl))
            line += text.count("\n", i, j)
            i = j
        elif c in "()[]{},|":
            toks.append(Tok("punct", c, start, i + 1, pre_ws, sl)); i += 1
        elif c in "!;":
            toks.append(Tok("solo", c, start, i + 1, pre_ws, sl)); i += 1
        elif c == "." and _end_ish(text, i + 1):
            toks.append(Tok("end", ".", start, i + 1, pre_ws, sl)); i += 1
        elif c in SYMBOL_CHARS:
            j = i
            while j < n and text[j] in SYMBOL_CHARS:
                if text[j] == "." and _end_ish(text, j + 1) and j > i:
                    break
                j += 1
            toks.append(Tok("sym", text[i:j], start, j, pre_ws, sl)); i = j
        else:
            raise ParseError(f"unexpected character {c!r} at line {line}")
        pre_ws = False
    return toks, comments


# ===========================================================================
# 2. Operator-precedence parser  (term AST = nested tuples)
#      ("num", text) ("var", name) ("str", raw) ("atom", raw)
#      ("list", [items], tail|None) ("curly", term) ("cmp", name, [args])
# ===========================================================================
INFIX_OPS = {}
for _p, _t, _names in [
    (1200, "xfx", [":-", "-->"]), (1100, "xfy", [";", "|"]),
    (1050, "xfy", ["->", "*->"]), (1000, "xfy", [","]), (990, "xfx", [":="]),
    (700, "xfx", ["=", "\\=", "==", "\\==", "@<", "@>", "@=<", "@>=", "=..",
                  "is", "=:=", "=\\=", "<", ">", "=<", ">=", ">:<", ":<", "as"]),
    (600, "xfy", [":"]), (500, "yfx", ["+", "-", "/\\", "\\/", "xor"]),
    (400, "yfx", ["*", "/", "//", "mod", "rdiv", "rem", "div", "<<", ">>", "divmod", "tdiv"]),
    (200, "xfx", ["**"]), (200, "xfy", ["^"]),
]:
    for _n in _names:
        INFIX_OPS[_n] = (_p, _t)

PREFIX_OPS = {":-": (1200, "fx"), "?-": (1200, "fx"), "\\+": (900, "fy"),
              "-": (200, "fy"), "+": (200, "fy"), "\\": (200, "fy"),
              "dynamic": (1150, "fx"), "discontiguous": (1150, "fx"),
              "initialization": (1150, "fx"), "table": (1150, "fx")}

ARITH_COMPARE = {"<", "=<", ">", ">=", "=:=", "=\\="}
# builtins whose numeric arguments are string/date PLUMBING, not legal constants
PLUMBING_CALLS = {"sub_atom", "sub_string", "atom_length", "string_length", "nth0", "nth1",
                  "date_time_stamp", "stamp_date_time", "date", "format_time", "atom_number",
                  "number_codes", "succ", "plus", "number_string", "term_to_atom"}
GENERIC_CONSTANT_NAMES = {"amount", "multiplier", "rate", "limit", "threshold", "cap", "percent",
                          "percentage", "factor", "ratio", "divisor", "maximum", "minimum"}
NUMERIC_WRAPPERS = {"rational", "float", "integer"}      # rational(0.5) is just the literal 0.5


def literal_number(t):
    """Text of a numeric literal, seeing through rational(N)/float(N)/integer(N); else None."""
    if t[0] == "num":
        return t[1]
    if t[0] == "cmp" and t[1] in NUMERIC_WRAPPERS and len(t[2]) == 1 and t[2][0][0] == "num":
        return t[2][0][1]
    return None
NO_SPACE_OPS = {":", "^", "**"}


class Parser:
    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self):
        tok = self.peek()
        if tok is None:
            raise ParseError("unexpected end of input")
        self.i += 1
        return tok

    def expect(self, text):
        tok = self.next()
        if tok.text != text or tok.kind not in ("punct", "end", "solo", "sym"):
            raise ParseError(f"expected {text!r} but found {tok.text!r} on line {tok.line}")

    def infix_name(self, tok):
        if tok is None:
            return None
        if tok.kind == "punct":
            return {",": ",", "|": ";"}.get(tok.text)
        if tok.kind in ("atom", "sym", "solo") and tok.text in INFIX_OPS:
            return tok.text
        return None

    def parse(self, maxp):
        left, lp = self.primary(maxp)
        while True:
            name = self.infix_name(self.peek())
            if name is None:
                break
            p, typ = INFIX_OPS[name]
            if p > maxp:
                break
            lmax = p if typ == "yfx" else p - 1
            rmax = p if typ == "xfy" else p - 1
            if lp > lmax:
                break
            self.next()
            right, _ = self.parse(rmax)
            left, lp = ("cmp", name, [left, right]), p
        return left, lp

    def _args(self):
        args = []
        while True:
            a, _ = self.parse(999)
            args.append(a)
            tok = self.next()
            if tok.text == ",":
                continue
            if tok.text == ")":
                return args
            raise ParseError(f"bad argument list near line {tok.line}")

    def primary(self, maxp):
        tok = self.next()
        k = tok.kind
        if k == "num":
            return ("num", tok.text), 0
        if k == "var":
            return ("var", tok.text), 0
        if k == "str":
            return ("str", tok.text), 0
        if k == "punct":
            if tok.text == "(":
                inner, _ = self.parse(1200)
                self.expect(")")
                return inner, 0
            if tok.text == "[":
                if self.peek() is not None and self.peek().text == "]":
                    self.next()
                    return ("atom", "[]"), 0
                items, tail = [], None
                while True:
                    it, _ = self.parse(999)
                    items.append(it)
                    sep = self.next()
                    if sep.text == ",":
                        continue
                    if sep.text == "|":
                        tail, _ = self.parse(999)
                        self.expect("]")
                        break
                    if sep.text == "]":
                        break
                    raise ParseError(f"bad list near line {sep.line}")
                return ("list", items, tail), 0
            if tok.text == "{":
                inner, _ = self.parse(1200)
                self.expect("}")
                return ("curly", inner), 0
            raise ParseError(f"unexpected {tok.text!r} on line {tok.line}")
        if k in ("atom", "qatom", "sym", "solo"):
            name, nxt = tok.text, self.peek()
            if nxt is not None and nxt.kind == "punct" and nxt.text == "(" and not nxt.pre_ws:
                self.next()
                after = self.peek()
                if after is not None and after.kind == "punct" and after.text == ")":   # foo()
                    self.next()
                    return ("cmp", name, []), 0
                return ("cmp", name, self._args()), 0
            if k == "sym" and name in ("-", "+") and nxt is not None and nxt.kind == "num" and not nxt.pre_ws:
                self.next()
                return ("num", ("-" if name == "-" else "") + nxt.text), 0
            if k != "qatom" and name in PREFIX_OPS:
                terminator = (nxt is None or nxt.kind == "end"
                              or (nxt.kind == "punct" and nxt.text in ")]},|")
                              or (nxt.kind in ("sym", "atom") and nxt.text in INFIX_OPS
                                  and nxt.text not in PREFIX_OPS))
                if not terminator:
                    p, typ = PREFIX_OPS[name]
                    p = min(p, maxp)
                    arg, _ = self.parse(p if typ == "fy" else p - 1)
                    return ("cmp", name, [arg]), p
            return ("atom", name), 0
        raise ParseError(f"unexpected token {tok.text!r} on line {tok.line}")


# ===========================================================================
# 3. Term / goal rendering
# ===========================================================================
def term_priority(t) -> int:
    if t[0] == "cmp":
        name, args = t[1], t[2]
        if len(args) == 2 and name in INFIX_OPS:
            return INFIX_OPS[name][0]
        if len(args) == 1 and name in PREFIX_OPS:
            return PREFIX_OPS[name][0]
    return 0


def render_term(t, maxp: int = 1200) -> str:
    s = _render_term(t)
    return f"({s})" if term_priority(t) > maxp else s


def _render_term(t) -> str:
    k = t[0]
    if k in ("num", "var", "str", "atom"):
        return t[1]
    if k == "list":
        body = ", ".join(render_term(x, 999) for x in t[1])
        return f"[{body}" + (f" | {render_term(t[2], 999)}" if t[2] else "") + "]"
    if k == "curly":
        return "{" + render_term(t[1]) + "}"
    name, args = t[1], t[2]
    if len(args) == 2 and name in INFIX_OPS:
        p, typ = INFIX_OPS[name]
        l = render_term(args[0], p if typ == "yfx" else p - 1)
        r = render_term(args[1], p if typ == "xfy" else p - 1)
        if name == ",":
            return f"{l}, {r}"
        if name in NO_SPACE_OPS:
            return f"{l}{name}{r}"
        return f"{l} {name} {r}"
    if len(args) == 1 and name in PREFIX_OPS:
        p, typ = PREFIX_OPS[name]
        a = render_term(args[0], p if typ == "fy" else p - 1)
        return f"{name}{a}" if name in ("-", "+", "\\") else f"{name} {a}"
    return f"{name}(" + ", ".join(render_term(a, 999) for a in args) + ")"


# ---- logic tree: ('and',[..]) ('or',[..]) ('not',x) ('call',term) ('true',)
META_GOAL_ARGS = {("findall", 3): (1,), ("findall", 4): (1,), ("forall", 2): (0, 1),
                  ("aggregate_all", 3): (1,), ("aggregate_all", 4): (2,),
                  ("bagof", 3): (1,), ("setof", 3): (1,), ("once", 1): (0,),
                  ("ignore", 1): (0,), ("call", 1): (0,)}


def mk_and(items):
    flat = []
    for x in items:
        if x[0] == "and":
            flat.extend(x[1])
        elif x[0] != "true":
            flat.append(x)
    if not flat:
        return ("true",)
    return flat[0] if len(flat) == 1 else ("and", flat)


def mk_or(items):
    flat = []
    for x in items:
        flat.extend(x[1] if x[0] == "or" else [x])
    return flat[0] if len(flat) == 1 else ("or", flat)


def mk_not(x):
    return x[1] if x[0] == "not" else ("not", x)      # NOT NOT x  ==  x


ITE_MODE = "keyword"      # "keyword": (IF c THEN t ELSE e)   |   "expand": ((c AND t) OR (NOT c AND e))


def to_logic(g):
    if g[0] == "atom" and g[1] in ("true", "!"):
        return ("true",)
    if g[0] == "cmp":
        name, args = g[1], g[2]
        if name == "," and len(args) == 2:
            return mk_and([to_logic(args[0]), to_logic(args[1])])
        if name in (";", "|") and len(args) == 2:
            l, r = args
            if l[0] == "cmp" and l[1] in ("->", "*->") and len(l[2]) == 2:      # if-then-else
                c, t = to_logic(l[2][0]), to_logic(l[2][1])
                e = to_logic(r)
                if ITE_MODE == "keyword":
                    return ("ite", c, t, e)
                return mk_or([mk_and([c, t]), mk_and([mk_not(c), e])])
            return mk_or([to_logic(l), to_logic(r)])
        if name in ("->", "*->") and len(args) == 2:                              # no else
            return mk_and([to_logic(args[0]), to_logic(args[1])])
        if name in ("\\+", "not") and len(args) == 1:
            return mk_not(to_logic(args[0]))
    return ("call", g)


def render_logic(n) -> str:
    k = n[0]
    if k == "call":
        return render_call(n[1])
    if k == "true":
        return "true"
    if k == "not":
        return f"NOT {render_logic(n[1])}"
    if k == "ite":
        return f"(IF {render_logic(n[1])} THEN {render_logic(n[2])} ELSE {render_logic(n[3])})"
    sep = " AND " if k == "and" else " OR "
    return "(" + sep.join(render_logic(x) for x in n[1]) + ")"


PRETTY_WIDTH = 0          # >0: lay nested groups out over several lines when longer than this


def render_pretty(n, depth: int = 0) -> str:
    """Same text as render_logic, but a group longer than PRETTY_WIDTH characters is
    broken over indented lines (one conjunct / disjunct per line)."""
    flat = render_logic(n)
    if PRETTY_WIDTH <= 0 or len(flat) <= PRETTY_WIDTH or n[0] in ("call", "true"):
        return flat
    pad, close = "  " * (depth + 1), "  " * depth
    if n[0] == "not":
        return "NOT " + render_pretty(n[1], depth)
    if n[0] in ("and", "or"):
        sep = f"\n{pad}{'AND' if n[0] == 'and' else 'OR'} "
        return "(\n" + pad + sep.join(render_pretty(x, depth + 1) for x in n[1]) + "\n" + close + ")"
    return (f"(IF {render_pretty(n[1], depth + 1)}\n{pad}THEN {render_pretty(n[2], depth + 1)}"
            f"\n{pad}ELSE {render_pretty(n[3], depth + 1)})")


def render_call(term) -> str:
    if term[0] == "cmp":
        goal_idx = META_GOAL_ARGS.get((term[1], len(term[2])))
        if goal_idx:
            parts = []
            for i, a in enumerate(term[2]):
                if i in goal_idx:
                    s = render_logic(to_logic(a))
                    parts.append(s if s.startswith(("(", "NOT ")) or a[0] != "cmp" or a[1] not in (",", ";") else f"({s})")
                else:
                    parts.append(render_term(a, 999))
            return f"{term[1]}(" + ", ".join(parts) + ")"
    return render_term(term, 999)


def conditions_from_body(body):
    """Top-level conjuncts of a body -> list of condition strings."""
    logic = to_logic(body)
    if logic[0] == "true":
        return [], logic
    items = logic[1] if logic[0] == "and" else [logic]
    return [render_pretty(x) for x in items], logic


# ===========================================================================
# 4. Constants
# ===========================================================================
def _num_value(text: str):
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def _fmt_value(v: Fraction) -> str:
    return str(int(v)) if v.denominator == 1 else repr(float(v))


def prolog_round(x: Fraction) -> int:
    return int((x + Fraction(1, 2)).__floor__()) if x >= 0 else -int((-x + Fraction(1, 2)).__floor__())


def evaluate(e, env: dict):
    """Safe evaluator for the arithmetic subset used by constant lookups."""
    k = e[0]
    if k == "num":
        return _num_value(e[1])
    if k == "var":
        return env.get(e[1])
    if k != "cmp":
        return None
    name, a = e[1], [evaluate(x, env) for x in e[2]]
    if any(x is None for x in a):
        return None
    try:
        if len(a) == 2:
            x, y = a
            return {"+": lambda: x + y, "-": lambda: x - y, "*": lambda: x * y,
                    "/": lambda: x / y, "rdiv": lambda: x / y,
                    "//": lambda: Fraction(int(x / y)), "mod": lambda: x - y * (x / y).__floor__(),
                    "min": lambda: min(x, y), "max": lambda: max(x, y)}[name]()
        if len(a) == 1:
            x = a[0]
            return {"-": lambda: -x, "+": lambda: x, "abs": lambda: abs(x),
                    "round": lambda: Fraction(prolog_round(x)), "floor": lambda: Fraction(x.__floor__()),
                    "ceiling": lambda: Fraction(x.__ceil__()), "truncate": lambda: Fraction(int(x)),
                    "integer": lambda: Fraction(prolog_round(x))}[name]()
    except (KeyError, ZeroDivisionError):
        return None
    return None


def _literal_key(t):
    if t[0] == "num":
        return t[1]
    if t[0] in ("str", "atom"):
        return t[1].strip("\"'")
    return None


def build_lookup_tables(clauses_by_pred: dict) -> dict:
    """{pred: {key: value-string}} for every pred whose clauses are ALL
    p(<literal>, V) :- [lookup calls,] V is <arithmetic>."""
    resolved, values = {}, {}
    for _ in range(len(clauses_by_pred) + 1):
        progress = False
        for pred, clauses in clauses_by_pred.items():
            if pred in resolved:
                continue
            table, ok = {}, True
            for cl in clauses:
                if cl.head is None or cl.head[0] != "cmp" or len(cl.head[2]) != 2 or cl.body is None:
                    ok = False; break
                key = _literal_key(cl.head[2][0])
                out = cl.head[2][1]
                if key is None or out[0] != "var":
                    ok = False; break
                goals = []
                g = cl.body
                while g[0] == "cmp" and g[1] == "," and len(g[2]) == 2:
                    goals.append(g[2][0]); g = g[2][1]
                goals.append(g)
                env = {}
                for sub in goals[:-1]:
                    if not (sub[0] == "cmp" and len(sub[2]) == 2 and sub[2][1][0] == "var"):
                        ok = False; break
                    sk = _literal_key(sub[2][0])
                    known = {**values, pred: {k: v for k, v in table.items()}}
                    if sub[1] not in known or sk not in known[sub[1]]:
                        ok = False; break
                    env[sub[2][1][1]] = known[sub[1]][sk]
                if not ok:
                    break
                last = goals[-1]
                if not (last[0] == "cmp" and last[1] == "is" and last[2][0] == out):
                    ok = False; break
                v = evaluate(last[2][1], env)
                if v is None:
                    ok = False; break
                table[key] = v
            if ok and table:
                values[pred] = table
                resolved[pred] = {k: _fmt_value(v) for k, v in table.items()}
                progress = True
        if not progress:
            break
    return resolved


OFFSET_ROLES = {"addend", "subtrahend", "minuend"}
VAGUE_ROLES = {"value", "addend", "subtrahend", "minuend"}


def ground_kind(num_text: str, span: str):
    """What does the statute call this number?  Looks the number up in the rule's
    own supporting_span:  $4,400 -> amount,  28% -> rate,  age 65 -> age,
    '10 days' -> days.  None when the span does not say."""
    v = _num_value(num_text)
    if v is None or not span:
        return None
    forms = set()
    if v.denominator == 1:
        forms |= {f"{int(v):,}", str(int(v))}
    forms |= {f"{float(v):,.2f}", f"{float(v):,.2f}".rstrip("0").rstrip(".")}
    alt = "|".join(sorted((re.escape(f) for f in forms), key=len, reverse=True))
    num = rf"(?<![\d,.])(?:{alt})(?![\d]|,\d)"
    if re.search(rf"\$\s?{num}", span):
        return "amount"
    pct = v * 100
    if pct.denominator == 1 and re.search(rf"(?<![\d.]){int(pct)}\s?(?:%|percent)", span):
        return "rate"
    if v.denominator == 1:
        n = int(v)
        if re.search(rf"\bage(?:\s+of)?\s+{n}\b|\b{n}\s+years?\s+of\s+age", span, re.I):
            return "age"
        for unit in ("days", "months", "years", "weeks", "quarters"):
            if re.search(rf"(?<![\d,.]){n}\s+(?:calendar\s+)?{unit[:-1]}s?\b", span, re.I):
                return unit
    return None


class Constants:
    """Collects numbers by ROLE, then names them (see module docstring)."""

    def __init__(self, lookups):
        self.lookups = lookups
        self.bounds = []        # (dir, text)
        self.roles = {}         # role -> [text,...]   (insertion ordered)
        self.named = {}         # fully named (lookups, between, ...)

    def add_role(self, role, text):
        lst = self.roles.setdefault(role, [])
        if text not in lst:
            lst.append(text)

    def add_bound(self, d, text):
        if (d, text) not in self.bounds:
            self.bounds.append((d, text))

    def arith(self, e, resvar=None, parent=None, side=None, grand=None):
        k = e[0]
        if k == "num":
            self.add_role(self._role(e[1], resvar, parent, side, grand), e[1])
        elif k == "cmp":
            for idx, a in enumerate(e[2]):
                self.arith(a, resvar, e[1], "L" if idx == 0 else "R", parent)

    @staticmethod
    def var_role(varname):
        """Name a bare 'X is N' / 'X = N' constant after X only when X is a
        self-explanatory word (Amount1 -> amount, Multiplier -> multiplier).
        Author abbreviations (Bassd, Standed) and flags (Count1) become 'value'
        rather than a misleading or cryptic key."""
        name = re.sub(r"[\d_]+$", "", (varname or "").lower())
        if name in GENERIC_CONSTANT_NAMES:
            return name
        last = name.rsplit("_", 1)[-1]                  # exemption_amount -> amount
        return last if "_" in name and last in GENERIC_CONSTANT_NAMES else "value"

    @staticmethod
    def _role(text, resvar, parent, side, grand):
        if parent is None or parent in ("round", "floor", "ceiling", "truncate", "integer", "abs") and grand is None:
            return Constants.var_role(resvar)
        v = _num_value(text)
        if parent == "*":
            return "rate" if v is not None and 0 < v < 1 else "multiplier"
        if parent == "+":
            return "base_amount" if side == "L" else "addend"
        if parent == "-":
            return ("excess_over" if grand == "*" else "subtrahend") if side == "R" else "minuend"
        if parent in ("/", "//", "rdiv", "div"):
            return "divisor" if side == "R" else "dividend"
        if parent == "max":
            return "minimum"
        if parent == "min":
            return "maximum"
        if parent in ("**", "^"):
            return "exponent" if side == "R" else "base"
        if parent in ("mod", "rem"):
            return "modulus"
        return "value"

    def leaf(self, term):
        if term[0] != "cmp":
            return
        name, args = term[1], term[2]
        if name in ARITH_COMPARE and len(args) == 2:
            l, r = args
            ln, rn = literal_number(l), literal_number(r)
            if rn is not None and ln is None:
                self.add_bound("hi" if name in ("<", "=<") else "lo" if name in (">", ">=") else "eq", rn)
            elif ln is not None and rn is None:
                self.add_bound("lo" if name in ("<", "=<") else "hi" if name in (">", ">=") else "eq", ln)
            else:
                self.arith(l); self.arith(r)
        elif name == "is" and len(args) == 2:
            self.arith(args[1], args[0][1] if args[0][0] == "var" else None)
        elif name in ("=", "==", "\\==", "=:=") and len(args) == 2:
            for a, b in ((args[0], args[1]), (args[1], args[0])):
                if a[0] == "num" and b[0] == "var":
                    self.add_role(self.var_role(b[1]), a[1]); break
        elif name == "between" and len(args) == 3:
            if args[0][0] == "num":
                self.add_role("range_start", args[0][1])
            if args[1][0] == "num":
                self.add_role("range_end", args[1][1])
        else:
            if name in self.lookups and len(args) == 2:
                key = _literal_key(args[0])
                if key in self.lookups[name]:
                    self.named[f"{name}_{key}"] = self.lookups[name][key]
            elif (name, len(args)) not in META_GOAL_ARGS and name not in PLUMBING_CALLS:
                nums = [(i, a[1]) for i, a in enumerate(args) if a[0] == "num"]
                for i, text in nums:
                    self.add_role(name if len(nums) == 1 else f"{name}_arg{i + 1}", text)

    def walk(self, logic):
        k = logic[0]
        if k == "call":
            term = logic[1]
            self.leaf(term)
            idx = META_GOAL_ARGS.get((term[1], len(term[2]))) if term[0] == "cmp" else None
            for i in idx or ():
                self.walk(to_logic(term[2][i]))
        elif k == "not":
            self.walk(logic[1])
        elif k == "ite":
            for x in logic[1:]:
                self.walk(x)
        elif k in ("and", "or"):
            for x in logic[1]:
                self.walk(x)

    def result(self, span: str = "") -> dict:
        # (1) structural +/-1 offsets ("preceding year" = Y - 1) are not legal constants
        # (2) vague arithmetic names are replaced by what the STATUTE SPAN calls the number
        roles = {}
        for role, vals in self.roles.items():
            for v in vals:
                if role in OFFSET_ROLES and _num_value(v) == 1:
                    continue
                if role in VAGUE_ROLES:
                    role_v = ground_kind(v, span) or role
                else:
                    role_v = role
                lst = roles.setdefault(role_v, [])
                if v not in lst:
                    lst.append(v)
        out = {}
        lo = [t for d, t in self.bounds if d == "lo"]
        hi = [t for d, t in self.bounds if d == "hi"]
        eq = [t for d, t in self.bounds if d == "eq"]
        if len(self.bounds) == 1:
            out["threshold"] = self.bounds[0][1]
        else:
            for label, vals in (("threshold_low", lo), ("threshold_high", hi), ("threshold_equal", eq)):
                for i, v in enumerate(vals, 1):
                    out[label if len(vals) == 1 else f"{label}_{i}"] = v
        for role, vals in roles.items():
            for i, v in enumerate(vals, 1):
                out[role if len(vals) == 1 else f"{role}_{i}"] = v
        out.update(self.named)
        return out


# ===========================================================================
# 5. Clauses
# ===========================================================================
class Clause:
    def __init__(self):
        self.term = self.head = self.body = None
        self.start = self.end = 0
        self.first_line = 0
        self.pred, self.arity = "", 0
        self.span = ""
        self.span_source = "none"
        self.blocks = []
        self.source_file = ""
        self.clean_src = ""
        self.error = None


def _clean_source(text, start, end, comments) -> str:
    """Original clause text with every comment removed, blank lines dropped."""
    out, pos = [], start
    for c in comments:
        if c.end <= start or c.start >= end:
            continue
        out.append(text[pos:c.start]); pos = c.end
    out.append(text[pos:end])
    lines = [ln.rstrip() for ln in "".join(out).replace("\t", "    ").split("\n")]
    return "\n".join(ln for ln in lines if ln.strip())


_STRIP_MARK = re.compile(r"^(/\*+|%+)\s*|\s*\*/$")
_NOT_STATUTE = re.compile(r"[A-Za-z0-9]_[A-Za-z0-9]|:-")      # snake_case identifier / Prolog neck = code or dev note


def _comment_blocks(prev_end, start, first_line, comments):
    """Own-line comment blocks between the previous clause and this one, in order.
    Each: {"text", "adjacent"}.  'adjacent' = touches the clause (or is separated
    from it by exactly ONE blank line).  Lines that are commented-out code or
    author notes are removed:
      * a line mentioning a snake_case identifier / ':-'  (%s151_c_applies(Taxp,...).)
      * inside one block, lines whose style differs from the block's first line
        ("%text" = statute, "% text" = author note appended under it)."""
    own = sorted((c for c in comments if prev_end <= c.start < start and c.own_line), key=lambda c: c.start)
    groups = []
    for c in own:
        if groups and c.line == groups[-1][-1].end_line + 1:
            groups[-1].append(c)
        else:
            groups.append([c])
    style = lambda c: bool(re.match(r"%+[ \t]", c.text))
    blocks = []
    for g in groups:
        keep = [c for c in g if style(c) == style(g[0])]
        texts = [_STRIP_MARK.sub("", c.text).strip() for c in keep]
        texts = [t for t in texts if t and not _NOT_STATUTE.search(t)]
        if texts:
            blocks.append({"text": " ".join(texts), "end_line": g[-1].end_line})
    for i, b in enumerate(blocks):
        gap = first_line - b["end_line"]
        b["adjacent"] = (i == len(blocks) - 1) and gap in (1, 2)
    return blocks


def _words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def statute_similarity(text: str, statute: str) -> float:
    """Share of the comment's words found, in order, in the unit's statute text."""
    from difflib import SequenceMatcher
    bw, sw = _words(text), _words(statute)
    if not bw or not sw:
        return 0.0
    sm = SequenceMatcher(None, bw, sw, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) / len(bw)


SPAN_MIN_SIMILARITY = 0.7


def build_span(blocks, statute: str | None) -> str:
    """supporting_span = every statute comment block above the clause, in order
    (so the chapeau 'There is hereby imposed ... of-' travels with '(1) every
    married individual ...').  The block touching the clause is always kept; an
    EARLIER block must also match the unit's statute_text (when there is one)."""
    kept = []
    for b in blocks:
        if b["adjacent"] or not statute or statute_similarity(b["text"], statute) >= SPAN_MIN_SIMILARITY:
            kept.append(b["text"])
    return " ".join(kept)


def parse_prolog(text: str, source_file: str = "", use_spans: bool = True, statutes: dict | None = None):
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    toks, comments = tokenize(text)
    clauses, i, prev_end = [], 0, 0
    while i < len(toks):
        j = i
        while j < len(toks) and toks[j].kind != "end":
            j += 1
        if j >= len(toks):                      # trailing garbage without final '.'
            break
        cl = Clause()
        cl.source_file = source_file
        cl.start, cl.end, cl.first_line = toks[i].start, toks[j].end, toks[i].line
        cl.clean_src = _clean_source(text, cl.start, cl.end, comments)
        cl.blocks = _comment_blocks(prev_end, cl.start, toks[i].line, comments) if use_spans else []
        try:
            p = Parser(toks[i:j + 1])
            term, _ = p.parse(1200)
            p.expect(".")
            if p.peek() is not None:
                raise ParseError("tokens after clause end")
            cl.term = term
            if term[0] == "cmp" and term[1] == ":-" and len(term[2]) == 2:
                cl.head, cl.body = term[2]
            elif term[0] == "cmp" and term[1] in (":-", "?-") and len(term[2]) == 1:
                cl.error = "directive"           # not a rule
            else:
                cl.head, cl.body = term, None
            if cl.head is not None:
                if cl.head[0] == "cmp":
                    cl.pred, cl.arity = cl.head[1], len(cl.head[2])
                elif cl.head[0] == "atom":
                    cl.pred, cl.arity = cl.head[1], 0
                else:
                    cl.error = f"head is not callable: {render_term(cl.head)}"
        except ParseError as e:
            cl.error = str(e)
            m = re.match(r"\s*([a-z]\w*)", cl.clean_src)
            cl.pred = m.group(1) if m else ""
        clauses.append(cl)
        prev_end, i = cl.end, j + 1
    if not use_spans:
        return clauses
    for cl in clauses:                                  # pred is known now -> unit -> statute_text
        statute = (statutes or {}).get(predicate_to_unit_id(cl.pred) or "")
        cl.span = build_span(cl.blocks, statute)
        cl.span_source = "comment" if cl.span else "none"
    _inherit_spans(clauses)
    return clauses


def _inherit_spans(clauses):
    """A clause with no statute comment of its own borrows, in this order:
       1. the span of the previous clause of the SAME predicate (amount/2's clauses)
       2. the span of its parent PARAGRAPH predicate   (s3306_a_1_A -> s3306_a_1)
       3. the span of its first child predicate         (s151_b -> s151_b_applies)
       4. the span of a bare subsection predicate       (s7703_b_3 -> s7703_b)
    and says so in span_source, so borrowed spans can be filtered out."""
    own = {}
    for cl in clauses:
        if cl.span_source == "comment" and cl.pred:
            own.setdefault(cl.pred, cl)
    last = {}
    for cl in clauses:
        if cl.span_source == "comment":
            last[cl.pred] = cl
            continue
        if cl.head is None or not cl.pred:
            continue
        donor, how = last.get(cl.pred), "same_predicate"
        parts = cl.pred.split("_")
        ancestors = ["_".join(parts[:n]) for n in range(len(parts) - 1, 1, -1)]
        if donor is None:                               # a real paragraph: s3306_a_1_A -> s3306_a_1
            for anc in ancestors:
                if anc in own and anc.count("_") >= 2:
                    donor, how = own[anc], "parent_predicate"
                    break
        if donor is None:                               # s151_b -> s151_b_applies
            for name, c in own.items():
                if name.startswith(cl.pred + "_"):
                    donor, how = c, "child_predicate"
                    break
        if donor is None:                               # last resort: a bare subsection heading, s3306_a
            for anc in ancestors:
                if anc in own:
                    donor, how = own[anc], "parent_predicate"
                    break
        if donor is not None:
            cl.span, cl.span_source = donor.span, f"{how}:{donor.pred}"


def clause_to_rule(cl: Clause, lookups: dict) -> dict:
    """One Prolog clause -> one LLM-schema rule dict (without rule_id)."""
    if cl.error == "directive":
        return {}
    if cl.error:                                    # unparseable: keep the text, flag it
        head_txt, _, body_txt = cl.clean_src.partition(":-")
        conditions = [re.sub(r"\s+", " ", body_txt).strip().rstrip(".")] if body_txt.strip() else []
        conclusion, constants = re.sub(r"\s+", " ", head_txt).strip().rstrip("."), {}
    else:
        conclusion = render_term(cl.head, 999)
        if cl.body is None:
            conditions, logic = [], ("true",)
        else:
            conditions, logic = conditions_from_body(cl.body)
        consts = Constants(lookups)
        consts.walk(logic)
        for idx, a in enumerate(cl.head[2] if cl.head[0] == "cmp" else []):
            if a[0] == "num":
                consts.add_role(f"head_arg{idx + 1}", a[1])
        constants = consts.result(cl.span)
    rule = {
        "conditions": conditions,
        "conclusion": conclusion,
        "constants": constants,
        "supporting_span": cl.span,
        "span_source": cl.span_source,
        "predicate": f"{cl.pred}/{cl.arity}" if cl.head is not None else f"{cl.pred}/?",
        "source": SOURCE_TAG,
        "source_file": cl.source_file,
    }
    if KEEP_PROLOG:
        rule["prolog"] = cl.clean_src
    if cl.error:
        rule["parse_warning"] = cl.error
    return rule


# ===========================================================================
# 6. Unit mapping (unchanged conventions)
# ===========================================================================
SECTION_LETTER_PATTERN = re.compile(r"^s(\d+[A-Za-z]*)_([a-z])(?:_.*)?$")
SECTION_ONLY_PATTERN = re.compile(r"^s(\d+[A-Za-z]*)$")
SECTION_PREFIX_PATTERN = re.compile(r"^s(\d+[A-Za-z]*)")
SECTION_LETTER_UNIT_PATTERN = re.compile(r"^section_(\d+[A-Za-z]*)_([a-z])$")
FULL_UNIT_PATTERN = re.compile(r"^section_(\d+[A-Za-z]*)_full$")


def predicate_to_unit_id(pred: str):
    m = SECTION_LETTER_PATTERN.match(pred)
    if m:
        return f"section_{m.group(1)}_{m.group(2)}"
    m = SECTION_ONLY_PATTERN.match(pred)
    if m:
        return f"section_{m.group(1)}_full"
    m = SECTION_PREFIX_PATTERN.match(pred)
    if m:
        return f"section_{m.group(1)}_full"
    return None


# ===========================================================================
# 7. Driver
# ===========================================================================
def load_sections(path: Path) -> dict:
    if path.exists():
        try:
            return {u["unit_id"]: u for u in json.loads(path.read_text(encoding="utf-8"))}
        except Exception as e:                       # noqa: BLE001
            print(f"WARNING: could not read {path}: {e}")
    return {}


def collect(pl_files, use_spans=True, statutes=None):
    all_clauses = []
    for f in pl_files:
        all_clauses.extend(parse_prolog(f.read_text(encoding="utf-8-sig"), f.name, use_spans, statutes))
    return all_clauses


def build_units(all_clauses):
    by_pred = {}
    for cl in all_clauses:
        if cl.head is not None and not cl.error:
            by_pred.setdefault(cl.pred, []).append(cl)
    # only helpers (non s<digits>) are evaluated as constant lookups
    helper_preds = {p: c for p, c in by_pred.items() if predicate_to_unit_id(p) is None}
    lookups = build_lookup_tables(helper_preds)

    units, helpers, skipped = {}, {}, []
    for cl in all_clauses:
        if cl.error == "directive" or (cl.head is None and not cl.error):
            continue
        rule = clause_to_rule(cl, lookups)
        if not rule:
            skipped.append((cl.source_file, cl.first_line, cl.error))
            continue
        uid = predicate_to_unit_id(cl.pred)
        (units.setdefault(uid, []) if uid else helpers.setdefault(cl.source_file, [])).append(rule)
    return units, helpers, lookups, skipped


def number_rules(unit_id, rules):
    out = []
    for n, r in enumerate(rules, 1):
        out.append({"rule_id": RULE_ID_TEMPLATE.format(unit_id=unit_id, n=n), **r})
    return out


def unit_record(unit_id, rules, sections):
    meta = sections.get(unit_id, {})
    m = re.match(r"^section_(\d+[A-Za-z]*)", unit_id)
    return {
        "unit_id": unit_id,
        "section_id": meta.get("section_id") or (f"section_{m.group(1)}" if m else ""),
        "unit_label": meta.get("unit_label", ""),
        "statute_text": meta.get("statute_text", ""),
        "source": SOURCE_TAG,
        "rules": number_rules(unit_id, rules),
    }


def orphan_comment_text(text: str) -> str:
    """Statute text typed as comments AFTER the last clause of a file (no clause follows it)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    toks, comments = tokenize(text)
    last_end = max((t.end for t in toks if t.kind == "end"), default=0)
    return " ".join(b["text"] for b in _comment_blocks(last_end, len(text) + 1, 10 ** 9, comments))


def _called_names(t, acc: set):
    if t[0] == "cmp":
        acc.add(t[1])
        for a in t[2]:
            _called_names(a, acc)


def build_empty_units(files, all_clauses, units: dict, sections: dict) -> dict:
    """A unit that sara_sections.json defines but the Prolog has no clause for becomes an
    explicit EMPTY gold unit -- never an invented rule.  If the unit's statute text survives
    as a bare trailing comment, say where, and which clauses implement it implicitly
    (clauses that call s<N>(...) when the text is a cross-reference to 'section N')."""
    orphans = {f.name: orphan_comment_text(f.read_text(encoding="utf-8-sig")) for f in files}
    out = {}
    for uid, meta in sections.items():
        if uid in units:
            continue
        reason = "The Prolog has neither a clause nor a comment for this unit."
        scored = [(statute_similarity(o, meta.get("statute_text", "")), name, o) for name, o in orphans.items() if o]
        best = max(scored, default=None)
        if best and best[0] >= SPAN_MIN_SIMILARITY:
            _, fname, comment = best
            reason = (f"The Prolog has no clause for this unit: {fname} ends with its statute text as a bare "
                      f"comment and no predicate follows it, so there is no rule to extract.")
            ref = re.search(r"\bsection\s+(\d+[A-Za-z]*)", comment)
            if ref:
                callee, callers = f"s{ref.group(1)}", []
                for cl in all_clauses:
                    if cl.source_file == fname and cl.body is not None and not cl.error:
                        names = set()
                        _called_names(cl.body, names)
                        if callee in names:
                            callers.append(f"{cl.pred}/{cl.arity}")
                if callers:
                    reason += (f" It is a cross-reference to section {ref.group(1)}, applied implicitly by the "
                               f"clauses that call {callee}(...): {', '.join(callers)}.")
        rec = unit_record(uid, [], sections)
        rec["no_rules_reason"] = reason
        out[uid] = rec
    return out


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:      # LF on Windows too
        fh.write(json.dumps(obj, indent=2, ensure_ascii=False))



# ===========================================================================
# 8. Self-verification  (python extract_sara_gold_rules_from_prolog.py --verify)
# ===========================================================================
_STRING_LIT = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'')


def rendered_to_prolog(text: str) -> str:
    """Rendered condition text -> Prolog syntax (AND , / OR ; / NOT \\+ / IF-THEN-ELSE ->;)."""
    text = re.sub(r"\s+", " ", text)
    return (text.replace("(IF ", "(").replace(" THEN ", " -> ").replace(" ELSE ", " ; ")
                .replace(" AND ", ", ").replace(" OR ", "; ").replace("NOT ", "\\+ "))


def _prolog_eval(t, a):
    """Truth value of a goal tree under an assignment of its leaf goals (Prolog semantics)."""
    if t[0] == "atom" and t[1] in ("true", "!"):
        return True
    if t[0] == "cmp":
        n, args = t[1], t[2]
        if n == "," and len(args) == 2:
            return _prolog_eval(args[0], a) and _prolog_eval(args[1], a)
        if n in (";", "|") and len(args) == 2:
            l, r = args
            if l[0] == "cmp" and l[1] in ("->", "*->") and len(l[2]) == 2:
                return _prolog_eval(l[2][1], a) if _prolog_eval(l[2][0], a) else _prolog_eval(r, a)
            return _prolog_eval(l, a) or _prolog_eval(r, a)
        if n in ("->", "*->") and len(args) == 2:
            return _prolog_eval(args[0], a) and _prolog_eval(args[1], a)
        if n in ("\\+", "not") and len(args) == 1:
            return not _prolog_eval(args[0], a)
    return a[render_term(t, 999)]


def _prolog_leaves(t, acc):
    if t[0] == "atom" and t[1] in ("true", "!"):
        return
    if t[0] == "cmp":
        n, args = t[1], t[2]
        if n in (",", ";", "|", "->", "*->") and len(args) == 2:
            _prolog_leaves(args[0], acc); _prolog_leaves(args[1], acc); return
        if n in ("\\+", "not") and len(args) == 1:
            _prolog_leaves(args[0], acc); return
    acc.add(render_term(t, 999))


def _parse_one(text: str):
    toks, _ = tokenize(text)
    p = Parser(toks)
    t, _ = p.parse(1200)
    return t


def verify(all_clauses, lookups, statutes, samples: int = 4000):
    import itertools
    import random
    rng = random.Random(0)
    fails, lines = [], []
    n = n_equiv = n_exh = n_strip = n_lit = n_lit_cov = n_skipped_lit = 0
    span_stats = {}
    spans_checked = spans_ok = 0
    for cl in all_clauses:
        if cl.error == "directive" or cl.head is None:
            continue
        n += 1
        rule = clause_to_rule(cl, lookups)
        tag = f"{cl.source_file}:{cl.first_line} {cl.pred}/{cl.arity}"
        # (1) comment-free source reads back to the SAME term
        try:
            if _parse_one(cl.clean_src) != cl.term:
                fails.append(f"{tag}: comment-stripped source parses differently")
            else:
                n_strip += 1
        except ParseError as e:
            fails.append(f"{tag}: comment-stripped source does not parse ({e})")
        # (2) no comment markers outside string literals
        for field, text in (("conclusion", rule["conclusion"]), ("comment-stripped source", cl.clean_src)):
            if re.search(r"%|/\*", _STRING_LIT.sub("", text)):
                fails.append(f"{tag}: comment marker in {field}")
        if any(re.search(r"%|/\*", _STRING_LIT.sub("", c)) for c in rule["conditions"]):
            fails.append(f"{tag}: comment marker in conditions")
        # (3) conditions + conclusion are logically equivalent to the original clause
        if cl.body is not None:
            try:
                text = rule["conclusion"] + (" :- " + ", ".join(rendered_to_prolog(c) for c in rule["conditions"])
                                             if rule["conditions"] else "") + "."
                new = _parse_one(text)
                nhead, nbody = (new[2][0], new[2][1]) if new[0] == "cmp" and new[1] == ":-" else (new, None)
                if render_term(nhead, 999) != render_term(cl.head, 999):
                    fails.append(f"{tag}: head differs")
                elif nbody is None:
                    if to_logic(cl.body) != ("true",):
                        fails.append(f"{tag}: body lost")
                    else:
                        n_equiv += 1
                else:
                    la, lb = set(), set()
                    _prolog_leaves(cl.body, la); _prolog_leaves(nbody, lb)
                    if la != lb:
                        fails.append(f"{tag}: goals differ {sorted(la ^ lb)[:2]}")
                    else:
                        leaves = sorted(la)
                        exhaustive = len(leaves) <= 12
                        it = (itertools.product([False, True], repeat=len(leaves)) if exhaustive else
                              (tuple(rng.random() < 0.5 for _ in leaves) for _ in range(samples)))
                        ok = all(_prolog_eval(cl.body, dict(zip(leaves, v))) == _prolog_eval(nbody, dict(zip(leaves, v)))
                                 for v in it)
                        if ok:
                            n_equiv += 1
                            n_exh += exhaustive
                        else:
                            fails.append(f"{tag}: NOT logically equivalent to the Prolog body")
            except (ParseError, KeyError) as e:
                fails.append(f"{tag}: could not re-read rendered rule ({e})")
        else:
            n_equiv += 1
        # (4) every constant is a literal of the clause (or a resolved lookup); count structural exclusions
        toks, _ = tokenize(cl.clean_src)
        lits = {_num_value(t.text) for t in toks if t.kind == "num"}
        for k, v in rule["constants"].items():
            fv = _num_value(v)
            if fv is not None and fv not in lits and not any(k == f"{p}_{key}" for p, t in lookups.items() for key in t):
                fails.append(f"{tag}: constant {k}={v} is not a literal of the clause")
        for t in {t.text for t in toks if t.kind == "num"}:
            n_lit += 1
            if _num_value(t) in {_num_value(v) for v in rule["constants"].values() if _num_value(v) is not None}:
                n_lit_cov += 1
            else:
                n_skipped_lit += 1
        # (5) span provenance
        kind = rule["span_source"].split(":")[0]
        span_stats[kind] = span_stats.get(kind, 0) + 1
        st = statutes.get(predicate_to_unit_id(cl.pred) or "")
        if rule["supporting_span"] and st:
            spans_checked += 1
            spans_ok += statute_similarity(rule["supporting_span"], st) >= SPAN_MIN_SIMILARITY
    lines.append(f"clauses verified                     : {n}")
    lines.append(f"comment-stripped source == original  : {n_strip}/{n}")
    lines.append(f"conditions logically equivalent      : {n_equiv}/{n}  (exhaustive truth table on {n_exh}, {samples} samples on the rest)")
    lines.append(f"numeric literals kept as constants   : {n_lit_cov}/{n_lit}  (the rest are date/string plumbing and +-1 year offsets, excluded on purpose)")
    lines.append(f"span provenance                      : {span_stats}")
    lines.append(f"spans matching the unit's statute    : {spans_ok}/{spans_checked}")
    return fails, lines


DEMO_PROLOG = r'''
%§1. Tax imposed
s1(Taxp,Taxy,Taxinc,Tax) :-
    s1_a(Taxp,Taxy,Taxinc,Tax);
    s1_b(Taxp,Taxy,Taxinc,Tax);
    s1_c(Taxp,Taxy,Taxinc,Tax);
    s1_d(Taxp,_,Taxy,Taxinc,Tax).

%(a) Married individuals filing joint returns and surviving spouses
s1_a(Taxp,Taxy,Taxinc,Tax) :-
    (
        s1_a_1(Taxp,_,_,Taxy,Taxinc,Tax);
        s1_a_2(Taxp,Taxy,Taxinc,Tax)
    ).

%There is hereby imposed on the taxable income of-

%(1) every married individual (as defined in section 7703) who makes a single return jointly with his spouse, and
s1_a_1(Taxp,S4,Spouse,Taxy,Taxinc,Tax) :-
    s7703(Taxp,Spouse,_,Taxy),
    joint_return_(S4),
    agent_(S4,Taxp),
    agent_(S4,Spouse),
    first_day_year(Taxy,First_day),
    last_day_year(Taxy,Last_day),
    start_(S4,First_day),
    end_(S4,Last_day),
    \+ ( % nonresident aliens can't file jointly
        nonresident_alien_(someone_is_nra),
        (
            agent_(someone_is_nra,Taxp);
            agent_(someone_is_nra,Spouse)
        ),
        (
            (
                \+ start_(someone_is_nra,_),
                Start_time=First_day
            );
            start_(someone_is_nra,Start_time)
        ),
        (
            (
                \+ end_(someone_is_nra,_),
                End_time=Last_day
            );
            end_(someone_is_nra,End_time)
        ),
        is_before(Start_time,Last_day),
        is_before(First_day,End_time)
    ),
    s63(Taxp,Taxy,Taxinc),
    s1_a_tax(Taxinc,Tax).

%(2) every surviving spouse (as defined in section 2(a)),
s1_a_2(Taxp,Taxy,Taxinc,Tax) :-
    s2_a(Taxp,_,Taxy),
    s63(Taxp,Taxy,Taxinc),
    s1_a_tax(Taxinc,Tax).

%Such tax shall be:
s1_a_tax(Taxinc,Tax) :-
    s1_a_i(Taxinc,Tax);
    s1_a_ii(Taxinc,Tax);
    s1_a_iii(Taxinc,Tax);
    s1_a_iv(Taxinc,Tax);
    s1_a_v(Taxinc,Tax).

%(i) 15% of taxable income if the taxable income is not over $36,900;
s1_a_i(Taxinc,Tax) :-
    Taxinc =< 36900,
    Tax is round(Taxinc*0.15).
%(ii) $5,535, plus 28% of the excess over $36,900 if the taxable income is over $36,900 but not over $89,150;
s1_a_ii(Taxinc,Tax) :-
    Taxinc =< 89150,
    36900 < Taxinc,
    Tax is round(5535+(Taxinc-36900)*0.28).
'''


def main(argv=None):
    ap = argparse.ArgumentParser(description="Extract the SARA gold rules from the Prolog statutes, in the LLM rule-generation schema (see the module docstring).")
    ap.add_argument("--prolog-dir", type=Path, default=PROLOG_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--sections-json", type=Path, default=SECTIONS_JSON)
    ap.add_argument("--no-supporting-span", action="store_true",
                    help="leave supporting_span empty (do not use the statute comments at all)")
    ap.add_argument("--input", type=Path, help="parse this .pl file (or directory) instead of the default folder")
    ap.add_argument("--print", action="store_true", help="print JSON to stdout instead of writing files")
    ap.add_argument("--demo", action="store_true", help="convert the built-in s1_a example and print it")
    ap.add_argument("--verify", action="store_true",
                    help="after extraction, prove: comments stripped losslessly, conditions logically equivalent "
                         "to the Prolog bodies, no comment text in rules, constants/spans audited (exit 1 on failure)")
    ap.add_argument("--keep-prolog", action="store_true",
                    help="also write a \"prolog\" field per rule: the original clause with comments removed "
                         "(multi-line; for auditing -- not part of the LLM rule schema)")
    ap.add_argument("--pretty", type=int, default=0, metavar="N",
                    help="break nested conditions longer than N characters over indented lines (0 = one line each, default)")
    ap.add_argument("--ite", choices=("keyword", "expand"), default="keyword",
                    help="if-then-else: '(IF c THEN t ELSE e)' (default, compact) or '((c AND t) OR (NOT c AND e))'")
    args = ap.parse_args(argv)
    global ITE_MODE, PRETTY_WIDTH, KEEP_PROLOG
    ITE_MODE, PRETTY_WIDTH, KEEP_PROLOG = args.ite, args.pretty, args.keep_prolog
    use_spans = not args.no_supporting_span
    sections = load_sections(args.sections_json)

    if args.demo:
        clauses = parse_prolog(DEMO_PROLOG, "demo.pl", use_spans)
        units, helpers, _, _ = build_units(clauses)
        print(json.dumps({u: unit_record(u, r, {}) for u, r in units.items()}, indent=2, ensure_ascii=False))
        return 0

    src = args.input or args.prolog_dir
    if not src.exists():
        raise SystemExit(f"Prolog path not found: {src}")
    files = [src] if src.is_file() else sorted(p for p in src.glob("*.pl")
                                              if p.name not in SKIP_FILES and not p.name.startswith("._"))
    statutes = {u: m_.get("statute_text", "") for u, m_ in sections.items()}
    all_clauses = collect(files, use_spans, statutes)
    units, helpers, lookups, skipped = build_units(all_clauses)

    empties = build_empty_units(files, all_clauses, units, sections) if sections and not args.input else {}

    lettered = {SECTION_LETTER_UNIT_PATTERN.match(u).group(1) for u in units if SECTION_LETTER_UNIT_PATTERN.match(u)}

    def is_dispatcher_only(uid):
        m = FULL_UNIT_PATTERN.match(uid)
        return bool(m) and m.group(1) in lettered

    if args.print:
        printable = {u: unit_record(u, r, sections) for u, r in units.items()}
        printable.update(empties)
        print(json.dumps(dict(sorted(printable.items())), indent=2, ensure_ascii=False))
        return 0
    if args.verify:
        fails, report = verify(all_clauses, lookups, statutes)
        print("VERIFY\n  " + "\n  ".join(report))
        for f in fails[:25]:
            print("  FAIL:", f)
        print("  RESULT:", "ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILURE(S)")
        if fails:
            return 1

    out = args.out_dir
    for uid, rules in sorted(units.items()):
        target = out / "section_level_dispatchers" / f"{uid}.json" if is_dispatcher_only(uid) else out / f"{uid}.json"
        write_json(target, unit_record(uid, rules, sections))
    for uid, rec in sorted(empties.items()):
        write_json(out / f"{uid}.json", rec)
    for fname, rules in sorted(helpers.items()):
        write_json(out / "helper_predicates" / f"{Path(fname).stem}.json",
                   {"source_file": fname, "source": SOURCE_TAG,
                    "rules": [{"rule_id": f"{Path(fname).stem}_helper_{n}", **r} for n, r in enumerate(rules, 1)]})

    n_units = sum(1 for u in units if not is_dispatcher_only(u))
    n_rules = sum(len(r) for r in units.values())
    print(f"Prolog files scanned       : {len(files)}")
    print(f"Clauses parsed             : {len(all_clauses)}  (parse failures: {sum(1 for c in all_clauses if c.error and c.error != 'directive')})")
    print(f"Per-unit files written     : {n_units}  (in {out})")
    if empties:
        print(f"Empty units (no clause)    : {len(empties)}  {sorted(empties)}  (rules: [] + no_rules_reason)")
    print(f"Section-level dispatchers  : {len(units) - n_units}  (in {out / 'section_level_dispatchers'})")
    print(f"Helper predicate rules     : {sum(len(r) for r in helpers.values())}  (in {out / 'helper_predicates'})")
    print(f"Total unit rules written   : {n_rules}")
    if lookups:
        print("\nConstant-lookup helpers evaluated:")
        for p, t in lookups.items():
            print(f"  {p}: {t}")
    for c in all_clauses:
        if c.error and c.error != "directive":
            print(f"  PARSE WARNING {c.source_file}:{c.first_line}: {c.error}")
    if sections:
        have = {u for u in units if not is_dispatcher_only(u)} | set(empties)
        missing = sorted(set(sections) - have)
        extra = sorted(have - set(sections))
        if missing:
            print(f"\nUnits in sara_sections.json with NO Prolog gold: {missing}")
        if extra:
            print(f"Gold units NOT in sara_sections.json: {extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())