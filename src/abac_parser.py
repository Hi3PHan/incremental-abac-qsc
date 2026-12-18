"""
src/abac_parser.py
==================
Parser for the ABAC-Lab `.abac` file format.

File structure
--------------
Each non-comment, non-empty line is one of:

    userAttrib(uid, attr=val, attr={v1 v2 v3}, ...)
    resourceAttrib(rid, attr=val, attr={v1 v2 v3}, ...)
    rule(subCond; resCond; actions; constraints)

Rule syntax (4 semicolon-separated fields)
------------------------------------------
    subCond     : [attr [ {v1 v2}[, attr [ {v1}]*]   — static user conditions
    resCond     : [attr [ {v1 v2}[, attr [ {v1}]*]   — static resource conditions
    actions     : {a1 a2 ...}
    constraints : comma-separated cross-attribute constraints:
                  attr=attr       (user scalar == resource scalar / uid match)
                  u_attr ] r_attr (user SET contains resource scalar)
                  u_attr [ r_attr (user scalar in resource SET)
                  u_attr > r_attr (user SET superset of resource SET)

Multi-valued attributes (frozenset)
------------------------------------
Stored as Python frozenset, e.g.:
    teams={oncTeam1 oncTeam2} -> frozenset({'oncTeam1', 'oncTeam2'})
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import FrozenSet, List

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StaticCond:
    """A static (non-relational) attribute condition: attr must be in values."""
    attr: str
    values: FrozenSet[str]

    def __repr__(self) -> str:
        return f"{self.attr} in {set(self.values)}"


@dataclass
class Constraint:
    """A cross-attribute (relational) constraint between user and resource attrs."""
    u_attr: str
    op: str       # 'eq' | 'contains' | 'elem_of' | 'superset' | 'geq' | 'leq'
    r_attr: str

    def __repr__(self) -> str:
        op_sym = {
            'eq':       '=',
            'contains': ']',
            'elem_of':  '[',
            'superset': '>',
            'geq':      '>=',
            'leq':      '<=',
        }
        return f"u.{self.u_attr} {op_sym.get(self.op, self.op)} r.{self.r_attr}"


@dataclass
class AbacRule:
    rule_id: int
    sub_conds: List[StaticCond]    # conditions on user attributes (non-relational)
    res_conds: List[StaticCond]    # conditions on resource attributes (non-relational)
    actions: FrozenSet[str]
    constraints: List[Constraint]  # cross-attribute constraints
    comment: str = ""
    source_metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"Rule#{self.rule_id} "
            f"sub={self.sub_conds} "
            f"res={self.res_conds} "
            f"act={set(self.actions)} "
            f"cons={self.constraints}"
        )

    @property
    def is_purely_relational(self) -> bool:
        """True if rule has no static sub/res conditions (only cross-attr constraints)."""
        return not self.sub_conds and not self.res_conds

    @property
    def has_relational(self) -> bool:
        """True if rule has any cross-attribute constraint."""
        return bool(self.constraints)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def parse_abac_file(filepath: str | Path) -> tuple[dict, dict, List[AbacRule]]:
    """
    Parse a `.abac` file.

    Returns
    -------
    users    : dict[uid, dict[attr, str|frozenset]]
    resources: dict[rid, dict[attr, str|frozenset]]
    rules    : List[AbacRule]

    Note: 'uid' is always stored as an attribute of each user entry (for uid=patient
    constraint matching). Similarly 'rid' is stored for each resource entry.
    """
    # Keep the historical return type for supported flat policies, while all
    # parsing now goes through the strict, complete adapter. Rich conditions
    # cannot be represented by StaticCond; reject rather than flatten them.
    from src.research.parser import parse,ParseError
    dataset=parse(filepath);c=dataset.catalogue
    if c.language!='ABAC':raise ParseError('ORAL object models require src.research; legacy flat rule type is insufficient')
    comments=[];pending_comment=''
    for line in Path(filepath).read_text(encoding='utf-8-sig').splitlines():
        line=line.strip()
        if line.startswith('#'):pending_comment=line.lstrip('#').strip()
        elif line.startswith('rule('):comments.append(pending_comment);pending_comment=''
    rules=[]
    metadata=dict(dataset.metadata,source_sha256=dataset.source_sha256,
        required_subject=sorted(c.required_subject),required_resource=sorted(c.required_resource))
    for index,rule in enumerate(dataset.reference_rules,1):
        sides={'subject':[],'resource':[]};cross=[]
        for atom in rule.atoms:
            if atom.side=='constraint':
                if atom.op not in {'eq','contains','elem_of','superset'}:
                    raise ParseError(f'legacy rule cannot preserve {atom.op}; use src.research')
                if atom.op=='eq' and (any(isinstance(u.get(atom.path),frozenset) for u in c.users.values()) or
                    any(isinstance(r.get(atom.other_path),frozenset) for r in c.resources.values())):
                    raise ParseError('legacy eq is scalar only; set equality requires src.research')
                cross.append(Constraint(atom.path,atom.op,atom.other_path))
            else:
                entities=c.users if atom.side=='subject' else c.resources
                if atom.op not in {'in','overlaps'} or (atom.op=='in' and
                    any(isinstance(x.get(atom.path),frozenset) for x in entities.values())):
                    raise ParseError(f'legacy static rule cannot preserve {atom.op}; use src.research')
                sides[atom.side].append(StaticCond(atom.path,frozenset(atom.value)))
        rules.append(AbacRule(index,sides['subject'],sides['resource'],rule.actions,cross,
                             comments[index-1] if index<=len(comments) else '',dict(metadata)))
    users,resources=c.users,c.resources

    logger.info(
        "Parsed %s: %d users, %d resources, %d rules",
        Path(filepath).name, len(users), len(resources), len(rules),
    )
    return users, resources, rules


# ─────────────────────────────────────────────────────────────────────────────
# Attribute line parser
# ─────────────────────────────────────────────────────────────────────────────

# Matches:  key={v1 v2 v3}   or   key=scalar_value
_ATTR_RE = re.compile(r"(\w+)=(\{[^}]*\}|[^\s,)]+)")


def _parse_attrib_line(content: str) -> tuple[str, dict]:
    """
    Parse the suffix of a userAttrib/resourceAttrib line after the opening token.
    content example: "oncDoc1, position=doctor, teams={oncTeam1 oncTeam2})"
    """
    content = content.strip().rstrip(")")

    # First token before the first comma is the entity ID
    comma_idx = content.find(",")
    if comma_idx == -1:
        entity_id = content.strip()
        rest = ""
    else:
        entity_id = content[:comma_idx].strip()
        rest = content[comma_idx + 1:]

    attrs: dict = {}
    for m in _ATTR_RE.finditer(rest):
        key = m.group(1)
        raw_val = m.group(2)
        if raw_val.startswith("{"):
            inner = raw_val[1:-1].strip()
            attrs[key] = frozenset(inner.split()) if inner else frozenset()
        else:
            attrs[key] = raw_val

    return entity_id, attrs


# ─────────────────────────────────────────────────────────────────────────────
# Rule line parser
# ─────────────────────────────────────────────────────────────────────────────

def _parse_rule_line(line: str, rule_id: int, comment: str) -> AbacRule | None:
    """
    Parse a rule(...) line into an AbacRule.

    rule(subCond; resCond; actions; constraints)
    """
    # Extract content between outer rule( and the final )
    inner_start = line.index("(") + 1
    inner_end = line.rfind(")")
    if inner_end <= inner_start:
        logger.warning("Malformed rule line: %s", line)
        return None

    inner = line[inner_start:inner_end]
    parts = inner.split(";")

    if len(parts) < 3:
        logger.warning("Rule line has < 3 fields: %s", line)
        return None

    sub_cond_str  = parts[0].strip()
    res_cond_str  = parts[1].strip()
    actions_str   = parts[2].strip()
    cons_str      = parts[3].strip() if len(parts) > 3 else ""

    sub_conds   = _parse_static_conds(sub_cond_str)
    res_conds   = _parse_static_conds(res_cond_str)
    actions     = _parse_actions(actions_str)
    constraints = _parse_constraints(cons_str)

    return AbacRule(
        rule_id=rule_id,
        sub_conds=sub_conds,
        res_conds=res_conds,
        actions=actions,
        constraints=constraints,
        comment=comment,
    )


def _comma_split(s: str) -> list[str]:
    """Split on ',' but not inside {} brackets."""
    result = []
    depth = 0
    current: list[str] = []
    for ch in s:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == "," and depth == 0:
            result.append("".join(current))
            current = []
            continue
        current.append(ch)
    if current:
        result.append("".join(current))
    return result


def _parse_static_conds(s: str) -> list[StaticCond]:
    """
    Parse a subCond or resCond field: comma-separated list of `attr [ {v1 v2}` items.
    """
    conds = []
    for part in _comma_split(s):
        part = part.strip()
        if not part:
            continue
        # Match: attr [ {v1 v2}
        m = re.match(r"(\w+)\s*\[\s*\{([^}]*)\}", part)
        if m:
            attr = m.group(1)
            vals = frozenset(m.group(2).split())
            conds.append(StaticCond(attr=attr, values=vals))
        # else: unknown format — silently skip
    return conds


def _parse_actions(s: str) -> FrozenSet[str]:
    """Parse an actions field: {a1 a2 a3}"""
    s = s.strip()
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        return frozenset(inner.split()) if inner else frozenset()
    return frozenset(s.split())


def _parse_constraints(s: str) -> list[Constraint]:
    """
    Parse a constraints field: comma-separated cross-attribute constraints.

    Supported operators:
        u_attr=r_attr   -> eq       (user scalar == resource scalar)
        u_attr]r_attr   -> contains (user SET ∋ resource scalar)
        u_attr[r_attr   -> elem_of  (user scalar ∈ resource SET)
        u_attr>r_attr   -> superset (user SET ⊇ resource SET)

    Note: operator `[` here differs from static conds — here the right side
    is an attribute name, NOT a literal set wrapped in {}.
    """
    constraints = []
    for part in _comma_split(s):
        part = part.strip()
        if not part:
            continue

        # Detect operator — check in priority order to avoid ambiguity
        c = _try_parse_constraint(part)
        if c:
            constraints.append(c)
        else:
            logger.debug("Unrecognised constraint token: '%s'", part)

    return constraints


def _try_parse_constraint(part: str) -> Constraint | None:
    """Try all known constraint patterns."""
    # Numeric geq: u_attr >= r_attr  (must check before bare '>')
    if ">=" in part:
        sides = part.split(">=", 1)
        return Constraint(sides[0].strip(), "geq", sides[1].strip())

    # Numeric leq: u_attr <= r_attr
    if "<=" in part:
        sides = part.split("<=", 1)
        return Constraint(sides[0].strip(), "leq", sides[1].strip())

    # superset: u_attr > r_attr  (bare >, no {})
    if ">" in part and "{" not in part:
        sides = part.split(">", 1)
        return Constraint(sides[0].strip(), "superset", sides[1].strip())

    # contains: u_attr ] r_attr
    if "]" in part:
        sides = part.split("]", 1)
        return Constraint(sides[0].strip(), "contains", sides[1].strip())

    # elem_of: u_attr [ r_attr  (no literal {})
    if "[" in part and "{" not in part:
        sides = part.split("[", 1)
        return Constraint(sides[0].strip(), "elem_of", sides[1].strip())

    # equality: u_attr=r_attr
    if "=" in part:
        sides = part.split("=", 1)
        return Constraint(sides[0].strip(), "eq", sides[1].strip())

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Helper: describe parsed data
# ─────────────────────────────────────────────────────────────────────────────

def describe(users: dict, resources: dict, rules: List[AbacRule]) -> str:
    """Return a short human-readable summary of parsed .abac data."""
    lines = [
        f"  Users    : {len(users)}",
        f"  Resources: {len(resources)}",
        f"  Rules    : {len(rules)}",
    ]
    for r in rules:
        static = f"sub={r.sub_conds} res={r.res_conds}"
        relat  = f"constraints={r.constraints}" if r.constraints else "no constraints"
        lines.append(f"    Rule#{r.rule_id}: actions={set(r.actions)} | {static} | {relat}")
        if r.comment:
            lines.append(f"      # {r.comment}")
    return "\n".join(lines)
