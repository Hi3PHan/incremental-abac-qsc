"""
Step A — Preprocessing
======================
Reads access log + attribute CSVs (CSV-based datasets) OR parses a .abac file
(ABAC-Lab benchmark datasets) and builds a bipartite NetworkX graph (L+ edges).

Route selection
---------------
- cfg has 'abac_file' key  -> parse .abac + synthesize log
- cfg has 'log' key        -> read CSV files as before

Outputs (same interface for both routes)
-----------------------------------------
- G           : nx.Graph  -- bipartite graph (user-nodes + resource-nodes)
- user_attrs  : dict[str, dict]  -- attribute dict per subject (binarized for .abac)
- res_attrs   : dict[str, dict]  -- attribute dict per resource
- log_positive: list[dict]  -- L+ rows
- log_all     : list[dict]  -- all rows

Extra keys in returned tuple for .abac datasets
------------------------------------------------
The function also caches the parsed AbacRule list on the graph object:
    G.graph['abac_rules'] = List[AbacRule]   (used by evaluate.py)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def build_acg(
    cfg: dict,
    action_filter: str | None = None,
    sample_rate: float | None = None,
) -> tuple[nx.Graph, dict, dict, list[dict], list[dict]]:
    """
    Build the Access Control Graph (ACG) for a given dataset config.

    Parameters
    ----------
    cfg          : dataset sub-dict from config.yaml
    action_filter: if given, keep only rows whose action column == this value.
                   For .abac datasets this filters by 'action' field in log.
    sample_rate  : override the sample_rate from config (for .abac datasets).

    Returns
    -------
    G, user_attrs, res_attrs, log_positive, log_all
    """
    # ── Route: .abac file ────────────────────────────────────────────────────
    if cfg.get("abac_file"):
        return _build_acg_from_abac(cfg, action_filter, sample_rate)

    # ── Route: CSV log file ──────────────────────────────────────────────────
    log_df = _load_log(cfg, action_filter)
    user_attrs, res_attrs = _load_attributes(cfg, log_df)

    log_all = log_df.to_dict(orient="records")
    permit_val = cfg.get("permit_value", "Permit")
    decision_col = cfg["decision_col"]
    log_positive = log_df[log_df[decision_col] == permit_val].to_dict(orient="records")

    G = _build_graph(log_df, cfg, user_attrs, res_attrs, permit_val)

    n_users = sum(1 for _, d in G.nodes(data=True) if d.get("bipartite") == 0)
    n_res   = sum(1 for _, d in G.nodes(data=True) if d.get("bipartite") == 1)
    logger.info(
        "ACG built - users=%d  resources=%d  L+_edges=%d  (L+=%d  L_all=%d)",
        n_users, n_res, G.number_of_edges(), len(log_positive), len(log_all),
    )
    return G, user_attrs, res_attrs, log_positive, log_all


# ─────────────────────────────────────────────────────────────────────────────
# .abac route
# ─────────────────────────────────────────────────────────────────────────────

def _build_acg_from_abac(
    cfg: dict,
    action_filter: str | None,
    sample_rate_override: float | None,
) -> tuple[nx.Graph, dict, dict, list[dict], list[dict]]:
    """Build ACG from a .abac file via parser + log synthesizer."""
    from .abac_parser import parse_abac_file
    from .log_synthesizer import synthesize_log

    abac_path = cfg["abac_file"]
    sample_rate = sample_rate_override if sample_rate_override is not None \
        else cfg.get("sample_rate", 1.0)
    neg_ratio   = cfg.get("neg_ratio", 2.0)

    # Parse
    raw_users, raw_resources, rules = parse_abac_file(abac_path)

    # Synthesize log + binarize attrs
    log_positive, log_all, user_attrs, res_attrs = synthesize_log(
        users=raw_users,
        resources=raw_resources,
        rules=rules,
        sample_rate=sample_rate,
        neg_ratio=neg_ratio,
    )

    # Filter by action if requested
    subject_col  = cfg.get("subject_col",  "uid")
    resource_col = cfg.get("resource_col", "rid")
    decision_col = cfg.get("decision_col", "Decision")
    permit_val   = cfg.get("permit_value", "Permit")
    action_col   = cfg.get("action_col",   "action")

    if action_filter:
        log_positive = [r for r in log_positive
                        if str(r.get(action_col, "")).lower() == action_filter.lower()]
        log_all      = [r for r in log_all
                        if str(r.get(action_col, "")).lower() == action_filter.lower()]
        logger.info("Action filter '%s': L+=%d  L_all=%d",
                    action_filter, len(log_positive), len(log_all))

    # Build bipartite graph from L+ rows
    G = nx.Graph()
    G.graph["abac_rules"]     = rules          # stash for evaluate.py
    G.graph["raw_user_attrs"] = raw_users      # raw (frozenset-valued) for constraint_discovery
    G.graph["raw_res_attrs"]  = raw_resources  # raw resource attrs

    for row in log_positive:
        uid = str(row[subject_col])
        rid = str(row[resource_col])
        if uid not in G:
            G.add_node(uid, bipartite=0, attrs=user_attrs.get(uid, {}))
        if rid not in G:
            G.add_node(rid, bipartite=1, attrs=res_attrs.get(rid, {}))
        G.add_edge(uid, rid)

    n_users = sum(1 for _, d in G.nodes(data=True) if d.get("bipartite") == 0)
    n_res   = sum(1 for _, d in G.nodes(data=True) if d.get("bipartite") == 1)
    logger.info(
        "ACG built (from .abac) - users=%d  resources=%d  L+_edges=%d  "
        "(L+=%d  L_all=%d)",
        n_users, n_res, G.number_of_edges(), len(log_positive), len(log_all),
    )
    return G, user_attrs, res_attrs, log_positive, log_all


def get_bipartite_sets(G: nx.Graph) -> tuple[set, set]:
    """Return (user_ids, resource_ids) from a bipartite ACG."""
    users = {n for n, d in G.nodes(data=True) if d.get("bipartite") == 0}
    resources = {n for n, d in G.nodes(data=True) if d.get("bipartite") == 1}
    return users, resources


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_log(cfg: dict, action_filter: str | None) -> pd.DataFrame:
    log_path = Path(cfg["log"])
    df = pd.read_csv(log_path, low_memory=False)
    logger.debug("Loaded log: %s  rows=%d", log_path, len(df))

    action_col = cfg.get("action_col")
    if action_filter and action_col and action_col in df.columns:
        before = len(df)
        df = df[df[action_col].str.lower() == action_filter.lower()].copy()
        logger.info("Action filter '%s': %d → %d rows", action_filter, before, len(df))

    return df


def _load_attributes(
    cfg: dict,
    log_df: pd.DataFrame,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """
    Load subject & resource attribute dicts.
    Falls back to deriving attributes from log columns when no separate CSV exists.
    """
    subject_col = cfg["subject_col"]
    resource_col = cfg["resource_col"]

    # ── Subject attributes ────────────────────────────────────────────────────
    subj_attr_path = cfg.get("subject_attrs")
    if subj_attr_path and Path(subj_attr_path).exists():
        sa_df = pd.read_csv(subj_attr_path)
        user_attrs: dict[str, dict] = {}
        for _, row in sa_df.iterrows():
            uid = str(row[subject_col])
            user_attrs[uid] = {
                k: str(v)
                for k, v in row.items()
                if k != subject_col and pd.notna(v)
            }
        logger.info("Loaded subject attrs from CSV: %d subjects", len(user_attrs))
    else:
        # derive from log — use every column that's neither decision nor resource
        skip = {
            cfg["decision_col"], resource_col,
            cfg.get("action_col", ""), "Timestamp", "Request_ID",
            "Reason", "Policy Rule",
        }
        attr_cols = [c for c in log_df.columns if c not in skip and c != subject_col]
        user_attrs = {}
        for uid, grp in log_df.groupby(subject_col):
            attrs: dict[str, Any] = {}
            for col in attr_cols:
                vals = grp[col].dropna().unique().tolist()
                if len(vals) == 1:
                    attrs[col] = str(vals[0])
                elif len(vals) > 1:
                    attrs[col] = str(vals[0])   # take first observed value
            user_attrs[str(uid)] = attrs
        logger.info("Derived subject attrs from log: %d subjects", len(user_attrs))

    # ── Resource attributes ───────────────────────────────────────────────────
    res_attr_path = cfg.get("resource_attrs")
    if res_attr_path and Path(res_attr_path).exists():
        ra_df = pd.read_csv(res_attr_path)
        res_attrs: dict[str, dict] = {}
        for _, row in ra_df.iterrows():
            rid = str(row[resource_col])
            res_attrs[rid] = {
                k: str(v)
                for k, v in row.items()
                if k != resource_col and pd.notna(v)
            }
        logger.info("Loaded resource attrs from CSV: %d resources", len(res_attrs))
    else:
        # resource is just an opaque ID / type name — use it as-is
        res_attrs = {
            str(rid): {resource_col: str(rid)}
            for rid in log_df[resource_col].dropna().unique()
        }
        logger.info("Derived resource attrs from log: %d resources", len(res_attrs))

    return user_attrs, res_attrs


def _build_graph(
    log_df: pd.DataFrame,
    cfg: dict,
    user_attrs: dict[str, dict],
    res_attrs: dict[str, dict],
    permit_val: str,
) -> nx.Graph:
    subject_col = cfg["subject_col"]
    resource_col = cfg["resource_col"]
    decision_col = cfg["decision_col"]

    G = nx.Graph()
    permit_rows = log_df[log_df[decision_col] == permit_val]

    for _, row in permit_rows.iterrows():
        uid = str(row[subject_col])
        rid = str(row[resource_col])

        if uid not in G:
            G.add_node(uid, bipartite=0, attrs=user_attrs.get(uid, {}))
        if rid not in G:
            G.add_node(rid, bipartite=1, attrs=res_attrs.get(rid, {}))

        G.add_edge(uid, rid)

    return G


# ─────────────────────────────────────────────────────────────────────────────
# Log matching helpers (used by reliability.py and evaluate.py)
# ─────────────────────────────────────────────────────────────────────────────

def matches_pattern(
    log_row: dict,
    pattern: dict,
    user_attrs: dict[str, dict],
    res_attrs: dict[str, dict],
    subject_col: str,
    resource_col: str,
) -> bool:
    """
    Check whether a log row satisfies a BGP rule pattern.

    A pattern is a dict split into:
      - "u:<attr>": <value>  → matches if user's attr == value
      - "r:<attr>": <value>  → matches if resource's attr == value

    Returns True only when ALL conditions in the pattern are satisfied.
    """
    uid = str(log_row.get(subject_col, ""))
    rid = str(log_row.get(resource_col, ""))
    u_attrs = user_attrs.get(uid, {})
    r_attrs = res_attrs.get(rid, {})

    for key, val in pattern.items():
        if key.startswith("u:"):
            attr = key[2:]
            if u_attrs.get(attr) != val:
                return False
        elif key.startswith("r:"):
            attr = key[2:]
            if r_attrs.get(attr) != val:
                return False
    return True


def count_matching(
    log_rows: list[dict],
    pattern: dict,
    user_attrs: dict[str, dict],
    res_attrs: dict[str, dict],
    subject_col: str,
    resource_col: str,
) -> int:
    return sum(
        1 for row in log_rows
        if matches_pattern(row, pattern, user_attrs, res_attrs, subject_col, resource_col)
    )
