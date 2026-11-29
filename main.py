"""
main.py — BGP Policy Mining Pipeline
======================================
CLI entry point that ties together all pipeline steps A–F.

Usage examples
--------------
# Full pipeline on mNCat, action=read
python main.py --dataset mNCat --action read

# All actions merged
python main.py --dataset mNCat

# Tune parameters
python main.py --dataset mNCat --action read --s 3 --l 3 --K 0.6 --N-min 10

# Run only up to a specific step (for debugging)
python main.py --dataset mNCat --action read --step biclique
python main.py --dataset mNCat --action read --step bgp

# Large bank dataset
python main.py --dataset large_bank

# Quiet mode (minimal output)
python main.py --dataset mNCat --quiet
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import yaml

# ── Resolve project root so imports work regardless of cwd ───────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import build_acg
from src.biclique import enumerate_bicliques
from src.biclique_graph import build_biclique_graph, get_connected_components_summary
from src.bgp_extraction import extract_bgps, format_bgp
from src.constraint_discovery import augment_bgps, compute_augmented_confidence, format_augmented_bgp
from src.reliability import filter_rules, compute_reliability_report
from src.evaluate import evaluate, write_rules_txt
from src.export_viz import VizExporter

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="BGP Policy Mining Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dataset", default="mNCat",
        choices=["mNCat", "large_bank", "edocs",
                 "healthcare", "university", "project_management",
                 "workforce", "edocument", "eHospital_numeric"],
        help="Which dataset to run on (must be defined in config.yaml)",
    )
    p.add_argument(
        "--action", default=None,
        help="Filter log to a specific action (e.g. 'read', 'write'). "
             "Default: use all actions.",
    )
    p.add_argument(
        "--step", default="all",
        choices=["preprocess", "biclique", "bgp", "reliability", "all"],
        help="Run pipeline up to and including this step.",
    )
    # Algorithm params (override config.yaml)
    p.add_argument("--s",     type=int,   default=None, help="Min bicliques per BGP group")
    p.add_argument("--l",     type=int,   default=None, help="Min attribute-value pairs in pattern")
    p.add_argument("--K",     type=float, default=None, help="Reliability threshold")
    p.add_argument("--N-min", type=int,   default=None, dest="N_min",
                   help="Min support for significant refinements")
    p.add_argument("--min-support", type=int, default=None, dest="min_support",
                   help="Min users per biclique (pruning)")
    p.add_argument("--sample-rate", type=float, default=None, dest="sample_rate",
                   help="Fraction of user x resource pairs to enumerate (.abac datasets only)")
    p.add_argument("--config", default=str(ROOT / "config.yaml"),
                   help="Path to config.yaml")
    p.add_argument("--quiet",  action="store_true", help="Reduce log verbosity")
    p.add_argument("--no-reliability", action="store_true",
                   help="Skip reliability filter (output all BGPs)")
    p.add_argument("--export-viz", action="store_true",
                   help="Export intermediate graph steps for Web UI visualization")
    p.add_argument("--no-constraint-discovery", action="store_true",
                   help="Skip relational constraint discovery (Step D.5)")
    p.add_argument("--constraint-min-support", type=float, default=None,
                   dest="constraint_min_support",
                   help="Min fraction of permit pairs a constraint must satisfy (default from config)")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # ── Logging ───────────────────────────────────────────────────────────────
    level = logging.WARNING if args.quiet else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("main")

    # ── Load config ───────────────────────────────────────────────────────────
    config_path = Path(args.config)
    if not config_path.exists():
        # Try relative to script location
        config_path = ROOT / "config.yaml"
    with open(config_path, encoding="utf-8") as f:
        cfg_full = yaml.safe_load(f)

    if args.dataset not in cfg_full["datasets"]:
        logger.error("Dataset '%s' not found in config.yaml", args.dataset)
        sys.exit(1)

    ds_cfg = cfg_full["datasets"][args.dataset]
    bgp_cfg = cfg_full.get("bgp", {})
    rel_cfg = cfg_full.get("reliability", {})

    # ── Resolve paths relative to project root ────────────────────────────────
    for key in ("log", "subject_attrs", "resource_attrs"):
        if ds_cfg.get(key):
            p = Path(ds_cfg[key])
            if not p.is_absolute():
                ds_cfg[key] = str(ROOT.parent / p)   # policy-mining/../ = ABAC root

    # ── Override config with CLI args ─────────────────────────────────────────
    s           = args.s           or bgp_cfg.get("s", 2)
    l           = args.l           or bgp_cfg.get("l", 2)
    min_support = args.min_support or bgp_cfg.get("min_support", 2)
    K           = args.K           if args.K is not None else rel_cfg.get("K", 0.5)
    N_min       = args.N_min       if args.N_min is not None else rel_cfg.get("N_min", 5)
    alpha       = rel_cfg.get("alpha", 1.0)
    beta        = rel_cfg.get("beta", 1.0)
    max_depth   = rel_cfg.get("max_refinement_depth", 1)

    cd_cfg              = cfg_full.get("constraint_discovery", {})
    cd_enabled          = (not getattr(args, "no_constraint_discovery", False))\
                          and cd_cfg.get("enabled", True)
    cd_min_support      = (args.constraint_min_support
                           if args.constraint_min_support is not None
                           else cd_cfg.get("min_support", 0.8))
    cd_top_k            = cd_cfg.get("top_k", 5)

    action_tag  = args.action or "all"
    out_base    = ROOT.parent / cfg_full.get("output", {}).get("base_dir", "outputs/bgp")
    out_dir     = out_base / args.dataset / action_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  BGP Policy Mining Pipeline")
    print(f"  Dataset : {args.dataset}  |  Action : {action_tag}")
    print(f"  s={s}  l={l}  K={K}  N_min={N_min}  min_support={min_support}")
    print(f"  Constraint discovery: {'ON' if cd_enabled else 'OFF'}"
          + (f"  (min_support={cd_min_support:.0%})" if cd_enabled else ""))
    print(f"{'='*60}\n")

    viz = VizExporter() if args.export_viz else None

    t_total = time.perf_counter()

    # ══════════════════════════════════════════════════════════════════════════
    # STEP A — Preprocessing
    # ══════════════════════════════════════════════════════════════════════════
    print(">> Step A: Preprocessing ...")
    t0 = time.perf_counter()
    G, user_attrs, res_attrs, log_positive, log_all = build_acg(
        cfg=ds_cfg,
        action_filter=args.action,
        sample_rate=getattr(args, "sample_rate", None),
    )
    elapsed = time.perf_counter() - t0
    n_users = sum(1 for _, d in G.nodes(data=True) if d.get("bipartite") == 0)
    n_res   = sum(1 for _, d in G.nodes(data=True) if d.get("bipartite") == 1)
    print(f"   Users={n_users}  Resources={n_res}  L+_edges={G.number_of_edges()}")
    print(f"   L+={len(log_positive)}  L_all={len(log_all)}  [{elapsed:.2f}s]\n")

    if viz:
        viz.capture_acg(G, user_attrs, res_attrs)

    if args.step == "preprocess":
        print("Stopped at 'preprocess' step.")
        return

    # ══════════════════════════════════════════════════════════════════════════
    # STEP B — Biclique Enumeration
    # ══════════════════════════════════════════════════════════════════════════
    print(">> Step B: Maximal biclique enumeration ...")
    t0 = time.perf_counter()
    bicliques = enumerate_bicliques(G, min_support=min_support)
    elapsed = time.perf_counter() - t0
    print(f"   Bicliques found: {len(bicliques)}  [{elapsed:.2f}s]")
    if bicliques:
        largest = bicliques[0]
        print(f"   Largest biclique: {len(largest.users)} users × {len(largest.resources)} resources")
    print()

    if viz:
        viz.capture_bicliques(bicliques)

    if args.step == "biclique":
        print("Stopped at 'biclique' step.")
        return

    if not bicliques:
        print("⚠  No bicliques found — check min_support or dataset filter.")
        return

    # ══════════════════════════════════════════════════════════════════════════
    # STEP C — Build G_κ
    # ══════════════════════════════════════════════════════════════════════════
    print(">> Step C: Building biclique graph G_kappa ...")
    t0 = time.perf_counter()
    G_kappa = build_biclique_graph(bicliques)
    elapsed = time.perf_counter() - t0
    cc = get_connected_components_summary(G_kappa)
    print(f"   Nodes={G_kappa.number_of_nodes()}  Edges={G_kappa.number_of_edges()}")
    print(f"   Connected components: {cc['n_components']}  (largest={cc['largest']})  [{elapsed:.2f}s]\n")

    if viz:
        viz.capture_g_kappa(G_kappa, bicliques)

    # ══════════════════════════════════════════════════════════════════════════
    # STEP D — BGP Extraction
    # ══════════════════════════════════════════════════════════════════════════
    print(">> Step D: BGP extraction ...")
    t0 = time.perf_counter()
    bgps = extract_bgps(
        G_kappa=G_kappa,
        bicliques=bicliques,
        user_attrs=user_attrs,
        res_attrs=res_attrs,
        s=s,
        l=l,
    )
    elapsed = time.perf_counter() - t0
    print(f"   BGPs found: {len(bgps)}  [{elapsed:.2f}s]")

    # Print top-5 sample rules
    if bgps and not args.quiet:
        print("\n   Sample BGPs (top 5 by coverage):")
        for i, bgp in enumerate(bgps[:5]):
            print()
            for line in format_bgp(bgp, i).splitlines():
                print("   " + line)
    print()

    if viz and args.step == "bgp":
        # If stopping here, we don't have reliability info yet
        viz.capture_components_and_bgps(bgps, reliable_bgps=None)
        viz.export(str(out_dir / "viz_data.json"))

    if args.step == "bgp":
        print("Stopped at 'bgp' step.")
        return

    if not bgps:
        print("[WARN] No BGPs found -- try lowering s or l parameters (e.g. --s 1 --l 1 --min-support 1).")
        return

    # ══════════════════════════════════════════════════════════════════════════
    # STEP D.5 — Relational Constraint Discovery
    # ══════════════════════════════════════════════════════════════════════════
    raw_user_attrs = G.graph.get("raw_user_attrs", {})
    raw_res_attrs  = G.graph.get("raw_res_attrs",  {})

    if cd_enabled and raw_user_attrs:
        print(">> Step D.5: Relational constraint discovery ...")
        t0 = time.perf_counter()
        augmented_bgps = augment_bgps(
            bgps=bgps,
            bicliques=bicliques,
            log_positive=log_positive,
            raw_user_attrs=raw_user_attrs,
            raw_res_attrs=raw_res_attrs,
            subject_col=ds_cfg["subject_col"],
            resource_col=ds_cfg["resource_col"],
            min_support=cd_min_support,
            top_k=cd_top_k,
        )
        elapsed = time.perf_counter() - t0
        n_with = sum(1 for ab in augmented_bgps if ab.best_constraints(cd_min_support))
        print(f"   BGPs with constraints: {n_with}/{len(augmented_bgps)}  [{elapsed:.2f}s]")

        if not args.quiet:
            print("\n   Sample augmented rules (top 3):")
            for i, ab in enumerate(augmented_bgps[:3]):
                print()
                for line in format_augmented_bgp(ab, i, cd_min_support).splitlines():
                    print("   " + line)
        print()
    else:
        augmented_bgps = None
        if cd_enabled:
            print(">> Step D.5: Constraint discovery skipped (CSV dataset — no raw attrs)\n")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP E — Reliability Filter
    # ══════════════════════════════════════════════════════════════════════════
    _rescued_augs: list = []   # populated only when D.5 rescues rules
    if args.no_reliability:
        print(">> Step E: Reliability filter SKIPPED (--no-reliability)\n")
        filtered_bgps = bgps
    else:
        print(">> Step E: Reliability filter ...")
        t0 = time.perf_counter()
        filtered_bgps = filter_rules(
            candidate_rules=bgps,
            log_positive=log_positive,
            log_all=log_all,
            user_attrs=user_attrs,
            res_attrs=res_attrs,
            subject_col=ds_cfg["subject_col"],
            resource_col=ds_cfg["resource_col"],
            K=K,
            N_min=N_min,
            alpha=alpha,
            beta=beta,
            max_refinement_depth=max_depth,
        )
        elapsed = time.perf_counter() - t0
        print(f"   Before: {len(bgps)}  After: {len(filtered_bgps)}  [{elapsed:.2f}s]")

        # ── Re-evaluate with augmented rules if available ─────────────────────
        if augmented_bgps and raw_user_attrs and not filtered_bgps:
            print("   [D.5] Static reliability found 0 rules."
                  " Re-evaluating with relational constraints ...")
            rescued_bgps = []     # plain BGP objects for downstream
            rescued_augs = []     # AugmentedBGP objects for evaluate()
            for aug in augmented_bgps:
                if not aug.best_constraints(cd_min_support):
                    continue
                aug_conf = compute_augmented_confidence(
                    aug_bgp=aug,
                    log_positive=log_positive,
                    log_all=log_all,
                    raw_user_attrs=raw_user_attrs,
                    raw_res_attrs=raw_res_attrs,
                    subject_col=ds_cfg["subject_col"],
                    resource_col=ds_cfg["resource_col"],
                    alpha=alpha,
                    beta=beta,
                    min_constraint_support=cd_min_support,
                )
                if aug_conf >= K:
                    rescued_bgps.append(aug.bgp)
                    rescued_augs.append(aug)
            if rescued_bgps:
                print(f"   [D.5] Rescued {len(rescued_bgps)} rules via augmented confidence.")
                filtered_bgps = rescued_bgps
                # Store rescued augmented rules for evaluate() step
                _rescued_augs = rescued_augs
            else:
                print("   [D.5] No rules rescued (augmented confidence also < K).")
                _rescued_augs = []
        else:
            _rescued_augs = []  # no rescue happened
        print()

    # Build augmented_filtered: AugmentedBGP corresponding to each filtered_bgp
    # Used by evaluate() for constraint-aware precision/coverage
    if augmented_bgps:
        if _rescued_augs:
            augmented_filtered = _rescued_augs
        else:
            # Normal reliability filter path: map BGP id -> AugmentedBGP
            bgp_to_aug = {id(ab.bgp): ab for ab in augmented_bgps}
            augmented_filtered = [
                bgp_to_aug[id(bgp)] for bgp in filtered_bgps
                if id(bgp) in bgp_to_aug
            ]
    else:
        augmented_filtered = None

    if viz:
        viz.capture_components_and_bgps(bgps, reliable_bgps=filtered_bgps)
        viz.export(str(out_dir / "viz_data.json"))

    if args.step == "reliability":
        print("Stopped at 'reliability' step.")
        return

    # ══════════════════════════════════════════════════════════════════════════
    # STEP F — Evaluation
    # ══════════════════════════════════════════════════════════════════════════
    print(">> Step F: Evaluation ...")

    # Detect reason column (mNCat has "Reason") and ABAC-Lab rules
    reason_col = None
    if log_positive and "Reason" in log_positive[0]:
        reason_col = "Reason"

    # Extract AbacRule list if available (stored by _build_acg_from_abac)
    abac_rules = G.graph.get("abac_rules", None)

    metrics = evaluate(
        rules=filtered_bgps,
        log_positive=log_positive,
        log_all=log_all,
        user_attrs=user_attrs,
        res_attrs=res_attrs,
        subject_col=ds_cfg["subject_col"],
        resource_col=ds_cfg["resource_col"],
        decision_col=ds_cfg["decision_col"],
        permit_value=ds_cfg["permit_value"],
        reason_col=reason_col,
        abac_rules=abac_rules,
        output_path=out_dir / "metrics.json",
        augmented_rules=augmented_filtered if augmented_filtered else None,
        raw_user_attrs=raw_user_attrs if raw_user_attrs else None,
        raw_res_attrs=raw_res_attrs if raw_res_attrs else None,
        cd_min_support=cd_min_support,
    )

    # ── Write rules.txt ───────────────────────────────────────────────────────
    rules_path = out_dir / f"{args.dataset}_{action_tag}_rules.txt"
    write_rules_txt(
        rules=filtered_bgps,
        output_path=rules_path,
        dataset_name=args.dataset,
        action_filter=args.action,
        metrics=metrics,
    )
    print(f"   Rules saved  -> {rules_path}")
    print(f"   Metrics JSON -> {out_dir / 'metrics.json'}")
    print(f"\n   Total time: {time.perf_counter() - t_total:.2f}s")


if __name__ == "__main__":
    main()
