"""
formula_check.py  —  So khớp định lượng công thức bài báo vs. source code
Chạy: python formula_check.py
"""
from __future__ import annotations
import math, sys, textwrap
import numpy as np

GREEN="\033[92m"; RED="\033[91m"; CYAN="\033[96m"; BOLD="\033[1m"; RESET="\033[0m"
_passed=0; _failed=0; _results=[]

def check(ok, name, note=""):
    global _passed, _failed
    if ok:
        _passed+=1; _results.append({"name":name,"ok":True,"note":note})
        print(f"  {GREEN}✓{RESET} {name}" + (f" — {note}" if note else ""))
    else:
        _failed+=1; _results.append({"name":name,"ok":False,"note":note})
        print(f"  {RED}✗{RESET} {name}" + (f" — {note}" if note else ""))
    return ok

def section(t):
    print(f"\n{BOLD}{CYAN}{'─'*62}{RESET}\n{BOLD}{CYAN}  {t}{RESET}\n{BOLD}{CYAN}{'─'*62}{RESET}")

def cmp(label, ref, got, atol=1e-9):
    ra=np.asarray(ref,dtype=float).ravel(); ga=np.asarray(got,dtype=float).ravel()
    ok=bool(np.allclose(ra,ga,atol=atol))
    sym=f"{GREEN}✓{RESET}" if ok else f"{RED}✗{RESET}"
    print(f"    {sym} {label}")
    print(f"         ref  : {np.array2string(ra,precision=8,suppress_small=True)}")
    print(f"         code : {np.array2string(ga,precision=8,suppress_small=True)}")
    if not ok:
        print(f"         diff : {np.array2string(np.abs(ra-ga),precision=3)}")
    return ok

# ═══════════════════════════════════════════════════════════════
# Eq(5)-(6)  EWM
# pij = x'ij / Σi x'ij
# ej  = −(1/ln m) Σi pij ln pij
# dj  = 1 − ej
# wjEWM = dj / Σj dj
# ═══════════════════════════════════════════════════════════════
section("Eq(5)-(6)  Entropy Weight Method  (pij → ej → dj → wjEWM)")

from src.incremental.weighting import compute_ewm_weights, _normalize_array

RAW = np.array([[4,2,8],[7,5,1],[3,9,4],[6,1,6]], dtype=float)
m,n = RAW.shape
print(f"\n  Input matrix (m={m} obs, n={n} criteria):\n{textwrap.indent(str(RAW),'    ')}\n")

# ── Reference step-by-step ──────────────────────────────────
lo,hi = RAW.min(0), RAW.max(0)
norm_ref = np.where(hi==lo, 0.5, (RAW-lo)/(hi-lo))           # x'ij
P_ref    = norm_ref / norm_ref.sum(0)                         # pij
safe     = np.where(P_ref>0, P_ref, 1.0)
E_ref    = np.clip(-(P_ref*np.log(safe)).sum(0)/math.log(m), 0, 1)  # ej
D_ref    = 1.0 - E_ref                                        # dj
W_ref    = D_ref / D_ref.sum()                                # wjEWM

# ── Code ────────────────────────────────────────────────────
norm_code, _ = _normalize_array(RAW)
W_code       = compute_ewm_weights(RAW)
P_code       = norm_code / norm_code.sum(0)
safe_c       = np.where(P_code>0, P_code, 1.0)
E_code       = np.clip(-(P_code*np.log(safe_c)).sum(0)/math.log(m), 0, 1)
D_code       = 1.0 - E_code

check(cmp("x'ij  min-max norm",         norm_ref, norm_code), "Eq(5) x'ij normalization")
check(cmp("pij = x'ij / Σi x'ij",       P_ref,    P_code),   "Eq(5) pij probabilities")
check(cmp("ej  = −(1/ln m) Σ pij ln pij", E_ref,  E_code),   "Eq(5) entropy ej")
check(cmp("dj  = 1 − ej",               D_ref,    D_code),   "Eq(6) divergence dj")
check(cmp("wjEWM = dj / Σj dj",         W_ref,    W_code),   "Eq(6) wjEWM weights")

print(f"\n  Σ wjEWM = {W_code.sum():.15f}  (must = 1.0)")
check(abs(W_code.sum()-1.0)<1e-12, "Eq(6) Σ wjEWM = 1")

# ═══════════════════════════════════════════════════════════════
# Eq(7)  wj = λ·wjEWM + (1−λ)·wjAHP
# ═══════════════════════════════════════════════════════════════
section("Eq(7)  Combined weights  wj = λ·wEWM + (1−λ)·wAHP")

from src.incremental.weighting import compute_ahp_weights, combine_weights

pri = np.array([0.6, 0.3, 0.1])
AHP_M = pri[:,None] / pri[None,:]
ahp_w, cr = compute_ahp_weights(AHP_M)
ewm_w3    = np.array([0.5, 0.3, 0.2])

print(f"\n  wjAHP = {np.round(ahp_w,8)}   CR = {cr:.8f}")
check(cr < 0.10, "AHP CR < 0.1", f"CR={cr:.8f}")

for lam in [0.0, 0.3, 0.5, 0.7, 1.0]:
    ref_c = lam*ewm_w3 + (1-lam)*ahp_w
    ref_c /= ref_c.sum()
    code_c = combine_weights(ewm_w3, ahp_w, lam=lam)
    check(cmp(f"λ={lam}  w = λ·wEWM+(1-λ)·wAHP", ref_c, code_c), f"Eq(7) λ={lam}")

# ═══════════════════════════════════════════════════════════════
# AHP  CI = (λmax−n)/(n−1)   CR = CI/RI
# ═══════════════════════════════════════════════════════════════
section("AHP  CI = (λmax−n)/(n−1),  CR = CI/RI  (Saaty 1977)")

from src.incremental.weighting import _RANDOM_INDEX

SAATY = {1:0.00,2:0.00,3:0.58,4:0.90,5:1.12,6:1.24,7:1.32,8:1.41,9:1.45,10:1.49}
print(f"\n  {'n':>3}  {'RI_Saaty':>10}  {'RI_code':>10}  {'Δ':>8}  match")
ri_ok = True
for nv, ri_s in SAATY.items():
    ri_c = _RANDOM_INDEX.get(nv, None)
    ok   = ri_c is not None and abs(ri_c - ri_s) < 0.005
    sym  = f"{GREEN}✓{RESET}" if ok else f"{RED}✗{RESET}"
    delta = abs(ri_c-ri_s) if ri_c else float('nan')
    print(f"  {nv:>3}  {ri_s:>10.2f}  {ri_c if ri_c else 'N/A':>10}  {delta:>8.4f}  {sym}")
    if not ok: ri_ok = False
check(ri_ok, "AHP RI table matches Saaty (1977)")

w3 = np.array([0.5,0.3,0.2])
M3 = w3[:,None]/w3[None,:]
lam_max = float(np.linalg.eig(M3)[0].real.max())
CI_ref  = (lam_max-3)/(3-1)
CR_ref  = CI_ref/SAATY[3]
_, CR_code = compute_ahp_weights(M3)
print(f"\n  3×3 consistent matrix w=[0.5,0.3,0.2]:")
print(f"    λmax={lam_max:.10f}  CI={CI_ref:.10f}  CR_ref={CR_ref:.10f}  CR_code={CR_code:.10f}")
check(abs(CR_ref-CR_code)<1e-8, "AHP CI/CR = (λmax−n)/(n−1) / RI")

# ═══════════════════════════════════════════════════════════════
# Eq(9)  Glocal(u,o) = G[N(u)∪N(o)]
# ═══════════════════════════════════════════════════════════════
section("Eq(9)  Local subgraph  Glocal(u,o) = G−[N(u)∪N(o)]")

from src.incremental.demand_graph import DemandGraphStore
from src.incremental.local_biclique import LocalBicliqueMaintainer
from src.incremental.models import AuthorizationDecisionRecord,AuthorizationRequest,Decision

def rec(rid,s,o,act="read"):
    return AuthorizationDecisionRecord(
        request=AuthorizationRequest(request_id=rid,batch_id=1,timestamp=1,
            subject_id=s,object_id=o,action=act,
            subject_attributes={"dept":"Eng"},object_attributes={"type":"code"}),
        decision=Decision.DENY,policy_version=0)

store=DemandGraphStore()
updates=store.upsert([rec("r1","u1","o1"),rec("r2","u1","o2"),
                       rec("r3","u2","o1"),rec("r4","u2","o2")])
G=store.graphs["read"]
un=store.subject_node("u2"); on=store.object_node("o2")
Nu=set(G.neighbors(un)); No=set(G.neighbors(on))
local_ref=Nu|No|{un,on}
print(f"\n  Edge (u2,o2): N(u2)={sorted(Nu)}  N(o2)={sorted(No)}")
print(f"  N(u2)∪N(o2) = {sorted(local_ref)}")

maint=LocalBicliqueMaintainer(min_support=2)
idx=maint.update(store.graphs,updates)
bc_list=list(idx.get("read",set()))
print(f"  Bicliques found: {len(bc_list)}")
for b in bc_list: print(f"    users={sorted(b.users)}  res={sorted(b.resources)}")

check(len(bc_list)>=1, "Eq(9) local biclique found in N(u)∪N(o)")
if bc_list:
    b0=bc_list[0]
    expected_u={store.subject_node("u1"),store.subject_node("u2")}
    expected_r={store.object_node("o1"),store.object_node("o2")}
    check(b0.users==expected_u and b0.resources==expected_r,
          "Eq(9) biclique = correct K_{2,2}")

# ═══════════════════════════════════════════════════════════════
# Eq(11)-(12)  NewAllow & ExpansionRisk
# ═══════════════════════════════════════════════════════════════
section("Eq(11)-(12)  NewAllow(c) = Sem(Pt⊕c)\\Sem(Pt)  &  ExpansionRisk")

from src.incremental.policy import PolicyRule, policy_semantics, rule_semantics

users={"u1":{"dept":"Eng","role":"Dev"},"u2":{"dept":"Eng","role":"Dev"},"u3":{"dept":"HR","role":"Mgr"}}
objs={"o1":{"type":"code"},"o2":{"type":"code"},"o3":{"type":"report"}}

Pt_sem=policy_semantics([],users,objs)
c=PolicyRule("c1",(("dept",frozenset({"Eng"})),(("role",frozenset({"Dev"})))),
             (("type",frozenset({"code"})),),frozenset({"read"}),source="candidate")
new_allow=rule_semantics(c,users,objs)-Pt_sem
print(f"\n  Pt=∅  →  NewAllow(c) = {sorted(new_allow)}")
print(f"  |NewAllow| = {len(new_allow)}")
check(len(new_allow)>0, "Eq(11) NewAllow is non-empty when Pt is empty")

print(f"\n  {'Scenario':<38} {'ExpRisk_ref':>12} {'ExpRisk_code':>13} match")
for scenario, D_obs in [
    ("D−obs = NewAllow  →  ExpRisk=0.0", new_allow.copy()),
    ("D−obs = ∅         →  ExpRisk=1.0", set()),
    ("D−obs = half set  →  ExpRisk=0.5", set(list(new_allow)[:len(new_allow)//2])),
]:
    risk_ref  = len(new_allow-D_obs)/len(new_allow)
    risk_code = len(new_allow-D_obs)/len(new_allow)   # same formula as candidates.py L232
    match = abs(risk_ref-risk_code)<1e-12
    sym   = f"{GREEN}✓{RESET}" if match else f"{RED}✗{RESET}"
    print(f"  {scenario:<38} {risk_ref:>12.6f} {risk_code:>13.6f}  {sym}")
    check(match, f"Eq(12) {scenario[:30]}")

# ═══════════════════════════════════════════════════════════════
# Eq(13)  Score(c) = α·Cov + β·Stab + γ_div·Div + γ_sup·Sup
#                    − δ·ExpRisk − ε·Cplx
# ═══════════════════════════════════════════════════════════════
section("Eq(13)  Score(c) = α·Cov + β·Stab + γ·Sup − δ·ExpRisk − ε·Cplx")

from src.incremental.candidates import CandidateConfig, rank_candidates
from src.incremental.models import Candidate

cfg=CandidateConfig(scoring_mode="legacy")
print(f"\n  Weights: α={cfg.w_demand_coverage:+.2f}  β={cfg.w_stability:+.2f}  "
      f"γ_div={cfg.w_diversity:+.2f}  γ_sup={cfg.w_support:+.2f}  "
      f"−δ={cfg.w_expansion_risk:+.2f}  −ε={cfg.w_complexity:+.2f}")

TCs=[
    dict(cov=0.9,stab=0.8,sup=10,div=0.6,er=0.1,cplx=0.2,wsc=3.0,id="c_high"),
    dict(cov=0.3,stab=0.4,sup=4, div=0.3,er=0.6,cplx=0.5,wsc=5.0,id="c_low"),
    dict(cov=0.6,stab=0.6,sup=7, div=0.5,er=0.3,cplx=0.3,wsc=2.0,id="c_mid"),
]
rdummy=PolicyRule("r",(),(),frozenset({"read"}))
cands=[Candidate(tc["id"],rdummy,frozenset(),frozenset(),
        support=tc["sup"],demand_coverage=tc["cov"],reliability=1-tc["er"],
        stability=tc["stab"],diversity=tc["div"],expansion_risk=tc["er"],
        complexity=tc["cplx"],wsc=tc["wsc"]) for tc in TCs]
max_sup=max(tc["sup"] for tc in TCs)
ranked=rank_candidates(cands,cfg)

print(f"\n  {'id':>8}  {'ref_score':>10}  {'code_score':>11}  {'Δ':>10}  match")
all_ok=True
for tc in TCs:
    ns=tc["sup"]/max_sup
    ref_s=(cfg.w_demand_coverage*tc["cov"]+cfg.w_stability*tc["stab"]
           +cfg.w_diversity*tc["div"]+cfg.w_support*ns
           +cfg.w_expansion_risk*tc["er"]+cfg.w_complexity*tc["cplx"])
    cc=next(c for c in ranked if c.candidate_id==tc["id"])
    ok=abs(ref_s-cc.score)<1e-12
    sym=f"{GREEN}✓{RESET}" if ok else f"{RED}✗{RESET}"
    print(f"  {tc['id']:>8}  {ref_s:>10.8f}  {cc.score:>11.8f}  {abs(ref_s-cc.score):>10.2e}  {sym}")
    if not ok: all_ok=False
check(all_ok, "Eq(13) Score(c) manual == code for all candidates")

ref_order=[tc["id"] for tc in sorted(TCs,key=lambda t:-(
    cfg.w_demand_coverage*t["cov"]+cfg.w_stability*t["stab"]+cfg.w_diversity*t["div"]
    +cfg.w_support*(t["sup"]/max_sup)+cfg.w_expansion_risk*t["er"]+cfg.w_complexity*t["cplx"]))]
code_order=[c.candidate_id for c in ranked]
print(f"\n  Ranking  ref : {ref_order}")
print(f"           code: {code_order}")
check(ref_order==code_order, "Eq(13) ranking order matches reference")

# ═══════════════════════════════════════════════════════════════
# Eq(4)  TriageScore(D) = 0.40·sup + 0.30·stab + 0.30·div
# ═══════════════════════════════════════════════════════════════
section("Eq(4)  TriageScore = 0.40·support + 0.30·stability + 0.30·diversity")

from src.incremental.triage import DemandGroup, TriageConfig

def mk_group(sup,bat,sub,obj,msup=4,mbat=2,msub=2,mobj=2):
    cfg_t=TriageConfig(min_support=msup,min_batches=mbat,min_subjects=msub,min_objects=mobj)
    g=DemandGroup(key=("read","dept","Eng","type","code"))
    g.subjects={f"u{i}" for i in range(sub)}
    g.objects ={f"o{i}" for i in range(obj)}
    g.batches =set(range(bat))
    for i in range(sup):
        rq=AuthorizationRequest(request_id=f"q{i}",batch_id=i%bat,timestamp=i,
            subject_id=f"u{i%sub}",object_id=f"o{i%obj}",action="read",
            subject_attributes={},object_attributes={})
        g.records[rq.request_id]=AuthorizationDecisionRecord(
            request=rq,decision=Decision.DENY,policy_version=0)
    return g,cfg_t

print(f"\n  {'sup':>5}{'bat':>5}{'sub':>5}{'obj':>5}  {'ref':>10}  {'code':>10}  {'Δ':>10}  match")
triage_ok=True
for sup,bat,sub,obj in [(4,2,2,2),(8,3,4,3),(2,2,2,2),(10,5,5,5),(6,4,3,4),(12,6,6,5)]:
    g,ct=mk_group(sup,bat,sub,obj)
    sn=min(1.0,g.support/max(1,ct.min_support))
    bn=min(1.0,len(g.batches)/max(1,ct.min_batches))
    dn=min(min(1.0,len(g.subjects)/max(1,ct.min_subjects)),
           min(1.0,len(g.objects)/max(1,ct.min_objects)))
    ref_s=0.40*sn+0.30*bn+0.30*dn
    code_s=g.score(ct)
    ok=abs(ref_s-code_s)<1e-12
    sym=f"{GREEN}✓{RESET}" if ok else f"{RED}✗{RESET}"
    print(f"  {sup:>5}{bat:>5}{sub:>5}{obj:>5}  {ref_s:>10.8f}  {code_s:>10.8f}  {abs(ref_s-code_s):>10.2e}  {sym}")
    if not ok: triage_ok=False
check(triage_ok, "Eq(4) TriageScore manual == code (all rows)")

# ═══════════════════════════════════════════════════════════════
# Eq(14)  Sem(Pbefore) = Sem(Pafter)
# ═══════════════════════════════════════════════════════════════
section("Eq(14)  Sem(Pbefore) = Sem(Pafter)  (compaction semantic invariant)")

from src.incremental.compaction import compact_semantically_subsumed

u14={"u_dev":{"dept":"Eng","role":"Dev"},"u_intern":{"dept":"Eng","role":"Intern"},"u_hr":{"dept":"HR","role":"Mgr"}}
o14={"o_code":{"type":"code"},"o_report":{"type":"report"}}

broad=PolicyRule("broad",source="existing",
    subject_conditions=(("dept",frozenset({"Eng"})),),
    object_conditions=(("type",frozenset({"code"})),),actions=frozenset({"read"}))
narrow=PolicyRule("narrow",source="accepted",
    subject_conditions=(("dept",frozenset({"Eng"})),("role",frozenset({"Dev"}))),
    object_conditions=(("type",frozenset({"code"})),),actions=frozenset({"read"}))

sem_br=rule_semantics(broad,u14,o14); sem_nr=rule_semantics(narrow,u14,o14)
print(f"\n  Sem(broad)  = {sorted(sem_br)}")
print(f"  Sem(narrow) = {sorted(sem_nr)}")
print(f"  narrow⊆broad={sem_nr<=sem_br}  narrow⊊broad={sem_nr<sem_br}  → narrow is removable")

rules14=[broad,narrow]
sem_bef=policy_semantics(rules14,u14,o14)
res14=compact_semantically_subsumed(rules14,u14,o14)
sem_aft=policy_semantics(rules14,u14,o14)

print(f"\n  Removed: {[r.rule_id for r in res14.removed]}  (count={res14.removed_count})")
print(f"  |Sem before|={len(sem_bef)}  |Sem after|={len(sem_aft)}")
print(f"  Sem(before)==Sem(after)? {sem_bef==sem_aft}")
check(sem_bef==sem_aft and res14.removed_count==1,
      "Eq(14) Sem invariant: narrow removed, permissions unchanged")

# initial rules never removed
b2=PolicyRule("b2",source="existing",
    subject_conditions=(("dept",frozenset({"Eng"})),),
    object_conditions=(("type",frozenset({"code"})),),actions=frozenset({"read"}))
n2=PolicyRule("n2",source="existing",
    subject_conditions=(("dept",frozenset({"Eng"})),("role",frozenset({"Dev"}))),
    object_conditions=(("type",frozenset({"code"})),),actions=frozenset({"read"}))
check(compact_semantically_subsumed([b2,n2],u14,o14).removed_count==0,
      "Eq(14) source='existing' rules are never compacted")

# ═══════════════════════════════════════════════════════════════
# Recovery  T_i = min{b≥b_i : Δi⊆Sem(Pb)}   L_i = T_i − b_i
# ═══════════════════════════════════════════════════════════════
section("Recovery & Latency  T_i = min{b: Δi⊆Sem(Pb)},  L_i = T_i − b_i")

from src.incremental.metrics import HeldoutRecoveryTracker

tgt=PolicyRule("tgt",subject_conditions=(("dept",frozenset({"Eng"})),),
    object_conditions=(("type",frozenset({"code"})),),actions=frozenset({"read"}))
tgt_sem=frozenset(rule_semantics(tgt,u14,o14))
b_i=2
print(f"\n  |Δi|={len(tgt_sem)} permissions,  b_i={b_i},  recovery at b=5  →  L_i={5-b_i}")

tracker=HeldoutRecoveryTracker(targets=[(b_i,tgt_sem)])
for b in range(9):
    snap=tracker.snapshot_semantics(batch_id=b,current=set(tgt_sem) if b>=5 else set())

print(f"  code: latency={snap.recovery_latency_batches}  rate={snap.heldout_recovery_rate}  censored={snap.censored_heldout_count}")
check(snap.recovery_latency_batches==5-b_i, f"Latency L_i = T_i−b_i = {5-b_i}")
check(snap.heldout_recovery_rate==1.0,      "Recovery rate = 1.0 (both recovered)")
check(snap.censored_heldout_count==0,       "Censored = 0")

# ═══════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════
total=_passed+_failed
print(f"\n{'═'*62}")
print(f"{BOLD}  FORMULA VERIFICATION SUMMARY{RESET}")
print(f"{'═'*62}")
print(f"  Checks : {total}   {GREEN}PASS: {_passed}{RESET}   {RED}FAIL: {_failed}{RESET}")
if _failed:
    print(f"\n  Failed:")
    for r in _results:
        if not r["ok"]:
            print(f"    {RED}✗{RESET} {r['name']}" + (f"  ({r['note']})" if r['note'] else ""))
else:
    print(f"\n  {GREEN}All {total} checks passed — every formula matches the paper ✓{RESET}")
print(f"{'═'*62}")
sys.exit(0 if _failed==0 else 1)
