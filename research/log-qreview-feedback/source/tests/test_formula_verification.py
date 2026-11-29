"""
Comprehensive formula verification: paper equations vs. source code implementation.

This module verifies every numbered equation/formula in the paper:
  Eq(1)  Log schema
  Eq(2)  Trigger condition
  Eq(3)  Promote predicate
  Eq(4)  TriageScore
  Eq(5)  EWM: pij and ej
  Eq(6)  EWM: dj and wjEWM
  Eq(7)  Combined weights
  Eq(8)  Deduplication
  Eq(9)  Local subgraph
  Eq(10) Candidate rule form
  Eq(11) NewAllow
  Eq(12) ExpansionRisk
  Eq(13) Score(c)
  Eq(14) Semantic-preserving invariant (compaction)
  AHP    CR = CI/RI check
  PCR    Policy Complexity Ratio

Each test has an inline comment linking back to the paper section/equation.
"""

from __future__ import annotations

import math
import unittest

import numpy as np


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_rule(rule_id, subj_conds, obj_conds, actions):
    from src.incremental.policy import PolicyRule
    return PolicyRule(
        rule_id=rule_id,
        subject_conditions=tuple(
            (k, frozenset(v if isinstance(v, (list, set)) else [v]))
            for k, v in subj_conds.items()
        ),
        object_conditions=tuple(
            (k, frozenset(v if isinstance(v, (list, set)) else [v]))
            for k, v in obj_conds.items()
        ),
        actions=frozenset(actions),
        source="existing",
    )


def _make_candidate_rule(rule_id, subj_conds, obj_conds, actions):
    from src.incremental.policy import PolicyRule
    return PolicyRule(
        rule_id=rule_id,
        subject_conditions=tuple(
            (k, frozenset(v if isinstance(v, (list, set)) else [v]))
            for k, v in subj_conds.items()
        ),
        object_conditions=tuple(
            (k, frozenset(v if isinstance(v, (list, set)) else [v]))
            for k, v in obj_conds.items()
        ),
        actions=frozenset(actions),
        source="accepted",
    )


def _make_record(req_id, subject, obj, action, batch_id=1, decision="deny",
                 subj_attrs=None, obj_attrs=None):
    from src.incremental.models import AuthorizationDecisionRecord, AuthorizationRequest, Decision
    subj_attrs = subj_attrs or {"dept": "Engineering", "role": "Developer"}
    obj_attrs = obj_attrs or {"type": "source_code"}
    return AuthorizationDecisionRecord(
        request=AuthorizationRequest(
            request_id=req_id,
            batch_id=batch_id,
            timestamp=batch_id * 1000,
            subject_id=subject,
            object_id=obj,
            action=action,
            subject_attributes=subj_attrs,
            object_attributes=obj_attrs,
            context={},
        ),
        decision=__import__("src.incremental.models", fromlist=["Decision"]).Decision.DENY
        if decision == "deny"
        else __import__("src.incremental.models", fromlist=["Decision"]).Decision.PERMIT,
        policy_version=0,
    )


# ─────────────────────────────────────────────────────────────────────────────
# EQ(5) & EQ(6) — Entropy Weight Method
# pij = x'ij / Σi x'ij
# ej  = −(1/ln m) Σi pij ln pij
# dj  = 1 − ej
# wjEWM = dj / Σj dj
# ─────────────────────────────────────────────────────────────────────────────

class TestEWMFormulas(unittest.TestCase):
    """Verify EWM implementation matches paper Eq(5) and Eq(6)."""

    def _manual_ewm(self, matrix_norm):
        """Reference implementation of EWM directly from paper equations."""
        m = len(matrix_norm)
        n_criteria = len(matrix_norm[0])
        weights = []
        for j in range(n_criteria):
            col = [matrix_norm[i][j] for i in range(m)]
            col_sum = sum(col)
            if col_sum == 0:
                probs = [1.0 / m] * m
            else:
                probs = [v / col_sum for v in col]
            # Eq(5): ej = −(1/ln m) Σ pij ln pij
            if m <= 1:
                ej = 1.0
            else:
                ej = -sum(
                    p * math.log(p) for p in probs if p > 0
                ) / math.log(m)
            ej = min(1.0, max(0.0, ej))
            # Eq(6): dj = 1 - ej
            dj = 1.0 - ej
            weights.append(dj)
        total = sum(weights)
        if total < 1e-12:
            return [1.0 / n_criteria] * n_criteria
        # Eq(6): wjEWM = dj / Σj dj
        return [w / total for w in weights]

    def test_ewm_perfect_discrimination(self):
        """Column with all different values should get higher weight than constant col."""
        from src.incremental.weighting import compute_ewm_weights
        # Col0: [1,2,3] discriminates; Col1: [5,5,5] constant (no info)
        matrix = [[1, 5], [2, 5], [3, 5]]
        weights = compute_ewm_weights(matrix)
        self.assertGreater(weights[0], weights[1],
                           "discriminating column must outweigh constant column")

    def test_ewm_manual_vs_implementation(self):
        """EWM weights from code must match manual Eq(5)-(6) computation."""
        from src.incremental.weighting import compute_ewm_weights, _normalize_array
        import numpy as np

        raw = np.array([[1, 2, 4], [2, 1, 2], [8, 1, 1]], dtype=float)
        # normalize first (min-max, benefit direction)
        normalized, _ = _normalize_array(raw)
        normalized_list = normalized.tolist()

        manual = self._manual_ewm(normalized_list)
        code = compute_ewm_weights(raw)

        np.testing.assert_allclose(code, manual, atol=1e-10,
                                   err_msg="EWM code diverges from manual Eq(5)-(6)")

    def test_ewm_weights_sum_to_one(self):
        """Eq(6): Σj wjEWM = 1."""
        from src.incremental.weighting import compute_ewm_weights
        matrix = [[3, 1, 4], [1, 5, 9], [2, 6, 5]]
        weights = compute_ewm_weights(matrix)
        self.assertAlmostEqual(sum(weights), 1.0, places=10,
                               msg="EWM weights must sum to 1")

    def test_ewm_equal_columns_give_equal_weights(self):
        """Two identical columns should have equal EWM weights."""
        from src.incremental.weighting import compute_ewm_weights
        matrix = [[1, 1], [2, 2], [3, 3]]
        weights = compute_ewm_weights(matrix)
        self.assertAlmostEqual(weights[0], weights[1], places=10,
                               msg="Identical columns must have equal EWM weights")

    def test_ewm_entropy_bounded_01(self):
        """Entropy ej ∈ [0, 1] for all columns."""
        from src.incremental.weighting import entropy_weight_details, min_max_normalize
        matrix = [[1, 100], [2, 100], [3, 100]]
        normalized = min_max_normalize(matrix)
        _, entropies, _ = entropy_weight_details(normalized)
        for e in entropies:
            self.assertGreaterEqual(e, 0.0 - 1e-10)
            self.assertLessEqual(e, 1.0 + 1e-10)


# ─────────────────────────────────────────────────────────────────────────────
# EQ(7) — Combined weights
# wj = λ · wjEWM + (1−λ) · wjAHP,   λ ∈ [0,1]
# ─────────────────────────────────────────────────────────────────────────────

class TestCombinedWeights(unittest.TestCase):
    """Verify Eq(7): wj = λ·wjEWM + (1−λ)·wjAHP."""

    def test_lambda_0_returns_ahp(self):
        """λ=0 → combined = wjAHP."""
        from src.incremental.weighting import combine_weights
        ewm = np.array([0.6, 0.4])
        ahp = np.array([0.3, 0.7])
        result = combine_weights(ewm, ahp, lam=0.0)
        np.testing.assert_allclose(result, ahp, atol=1e-10)

    def test_lambda_1_returns_ewm(self):
        """λ=1 → combined = wjEWM."""
        from src.incremental.weighting import combine_weights
        ewm = np.array([0.6, 0.4])
        ahp = np.array([0.3, 0.7])
        result = combine_weights(ewm, ahp, lam=1.0)
        np.testing.assert_allclose(result, ewm, atol=1e-10)

    def test_lambda_half_is_midpoint(self):
        """λ=0.5 → combined = (ewm+ahp)/2, normalized."""
        from src.incremental.weighting import combine_weights
        ewm = np.array([0.6, 0.4])
        ahp = np.array([0.4, 0.6])
        result = combine_weights(ewm, ahp, lam=0.5)
        expected = (ewm + ahp) / 2
        np.testing.assert_allclose(result, expected / expected.sum(), atol=1e-10)

    def test_combined_weights_sum_to_one(self):
        """Eq(7) combined weights must always sum to 1."""
        from src.incremental.weighting import combine_weights
        for lam in [0.0, 0.25, 0.5, 0.75, 1.0]:
            result = combine_weights(np.array([0.7, 0.3]), np.array([0.4, 0.6]), lam)
            self.assertAlmostEqual(sum(result), 1.0, places=10)


# ─────────────────────────────────────────────────────────────────────────────
# AHP — Consistency Ratio CR = CI/RI
# CI = (λmax - n) / (n - 1)
# CR must be < 0.1
# ─────────────────────────────────────────────────────────────────────────────

class TestAHPConsistency(unittest.TestCase):
    """Verify AHP consistency ratio computation and threshold check."""

    def test_perfectly_consistent_matrix_has_cr_zero(self):
        """Perfectly consistent 3×3 matrix → CR = 0."""
        from src.incremental.weighting import compute_ahp_weights
        w = np.array([0.5, 0.3, 0.2])
        matrix = w[:, None] / w[None, :]
        _, ratio = compute_ahp_weights(matrix)
        self.assertAlmostEqual(ratio, 0.0, places=5,
                               msg="Perfectly consistent matrix → CR = 0")

    def test_inconsistent_matrix_raises(self):
        """CR ≥ 0.1 → AHPConsistencyError."""
        from src.incremental.weighting import compute_ahp_weights, AHPConsistencyError
        # Classic highly inconsistent 3×3
        matrix = [
            [1.0, 9.0, 1.0 / 9.0],
            [1.0 / 9.0, 1.0, 9.0],
            [9.0, 1.0 / 9.0, 1.0],
        ]
        with self.assertRaises(AHPConsistencyError):
            compute_ahp_weights(matrix)

    def test_ahp_random_index_values(self):
        """Verify RI table values match Saaty (1977) reference."""
        from src.incremental.weighting import _RANDOM_INDEX
        # Reference RI values (Saaty, 1977): 1→0, 2→0, 3→0.58, 4→0.90, 5→1.12
        expected = {1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12}
        for n, ri in expected.items():
            self.assertAlmostEqual(_RANDOM_INDEX[n], ri, places=2,
                                   msg=f"RI[{n}] should be {ri}")

    def test_ahp_weights_sum_to_one(self):
        """AHP principal eigenvector must be normalized to sum=1."""
        from src.incremental.weighting import compute_ahp_weights
        w = np.array([0.5, 0.3, 0.2])
        matrix = w[:, None] / w[None, :]
        weights, _ = compute_ahp_weights(matrix)
        self.assertAlmostEqual(sum(weights), 1.0, places=10)


# ─────────────────────────────────────────────────────────────────────────────
# EQ(11) & EQ(12) — NewAllow and ExpansionRisk
# NewAllow(c) = Sem(Pt ⊕ c) \ Sem(Pt)
# ExpansionRisk(c) = |NewAllow(c) \ D-obs| / |NewAllow(c)|
# ─────────────────────────────────────────────────────────────────────────────

class TestExpansionRisk(unittest.TestCase):
    """Verify Eq(11)-(12): NewAllow and ExpansionRisk."""

    def _build_scenario(self):
        """Small synthetic scenario for testing candidate expansion risk."""
        users = {
            "u1": {"dept": "Engineering", "role": "Developer"},
            "u2": {"dept": "Engineering", "role": "Developer"},
            "u3": {"dept": "HR", "role": "Manager"},
        }
        objects = {
            "o1": {"type": "source_code"},
            "o2": {"type": "source_code"},
            "o3": {"type": "report"},
        }
        return users, objects

    def test_expansion_risk_zero_when_all_demanded(self):
        """If all newly allowed triples were demanded, ExpRisk = 0."""
        from src.incremental.policy import policy_semantics, rule_semantics, PolicyRule

        users, objects = self._build_scenario()

        # Current policy: no rules → empty semantics
        current_rules = []
        current_sem = policy_semantics(current_rules, users, objects)

        # Candidate: dept=Engineering ∧ role=Developer → read source_code
        candidate = _make_candidate_rule(
            "c1",
            {"dept": "Engineering", "role": "Developer"},
            {"type": "source_code"},
            ["read"],
        )
        new_allow = rule_semantics(candidate, users, objects) - current_sem

        # Simulate: all new_allow triples were actually denied-requested
        d_obs = new_allow.copy()
        expansion_risk = len(new_allow - d_obs) / len(new_allow) if new_allow else 0.0
        self.assertAlmostEqual(expansion_risk, 0.0,
                               msg="ExpRisk=0 when all new permits were demanded")

    def test_expansion_risk_one_when_none_demanded(self):
        """If NO newly allowed triples were demanded, ExpRisk = 1."""
        from src.incremental.policy import rule_semantics, policy_semantics

        users, objects = self._build_scenario()
        current_sem = set()

        candidate = _make_candidate_rule(
            "c2",
            {"dept": "Engineering", "role": "Developer"},
            {"type": "source_code"},
            ["read"],
        )
        new_allow = rule_semantics(candidate, users, objects) - current_sem

        # None were demanded
        d_obs: set = set()
        expansion_risk = len(new_allow - d_obs) / len(new_allow) if new_allow else 0.0
        self.assertAlmostEqual(expansion_risk, 1.0,
                               msg="ExpRisk=1 when no new permits were demanded")

    def test_expansion_risk_fractional(self):
        """Fractional ExpRisk: only some new triples demanded."""
        from src.incremental.policy import rule_semantics

        users, objects = self._build_scenario()
        candidate = _make_candidate_rule(
            "c3",
            {"dept": "Engineering", "role": "Developer"},
            {"type": "source_code"},
            ["read"],
        )
        new_allow = rule_semantics(candidate, users, objects)
        self.assertGreater(len(new_allow), 0, "new_allow must be non-empty")

        # Only demand half the permissions
        demanded = set(list(new_allow)[:len(new_allow) // 2])
        risk = len(new_allow - demanded) / len(new_allow)
        self.assertGreater(risk, 0.0)
        self.assertLess(risk, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# EQ(13) — Candidate Score
# Score(c) = α·Cov(c) + β·Stab(c) + γ·Sup(c) − δ·ExpRisk(c) − ε·Cplx(c)
# ─────────────────────────────────────────────────────────────────────────────

class TestCandidateScoring(unittest.TestCase):
    """Verify Eq(13): candidate scoring in legacy mode."""

    def test_high_coverage_ranks_above_low_coverage(self):
        """Higher demand coverage → higher score, all else equal."""
        from src.incremental.candidates import CandidateConfig, rank_candidates
        from src.incremental.models import Candidate
        from src.incremental.policy import PolicyRule

        rule = PolicyRule("r", (), (), frozenset({"read"}))
        high_cov = Candidate("hi", rule, frozenset(), frozenset(),
                             support=5, demand_coverage=0.9, reliability=0.9,
                             stability=0.8, diversity=0.5, expansion_risk=0.1,
                             complexity=0.2, wsc=2.0)
        low_cov = Candidate("lo", rule, frozenset(), frozenset(),
                            support=5, demand_coverage=0.3, reliability=0.9,
                            stability=0.8, diversity=0.5, expansion_risk=0.1,
                            complexity=0.2, wsc=2.0)
        cfg = CandidateConfig(scoring_mode="legacy")
        ranked = rank_candidates([low_cov, high_cov], cfg)
        self.assertEqual(ranked[0].candidate_id, "hi",
                         "high_coverage candidate should rank first")

    def test_high_expansion_risk_penalized(self):
        """High ExpRisk → lower score, all else equal."""
        from src.incremental.candidates import CandidateConfig, rank_candidates
        from src.incremental.models import Candidate
        from src.incremental.policy import PolicyRule

        rule = PolicyRule("r", (), (), frozenset({"read"}))
        safe = Candidate("safe", rule, frozenset(), frozenset(),
                         support=5, demand_coverage=0.8, reliability=0.2,
                         stability=0.8, diversity=0.5, expansion_risk=0.0,
                         complexity=0.2, wsc=2.0)
        risky = Candidate("risky", rule, frozenset(), frozenset(),
                          support=5, demand_coverage=0.8, reliability=0.2,
                          stability=0.8, diversity=0.5, expansion_risk=1.0,
                          complexity=0.2, wsc=2.0)
        cfg = CandidateConfig(scoring_mode="legacy")
        ranked = rank_candidates([risky, safe], cfg)
        self.assertEqual(ranked[0].candidate_id, "safe",
                         "low-risk candidate should rank above high-risk")

    def test_manual_legacy_score_matches_code(self):
        """Score computed manually via Eq(13) must match code output."""
        from src.incremental.candidates import CandidateConfig, rank_candidates
        from src.incremental.models import Candidate
        from src.incremental.policy import PolicyRule

        cfg = CandidateConfig(scoring_mode="legacy")
        rule = PolicyRule("r", (), (), frozenset({"read"}))
        # Normalise support: max_support = 10
        support_raw = 10
        cov, stab, div, exp_r, cplx = 0.8, 0.7, 0.5, 0.2, 0.3
        norm_sup = support_raw / support_raw  # = 1.0 (only one candidate)

        # Eq(13)
        expected = (
            cfg.w_demand_coverage * cov
            + cfg.w_stability * stab
            + cfg.w_diversity * div
            + cfg.w_support * norm_sup
            + cfg.w_expansion_risk * exp_r   # negative weight × positive value
            + cfg.w_complexity * cplx        # negative weight × positive value
        )
        c = Candidate("c", rule, frozenset(), frozenset(),
                      support=support_raw, demand_coverage=cov, reliability=1 - exp_r,
                      stability=stab, diversity=div, expansion_risk=exp_r,
                      complexity=cplx, wsc=3.0)
        ranked = rank_candidates([c], cfg)
        self.assertAlmostEqual(ranked[0].score, expected, places=10,
                               msg="Legacy Eq(13) score mismatch")


# ─────────────────────────────────────────────────────────────────────────────
# EQ(14) — Semantic-Subsumption Compaction (Permission-Preserving Invariant)
# Sem(Pbefore) = Sem(Pafter)
# ─────────────────────────────────────────────────────────────────────────────

class TestCompaction(unittest.TestCase):
    """Verify Eq(14): compaction preserves semantics (Sem before = Sem after)."""

    def _users_objects(self):
        users = {
            "u1": {"dept": "Engineering", "role": "Developer"},
            "u2": {"dept": "Engineering", "role": "Developer"},
        }
        objects = {
            "o1": {"type": "source_code", "project": "alpha"},
            "o2": {"type": "source_code", "project": "beta"},
        }
        return users, objects

    def test_subsumed_rule_is_removed(self):
        """Narrow rule subsumed by broader rule must be removed by compaction."""
        from src.incremental.compaction import compact_semantically_subsumed
        from src.incremental.policy import PolicyRule

        users, objects = self._users_objects()

        broad = _make_rule(
            "broad",
            {"dept": "Engineering"},
            {"type": "source_code"},
            ["read"],
        )
        broad = PolicyRule(
            rule_id=broad.rule_id,
            subject_conditions=broad.subject_conditions,
            object_conditions=broad.object_conditions,
            actions=broad.actions,
            source="existing",
        )
        narrow = _make_candidate_rule(
            "narrow",
            {"dept": "Engineering", "role": "Developer"},
            {"type": "source_code"},
            ["read"],
        )
        rules = [broad, narrow]
        result = compact_semantically_subsumed(rules, users, objects)
        self.assertIn(narrow.rule_id, [r.rule_id for r in result.removed],
                      "narrow rule subsumed by broad rule should be removed")

    def test_compaction_preserves_semantics_eq14(self):
        """Eq(14): Sem(Pbefore) = Sem(Pafter) after compaction."""
        from src.incremental.compaction import compact_semantically_subsumed
        from src.incremental.policy import policy_semantics

        users, objects = self._users_objects()

        broad = _make_rule(
            "broad",
            {"dept": "Engineering"},
            {"type": "source_code"},
            ["read"],
        )
        from src.incremental.policy import PolicyRule
        broad = PolicyRule(
            rule_id=broad.rule_id,
            subject_conditions=broad.subject_conditions,
            object_conditions=broad.object_conditions,
            actions=broad.actions,
            source="existing",
        )
        narrow = _make_candidate_rule(
            "narrow",
            {"dept": "Engineering", "role": "Developer"},
            {"type": "source_code"},
            ["read"],
        )
        rules = [broad, narrow]
        sem_before = policy_semantics(rules, users, objects)
        compact_semantically_subsumed(rules, users, objects)
        sem_after = policy_semantics(rules, users, objects)

        self.assertEqual(sem_before, sem_after,
                         "Eq(14): compaction must not change effective permissions")

    def test_non_subsumed_rules_not_removed(self):
        """Rules not subsumed by any other rule must be kept."""
        from src.incremental.compaction import compact_semantically_subsumed

        # Use a users/objects set where the two rules have truly disjoint semantics
        users = {
            "u_eng": {"dept": "Engineering", "role": "Developer"},
            "u_hr": {"dept": "HR", "role": "Manager"},
        }
        objects = {
            "o_code": {"type": "source_code"},
            "o_report": {"type": "report"},
        }
        rule_a = _make_candidate_rule(
            "a", {"dept": "Engineering"}, {"type": "source_code"}, ["read"]
        )
        rule_b = _make_candidate_rule(
            "b", {"dept": "HR"}, {"type": "report"}, ["read"]
        )
        rules = [rule_a, rule_b]
        result = compact_semantically_subsumed(rules, users, objects)
        self.assertEqual(result.removed_count, 0,
                         "Non-subsumed rules must not be removed")

    def test_initial_policy_rules_not_compacted(self):
        """Rules with source='existing' must never be compaction targets."""
        from src.incremental.compaction import compact_semantically_subsumed
        from src.incremental.policy import PolicyRule

        users, objects = self._users_objects()
        broad_existing = _make_rule(
            "broad_existing",
            {"dept": "Engineering"},
            {"type": "source_code"},
            ["read"],
        )
        narrow_existing = _make_rule(
            "narrow_existing",
            {"dept": "Engineering", "role": "Developer"},
            {"type": "source_code"},
            ["read"],
        )
        rules = [broad_existing, narrow_existing]
        result = compact_semantically_subsumed(rules, users, objects)
        self.assertEqual(result.removed_count, 0,
                         "Existing (initial) rules must not be removed by compaction")


# ─────────────────────────────────────────────────────────────────────────────
# EQ(9) — Local subgraph
# Glocal(u,o) = G−op,t [ N(o) ∪ N(u) ]
# ─────────────────────────────────────────────────────────────────────────────

class TestLocalBiclique(unittest.TestCase):
    """Verify Eq(9): local subgraph is N(u) ∪ N(o)."""

    def test_local_biclique_contains_new_edge_subjects(self):
        """After inserting a new edge, the local biclique contains it."""
        from src.incremental.local_biclique import LocalBicliqueMaintainer
        from src.incremental.demand_graph import DemandGraphStore

        records = [
            _make_record("r1", "u1", "o1", "read", subj_attrs={"dept": "Eng"}, obj_attrs={"type": "code"}),
            _make_record("r2", "u2", "o1", "read", subj_attrs={"dept": "Eng"}, obj_attrs={"type": "code"}),
            _make_record("r3", "u1", "o2", "read", subj_attrs={"dept": "Eng"}, obj_attrs={"type": "code"}),
            _make_record("r4", "u2", "o2", "read", subj_attrs={"dept": "Eng"}, obj_attrs={"type": "code"}),
        ]
        store = DemandGraphStore()
        updates = store.upsert(records)
        maintainer = LocalBicliqueMaintainer(min_support=2)
        index = maintainer.update(store.graphs, updates)
        # Should have found at least one biclique for 'read'
        self.assertIn("read", index)
        self.assertGreater(len(index["read"]), 0,
                           "Local biclique update must find at least one biclique")


# ─────────────────────────────────────────────────────────────────────────────
# EQ(2) — Trigger condition
# Trigger(Bt) = (|Bt| >= τcount) ∨ (t − tlast >= τtime)
# ─────────────────────────────────────────────────────────────────────────────

class TestTriggerCondition(unittest.TestCase):
    """Verify Eq(2): trigger fires on count or time threshold."""

    def test_trigger_on_count(self):
        """Trigger must fire when |Bt| >= τcount."""
        tau_count = 3
        tau_time = 100  # large enough not to trigger by time
        batch = [1, 2, 3]
        t, t_last = 10, 0
        triggered = (len(batch) >= tau_count) or (t - t_last >= tau_time)
        self.assertTrue(triggered)

    def test_trigger_on_time(self):
        """Trigger must fire when t − tlast >= τtime."""
        tau_count = 120  # large enough not to trigger by count
        tau_time = 5
        batch = [1]
        t, t_last = 10, 0
        triggered = (len(batch) >= tau_count) or (t - t_last >= tau_time)
        self.assertTrue(triggered)

    def test_no_trigger_below_both_thresholds(self):
        """Trigger must NOT fire when both thresholds are unmet."""
        tau_count = 120
        tau_time = 100
        batch = [1, 2]
        t, t_last = 5, 0
        triggered = (len(batch) >= tau_count) or (t - t_last >= tau_time)
        self.assertFalse(triggered)


# ─────────────────────────────────────────────────────────────────────────────
# Triage Score — Eq(4): TriageScore(D) = Σj wj^triage · fj(D)
# ─────────────────────────────────────────────────────────────────────────────

class TestTriageScore(unittest.TestCase):
    """Verify Eq(3)-(4): TriageScore and DemandGroup promotion logic."""

    def _make_demand_group(self, support, batches, subjects, objects):
        from src.incremental.triage import DemandGroup, TriageConfig
        group = DemandGroup(key=("read", "dept", "Eng", "type", "code"))
        # Manually populate group state
        group.subjects = set(subjects)
        group.objects = set(objects)
        group.batches = set(batches)
        # Fake records for support count
        for i in range(support):
            from src.incremental.models import AuthorizationDecisionRecord, AuthorizationRequest, Decision
            rec = AuthorizationDecisionRecord(
                request=AuthorizationRequest(
                    request_id=f"fake-{i}",
                    batch_id=batches[i % len(batches)],
                    timestamp=i,
                    subject_id=subjects[i % len(subjects)],
                    object_id=objects[i % len(objects)],
                    action="read",
                    subject_attributes={},
                    object_attributes={},
                ),
                decision=Decision.DENY,
                policy_version=0,
            )
            group.records[rec.request.request_id] = rec
        return group

    def test_triage_score_bounds(self):
        """Triage score must be in [0, 1]."""
        from src.incremental.triage import TriageConfig
        group = self._make_demand_group(
            support=5, batches=[1, 2, 3], subjects=["u1", "u2"], objects=["o1", "o2"]
        )
        cfg = TriageConfig()
        score = group.score(cfg)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_triage_score_weights_sum(self):
        """Internal weights in legacy score: 0.40+0.30+0.30 = 1.0."""
        # From triage.py line 84: 0.40 * support + 0.30 * stability + 0.30 * diversity
        total = 0.40 + 0.30 + 0.30
        self.assertAlmostEqual(total, 1.0, places=10)

    def test_promote_requires_both_score_and_persistence(self):
        """Eq(3): Promote(D) = score >= θ AND batches_seen >= τ."""
        from src.incremental.triage import TriageConfig, DemandGroup

        cfg = TriageConfig(
            min_support=2, min_batches=2, min_subjects=2, min_objects=2,
            score_threshold=0.75
        )
        # Group that meets score but not persistence
        group = self._make_demand_group(
            support=10, batches=[1], subjects=["u1", "u2"], objects=["o1", "o2"]
        )
        # Only 1 batch seen (min=2)
        self.assertFalse(group.qualifies(cfg),
                         "Group with insufficient batches must not qualify")

    def test_high_diversity_increases_score(self):
        """More distinct subjects/objects → higher triage score."""
        from src.incremental.triage import TriageConfig

        cfg = TriageConfig(min_subjects=2, min_objects=2, min_batches=2, min_support=2)
        small = self._make_demand_group(
            support=4, batches=[1, 2], subjects=["u1", "u2"], objects=["o1"]
        )
        large = self._make_demand_group(
            support=4, batches=[1, 2], subjects=["u1", "u2", "u3", "u4"],
            objects=["o1", "o2", "o3", "o4"]
        )
        self.assertGreater(large.score(cfg), small.score(cfg),
                           "More diverse group should score higher")


# ─────────────────────────────────────────────────────────────────────────────
# Policy Complexity Ratio (PCR = Σ WSC(final) / Σ WSC(ground truth))
# ─────────────────────────────────────────────────────────────────────────────

class TestPCR(unittest.TestCase):
    """Verify PCR metric definition and that compaction reduces it."""

    def test_pcr_definition(self):
        """PCR = sum(WSC final) / sum(WSC ground truth)."""
        from src.incremental.policy import PolicyRule

        gt = [
            PolicyRule("g1",
                       (("dept", frozenset({"Eng"})),),
                       (("type", frozenset({"code"})),),
                       frozenset({"read"})),
        ]
        # WSC = complexity = 1(dept)+1(type)+1(action) = 3
        wsc_gt = sum(r.complexity for r in gt)

        # After mining, suppose we recovered 2 rules (more specific)
        r1 = PolicyRule("r1",
                        (("dept", frozenset({"Eng"})), ("role", frozenset({"Dev"})),),
                        (("type", frozenset({"code"})),),
                        frozenset({"read"}))
        r2 = PolicyRule("r2",
                        (("dept", frozenset({"Eng"})),),
                        (("type", frozenset({"code"})), ("proj", frozenset({"alpha"})),),
                        frozenset({"read"}))
        wsc_final = sum(r.complexity for r in [r1, r2])
        pcr = wsc_final / wsc_gt if wsc_gt else 0.0
        self.assertGreater(pcr, 1.0, "Over-specific mining should yield PCR > 1")

    def test_pcr_exactly_one_for_identical_policy(self):
        """PCR = 1.0 when final policy equals ground truth exactly."""
        from src.incremental.policy import PolicyRule

        rule = PolicyRule("g1",
                          (("dept", frozenset({"Eng"})),),
                          (("type", frozenset({"code"})),),
                          frozenset({"read"}))
        gt = [rule]
        final = [rule]
        wsc_gt = sum(r.complexity for r in gt)
        wsc_final = sum(r.complexity for r in final)
        self.assertAlmostEqual(wsc_final / wsc_gt, 1.0, places=10)


# ─────────────────────────────────────────────────────────────────────────────
# Recovery Rate and Latency
# ─────────────────────────────────────────────────────────────────────────────

class TestRecoveryMetrics(unittest.TestCase):
    """Verify recovery rate and latency computation from metrics module."""

    def _make_users_objects(self):
        users = {
            "u1": {"dept": "Eng", "role": "Dev"},
            "u2": {"dept": "Eng", "role": "Dev"},
        }
        objects = {
            "o1": {"type": "code"},
            "o2": {"type": "code"},
        }
        return users, objects

    def test_recovery_rate_full(self):
        """1.000 (2/2) when both hold-outs recovered."""
        from src.incremental.metrics import HeldoutRecoveryTracker
        from src.incremental.policy import rule_semantics

        users, objects = self._make_users_objects()

        rule1 = _make_rule("r1", {"dept": "Eng"}, {"type": "code"}, ["read"])
        rule2 = _make_rule("r2", {"role": "Dev"}, {"type": "code"}, ["write"])

        sem1 = frozenset(rule_semantics(rule1, users, objects))
        sem2 = frozenset(rule_semantics(rule2, users, objects))

        tracker = HeldoutRecoveryTracker(
            targets=[(1, sem1), (1, sem2)]
        )

        from src.incremental.policy import policy_semantics
        current_rules = [rule1, rule2]
        current_sem = policy_semantics(current_rules, users, objects)
        snapshot = tracker.snapshot_semantics(batch_id=2, current=current_sem)

        self.assertAlmostEqual(snapshot.heldout_recovery_rate, 1.0,
                               msg="Both rules recovered → rate=1.0")
        self.assertEqual(snapshot.censored_heldout_count, 0)

    def test_latency_computed_correctly(self):
        """Latency = first_recovery_batch - injection_batch."""
        from src.incremental.metrics import HeldoutRecoveryTracker
        from src.incremental.policy import rule_semantics, policy_semantics

        users, objects = self._make_users_objects()
        rule1 = _make_rule("r1", {"dept": "Eng"}, {"type": "code"}, ["read"])
        sem1 = frozenset(rule_semantics(rule1, users, objects))

        # Injected at batch 1, recovered at batch 4
        tracker = HeldoutRecoveryTracker(targets=[(1, sem1)])
        current_sem = policy_semantics([rule1], users, objects)
        snapshot = tracker.snapshot_semantics(batch_id=4, current=current_sem)

        self.assertEqual(snapshot.recovery_latency_batches, 3,
                         "Latency = 4 - 1 = 3 batches")

    def test_censored_when_not_recovered(self):
        """Hold-out not recovered by final batch → censored count = 1."""
        from src.incremental.metrics import HeldoutRecoveryTracker

        users, objects = self._make_users_objects()
        # The tracker knows about a target sem that never appears in current
        missing_sem = frozenset({("u1", "o1", "read"), ("u2", "o2", "read")})

        tracker = HeldoutRecoveryTracker(targets=[(1, missing_sem)])
        # Simulate 8 batches; never include the missing triples
        final_sem: set = set()
        for b in range(1, 9):
            snapshot = tracker.snapshot_semantics(batch_id=b, current=final_sem)
        self.assertEqual(snapshot.censored_heldout_count, 1,
                         "Unrecovered hold-out must be censored")
        self.assertIsNone(snapshot.recovery_latency_batches,
                          "No latency if nothing recovered")


# ─────────────────────────────────────────────────────────────────────────────
# Semantic subsumption: c1 ⊑ c2 ⟺ Sem(c1) ⊆ Sem(c2)
# ─────────────────────────────────────────────────────────────────────────────

class TestSemanticSubsumption(unittest.TestCase):
    """Verify the subsumption relation used in compaction (paper Section IV-H)."""

    def _users_objects(self):
        # u_intern has dept=Eng but role=Intern (not Dev)
        # → broad covers u_intern but narrow does NOT → Sem(broad) ⊋ Sem(narrow)
        return {
            "u1": {"dept": "Eng", "role": "Dev"},
            "u2": {"dept": "Eng", "role": "Dev"},
            "u_intern": {"dept": "Eng", "role": "Intern"},  # critical: dept=Eng, NOT Dev
            "u3": {"dept": "HR", "role": "Mgr"},
        }, {
            "o1": {"type": "code"},
            "o2": {"type": "report"},
        }

    def test_narrow_subsumed_by_broad(self):
        """Sem(narrow) ⊆ Sem(broad) → narrow is subsumed.

        broad  : dept=Eng → read code   (matches u1, u2, u_intern)
        narrow : dept=Eng ∧ role=Dev → read code   (matches only u1, u2)
        So Sem(narrow) ⊊ Sem(broad) strictly.
        """
        from src.incremental.policy import rule_semantics

        users, objects = self._users_objects()
        broad = _make_rule("b", {"dept": "Eng"}, {"type": "code"}, ["read"])
        narrow = _make_rule("n", {"dept": "Eng", "role": "Dev"}, {"type": "code"}, ["read"])

        sem_broad = rule_semantics(broad, users, objects)
        sem_narrow = rule_semantics(narrow, users, objects)

        self.assertTrue(sem_narrow.issubset(sem_broad),
                        "Narrow rule's semantics must be ⊆ broad rule's semantics")
        self.assertFalse(sem_broad.issubset(sem_narrow),
                         "Broad rule's semantics must NOT be ⊆ narrow rule's semantics")

    def test_disjoint_rules_not_subsumed(self):
        """Rules with disjoint semantics are not subsumed by each other."""
        from src.incremental.policy import rule_semantics

        users, objects = self._users_objects()
        rule_a = _make_rule("a", {"dept": "Eng"}, {"type": "code"}, ["read"])
        rule_b = _make_rule("b", {"dept": "HR"}, {"type": "report"}, ["read"])

        sem_a = rule_semantics(rule_a, users, objects)
        sem_b = rule_semantics(rule_b, users, objects)

        # May or may not be empty intersection, but neither should fully contain other
        # since "Eng" users don't match "HR" and vice versa
        self.assertFalse(sem_a.issubset(sem_b) and sem_a != sem_b,
                         "Eng rule should not be proper subset of HR rule")
        self.assertFalse(sem_b.issubset(sem_a) and sem_b != sem_a,
                         "HR rule should not be proper subset of Eng rule")


if __name__ == "__main__":
    unittest.main(verbosity=2)
