"""Public-only F1 experiment; the shipped QSC reviewer stays unmodified."""
from src.incremental.qreview import PublicCandidate, rank, trace as qtrace


class FollowupSelector:
    def __init__(self):
        self.begin_batch()

    def begin_batch(self):
        self.previous = None
        self.used = False

    def choose(self, pool, counts, position, current, cover, *, trace=True):
        if not 0 <= position < 10:
            raise ValueError('F1 requires nominal K10')
        items = rank([PublicCandidate(c.candidate_id, repr(c.rule.canonical_key),
                                     *counts[c.candidate_id], c.wsc, c.score) for c in pool])
        if not items:
            raise ValueError('Empty native eligible pool')
        by_id = {c.candidate_id: c for c in pool}
        ordered = {c.candidate_id: i for i, c in enumerate(items, 1)}
        selected = items[0]
        old = self.previous
        evidence = None
        if old and not self.used and old['position'] + 1 == position:
            runner = old['runner_id']
            if (runner in by_id and old['winner_new'] <= current
                    and old['winner_new'] < old['runner_new']
                    and old['runner_demand'] > 0 and counts[runner][1] == 0
                    and ordered[runner] > 2):
                selected = items[ordered[runner] - 1]
                self.used = True
                evidence = dict(previous_winner=old['winner_id'], previous_runner=runner,
                                previous_position=old['position'] + 1,
                                previous_winner_new=len(old['winner_new']),
                                previous_runner_new=len(old['runner_new']),
                                previous_runner_demand=old['runner_demand'],
                                current_Q_rank=ordered[runner])
        choice = dict(candidate_id=selected.candidate_id, feedback_position=position+1,
                      AHP_rank=next(i for i, c in enumerate(pool, 1) if c.candidate_id==selected.candidate_id),
                      eligible_count=len(pool), new_allow_count=selected.new_allow_count,
                      demand_count=selected.demand_count, q_numerator=selected.q.numerator,
                      q_denominator=selected.q.denominator, base_candidate_id=items[0].candidate_id,
                      Q_rank=ordered[selected.candidate_id], followup=evidence is not None,
                      followup_evidence=evidence)
        if trace:
            choice['ranking'] = qtrace(items)
        self.previous = None
        if not self.used and len(items) > 1:
            winner, runner = items[:2]
            self.previous = dict(position=position, winner_id=winner.candidate_id,
                runner_id=runner.candidate_id, runner_demand=runner.demand_count,
                winner_new=frozenset(cover(by_id[winner.candidate_id])-current),
                runner_new=frozenset(cover(by_id[runner.candidate_id])-current))
        return choice
