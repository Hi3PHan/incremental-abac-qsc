"""Discrete product-limit estimates with administrative right censoring."""
from __future__ import annotations

import random
import statistics


def discrete_survival(observations: list[dict], horizon: int) -> list[dict]:
    if horizon < 0:
        raise ValueError("negative horizon")
    survival, rows = 1.0, []
    for t in range(horizon + 1):
        at_risk = sum(o["duration"] >= t for o in observations)
        events = sum(o["duration"] == t and o["event"] for o in observations)
        censored = sum(o["duration"] == t and not o["event"] for o in observations)
        if at_risk:
            survival *= 1 - events / at_risk
        rows.append(dict(time=t, at_risk=at_risk, events=events, censored=censored, survival=survival))
    return rows


def restricted_mean(observations: list[dict], horizon: int) -> float:
    return sum(r["survival"] for r in discrete_survival(observations, horizon)[:-1])


def quantile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    left = int(position)
    return values[left] + (values[min(left + 1, len(values)-1)] - values[left]) * (position-left)


def cluster_rmst(observations: list[dict], horizon: int, repetitions=1000):
    groups = {}
    for observation in observations:
        groups.setdefault(observation["seed"], []).append(observation)
    seeds = sorted(groups)
    if not seeds:
        return {}
    rng = random.Random(271828)
    samples = [restricted_mean([o for seed in rng.choices(seeds, k=len(seeds)) for o in groups[seed]], horizon)
               for _ in range(repetitions)]
    return dict(rmst=restricted_mean(observations, horizon), horizon=horizon,
                ci_low=quantile(samples, .025), ci_high=quantile(samples, .975),
                seeds=len(seeds), observations=len(observations),
                events=sum(o["event"] for o in observations))
