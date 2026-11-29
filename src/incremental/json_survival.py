"""Descriptive Kaplan-Meier estimates for finite, right-censored recovery data."""
from collections import defaultdict


def kaplan_meier(rows, horizon):
    if horizon < 0:
        raise ValueError('horizon must be nonnegative')
    if not rows:
        return dict(sample_size=0, horizon=horizon, curve=[], rmst=None, median=None)
    grouped=defaultdict(lambda: [0,0])
    for row in rows:
        time=row['duration']
        if time < 0 or type(row['event']) is not bool:
            raise ValueError('invalid event/duration')
        grouped[time][0 if row['event'] else 1]+=1
    risk=len(rows);survival=1.;area=0.;previous=0.;curve=[];median=None
    for time,(events,censored) in sorted(grouped.items()):
        area+=survival*max(0,min(time,horizon)-min(previous,horizon))
        survival*=1-events/risk
        curve.append(dict(time=time,at_risk=risk,events=events,censored=censored,
                          not_yet_recovered=survival,recovery_probability=1-survival))
        if median is None and survival<=.5:
            median=time
        risk-=events+censored
        previous=time
    # Once all remaining risk has recovered, the KM tail is zero. A positive
    # tail after the last observation cannot be extrapolated beyond follow-up.
    if horizon>previous and survival>0:
        raise ValueError('cannot estimate RMST beyond observed follow-up')
    return dict(sample_size=len(rows),horizon=horizon,curve=curve,rmst=area,median=median,
                interpretation='S(t) is the probability of not yet recovering; descriptive single-run estimate')
