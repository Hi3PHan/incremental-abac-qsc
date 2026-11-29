# Scope-guided historical shadow experiment

This isolated, development-only experiment compares frozen D0 with Q-select and
Q-search on the same 432 historical M0 snapshots. Q-search is the prespecified
main method; Q-select isolates final proposal selection. It never calls a
reviewer, synthesizes logs, opens seeds, runs a pipeline or modifies AHP/defaults.

Q = d² / (|NewAllow| × (1 + native WSC)). d counts unique currently outstanding
promoted permissions. This is an observable search heuristic, not a correctness
probability. Unobserved permissions are not negative labels. The method adapts
the idea of balancing coverage, complexity and unobserved scope; it is not a
faithful reproduction of Xu–Stoller or any other published miner.

The same frozen atom cap/order, grammar, beam, expansion and proposal limits are
used. Scope counting on intermediate search states is additional algorithm cost;
equal proposal limits do not imply equal compute. Existing policy semantics are
evaluated natively, including constraints. Static new patterns use bitset counts
and materialize native NewAllow for final proposals only. Exact per-user row
signatures confirm semantic equality; hash lookup never substitutes for equality.

Only sanitized public inputs are given to generation. All 54 groups of public
pools are written before evaluation references are loaded. Correctness requires
the candidate's entire NewAllow to be legal at the snapshot. Oracle K10 capability
is not achieved operational recovery. Old data and all previous source are
protected by hashes. The six seeds are development data, not independent evidence.

Run serially from the project root:

```sh
.research-venv/bin/python -B research/log-scope-search-shadow/run_scope.py --phase preflight
.research-venv/bin/python -B research/log-scope-search-shadow/run_scope.py --phase freeze
.research-venv/bin/python -B research/log-scope-search-shadow/run_scope.py --phase shadow
.research-venv/bin/python -B research/log-scope-search-shadow/verify_scope.py
.research-venv/bin/python -B research/log-scope-search-shadow/run_scope.py --phase report
```

Preflight replays all 432 D0 generator calls and compares candidate/proposal order,
canonical rules, Sem and logical counters to the frozen D results. It is not a
new policy trajectory. The scientific source is frozen after preflight; changes
after quality evaluation require an explicit amendment rather than overwriting
the experiment. Interrupted cells are restarted with the same public input; they
never become a new sample. Re-running shadow overwrites the full paired run and
must be disclosed as a repeated run, not a new cohort.

Trace rows use a documented column array; each node's parent is its atom-index
prefix. Singleton parents are root. Beam rank <=8 permits further expansion;
proposal bucket rank and global ordinal distinguish final truncation. Rejected
and duplicate final proposals count against 128. Native semantic samples and
every final proposal are cross-checked independently; all intermediate counts
are recomputed with separate catalogue extents/policy bitsets. Exact solutions
below the union bound receive an uncompressed MILP cross-check.

Output: `reviews/log-scope-search-shadow-20261030`. Stop at its report. A positive
frozen gate can justify proposing a subsequent pipeline trial only.
