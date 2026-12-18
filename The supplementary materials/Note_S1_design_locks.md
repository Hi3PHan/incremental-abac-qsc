# Note S1: design locks and deviations of the external baselines

A design lock is a file of SHA-256 hashes of a study's code, design and inputs, written and committed before the study's runs; every run checks it and stops on a mismatch. Nothing was tuned on outcomes after a lock. A lock is replaced only by a new lock, and the reason is recorded. The table lists every lock of the three external baselines; the hashes are the first 12 hexadecimal digits of the SHA-256 of the lock file.

<table>
<thead>
<tr>
<th align="left"><strong>Lock</strong></th>
<th align="center"><strong>SHA-256 (first 12)</strong></th>
<th align="center"><strong>Locked (UTC)</strong></th>
<th align="center"><strong>Runs</strong></th>
<th align="center"><strong>Change and outcome</strong></th>
<th align="center"><strong>Earlier outcomes seen</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="6"><strong>K-LOG (reimplementation of Karimi et al. 2022)</strong></td>
</tr>
<tr>
<td>Pilot v1, attempt 1</td>
<td>70e722deaffb</td>
<td>2026-11-24 05:34</td>
<td>Pilot, seeds 31138–31140, 54 runs</td>
<td>40 runs completed the engine and then failed the audit (ordering hook); the other workers refused to start. Results discarded</td>
<td>No</td>
</tr>
<tr>
<td>Pilot v1</td>
<td>fe35cb36d69f</td>
<td>2026-11-24 05:41</td>
<td>Pilot, 54 runs</td>
<td>Audit fixed (miner and design unchanged). Completed; the rule conversion lost rules</td>
<td>No</td>
</tr>
<tr>
<td>Design 2.0.0</td>
<td>288cb2eb54b1</td>
<td>2026-11-24 06:35</td>
<td>Pilot v2, 54 runs</td>
<td>Adapter changed to K-LOG's own rule semantics after pilot v1. All runs failed the readback check (TypeError), no results</td>
<td>Pilot v1 results seen</td>
</tr>
<tr>
<td>Design 2.0.1</td>
<td>d194e67e9ccf</td>
<td>2026-11-24 06:38</td>
<td>Pilot v2 (54 runs), then main run (216 runs)</td>
<td>Readback fix only. Completed: per-operation adapter, earlier main results (Table S7f)</td>
<td>No</td>
</tr>
<tr>
<td>Design 3.0.0 (whole-log fix)</td>
<td>1b9b19c35715</td>
<td>2026-11-27 09:01</td>
<td>Main run, 216 runs</td>
<td>Whole-log clustering and filters. Completed: main results (Tables 6a, S7a–c)</td>
<td>Design 2.0.1 results seen; not those of 3.0.0</td>
</tr>
<tr>
<td colspan="6"><strong>You-style (reimplementation after You et al. 2023)</strong></td>
</tr>
<tr>
<td>First lock</td>
<td>37d428e86fe1</td>
<td>2026-11-18 08:55</td>
<td>Main run (all labels)</td>
<td>Archived at the re-lock after three attempts: one failed before training, one at a check of the stored targets, and one completed the runs but failed in the analysis script</td>
<td>No</td>
</tr>
<tr>
<td>Re-lock</td>
<td>a7d6cbd9f2f8</td>
<td>2026-11-18 09:03</td>
<td>Main run (all labels)</td>
<td>Fixes of the run and analysis scripts only (design and settings unchanged), then a full re-run. Completed: results without P0 (Table S7g)</td>
<td>Not recorded (third attempt completed)</td>
</tr>
<tr>
<td>Matched arms</td>
<td>7b9fec971297</td>
<td>2026-11-19 16:55</td>
<td>Main run (4 matched variants)</td>
<td>Completed (Table S7g)</td>
<td>No</td>
</tr>
<tr>
<td>P0 feature</td>
<td>8fe5898f83e8</td>
<td>2026-11-27 09:02</td>
<td>Main run (all labels)</td>
<td>Adds the P0 feature only. Completed: main results (Tables 6b, S6)</td>
<td>Results without P0 seen; not those with P0</td>
</tr>
<tr>
<td>P0 feature, matched</td>
<td>c5c42b4c7b5c</td>
<td>2026-11-27 09:21</td>
<td>Main run (4 matched variants)</td>
<td>Amendment A1 before this run: path re-keying only. Completed (Tables 6b, S6)</td>
<td>Results without P0 seen; not those with P0</td>
</tr>
<tr>
<td colspan="6"><strong>Yin et al. (2024) (adaptation of the authors' code)</strong></td>
</tr>
<tr>
<td>Pilot (design v1)</td>
<td>2e1f080253c8</td>
<td>2026-11-24 05:36</td>
<td>Pilot, seeds 31138–31140, 54 runs</td>
<td>NodeEmb features. Completed</td>
<td>No</td>
</tr>
<tr>
<td>Design v2</td>
<td>224d611fa82a</td>
<td>2026-11-24 06:38</td>
<td>Main run, 216 runs</td>
<td>NodeEmb+ (the paper's configuration). Completed, but each fit stopped after a median of 12 gradient steps on observed denials only; superseded by design v3</td>
<td>Pilot results seen</td>
</tr>
<tr>
<td>Design v3 (corrected training)</td>
<td>a70e7922dfbd</td>
<td>2026-11-27 16:22</td>
<td>Main run, 216 runs</td>
<td>Corrected training: epochs of mini-batches, early stopping, sampled negatives, validation on held-out positives. Completed: main results (Tables 6b, S6, S8c)</td>
<td>Design v2 results seen; not those of v3</td>
</tr>
</tbody>
</table>

Yin fidelity check: design locked in commit 8d1c133 before any evaluation run (Table S8b). Yin design v3 was committed with its code and tests as ff8655246 and pushed before the run; the run started 31 s later and records its own copy of the lock (SHA-256 c53c2a7e4198, used by the analysis). Before the v3 lock, a one-run timing benchmark (seconds, epochs and per-fit training losses only; no prediction and no evaluation metric) was looked at, as recorded in the v3 design. The K-LOG fidelity check was locked in commit 27f0a04 before its run (Table S7e). The You-style baseline had no pilot. Design 3.0.0 of K-LOG was committed as 2462ef21b and the P0 design of You-style as 5b34dd7, both before their runs.

## Seeds

Main seeds 31138–31149 give the main comparison tables. Seeds 31138–31140 are also pilot seeds: the K-LOG pilots (v1 and v2) and the Yin pilot ran on them before the locked main runs, and both K-LOG and Yin were changed after their pilots (below). They were not used in developing QSC. The corrections of K-LOG, of the You-style classifiers and of the Yin training were re-run on the same 12 main seeds: a corrected baseline may be re-run on the main seeds when the fix is locked before the run and nothing is tuned on outcomes. The fidelity checks used their own seeds (K-LOG 91000–91029, Yin 94001–94005) on the authors' data, not the main streams.

## K-LOG

The first lock of the pilot failed its audit during the pilot: 40 of the 54 pilot runs had completed the engine when the audit stopped them, because the observation hook re-applied the AHP order after the worker had set K-LOG's static order. Their results were discarded unseen, the hook was fixed and the pilot re-locked with the miner and the design unchanged. Pilot v1 then completed, but converting K-LOG's rules into our rule syntax had dropped rules with negated conditions, signed relations or an empty scope (1,472 of 2,736 rules on University, 2,354 of 3,841 on Workforce and 6,508 of 15,366 on eDocument, counted over batches). After seeing these results, the adapter was changed to evaluate every rule in K-LOG's own semantics on S × O × Ops (design 2.0.0); its pilot failed a readback check, fixed in design 2.0.1, whose pilot and main run completed. The miner parameters (thresholds 0.25, k in \[10, 20\], Jaccard 0.5) did not change across these locks. After the main runs, a review against the paper found two avoidable deviations, clustering and filtering per operation, and design 3.0.0 fixed both and nothing else; it was locked before its single run on the same streams. The per-operation results are kept as a sensitivity analysis (Table S7f); the deviations and the fidelity check are in Table S7(d) and (e).

## You-style classifiers

<table>
<thead>
<tr>
<th align="left"><strong>Aspect</strong></th>
<th align="center"><strong>You et al. (2023)</strong></th>
<th align="center"><strong>Our You-style reimplementation</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td>Approach</td>
<td>Online access-control decisions from knowledge-graph features (You et al. 2023)</td>
<td>Reimplementation, not the authors' code</td>
</tr>
<tr>
<td>Graph and features</td>
<td>Typed Neo4j knowledge graph with projections and graph algorithms</td>
<td>One undirected catalogue graph (entities and attribute values) and seven statistics: subject and object PageRank and degree, common attribute-value neighbours, degree product, community equality (Louvain); one/multi-hot subject and object attributes; one-hot operation</td>
</tr>
<tr>
<td>Direct-access relation</td>
<td>Part of the knowledge graph</td>
<td>Approximated by the P0 feature: 1 if P<sub>0</sub> permits the request; fixed for the stream</td>
</tr>
<tr>
<td>Classifiers</td>
<td>Several classifiers compared offline; RF best</td>
<td>RF (200 trees, balanced class weights) refitted on all labels after every batch; SGD (log loss), one partial fit per batch, our addition as an incremental learner</td>
</tr>
<tr>
<td>Training data</td>
<td>Offline log; Boosting Window for imbalance</td>
<td>120 warm-up requests labelled by P<sub>0</sub>, then the true labels of each batch after it is predicted (1,080 labels); no Boosting Window</td>
</tr>
<tr>
<td>Supervision-matched arms</td>
<td>—</td>
<td>Labels per batch equal to QSC's queries, chosen at random or by uncertainty sampling</td>
</tr>
<tr>
<td>Tuning</td>
<td>—</td>
<td>None; all settings fixed in the design lock</td>
</tr>
</tbody>
</table>

The You-style baseline had no pilot. Its first lock was archived after three attempts (one failed before any training, one at a check of the stored targets, and one completed the runs but failed in its analysis script); the run and analysis scripts were fixed, the settings did not change and the study was re-run in full. The P0 feature was added after the main runs, when a review found that the reimplementation lacked the direct-access relation of the paper's graph; it was locked (commit 5b34dd7) before its single run, and the results without it are kept as a sensitivity analysis (Table S7g).

## Yin et al. adaptation

The adaptation keeps the authors' graph encoder, loss, per-step training function and RF settings and rewrites data loading and the training loop (Table S8a). The pilot used NodeEmb features; before the locked main run the configuration was changed to NodeEmb+, the configuration of the paper's main tables (its ACHG-All rows of Table 5 equal the RF NodeEmb+ row of Table 3). A later review found that the rewritten training loop of that run (design v2) stopped each fit after a median of 12 gradient steps and used only observed denials as negatives. The corrected training (epochs of mini-batches, early stopping on validation loss with the best state restored, two sampled negatives per positive, validation on held-out positives) was first checked on the authors' Amazon data, where it reproduced Table 3 within the locked ±2 pp (Table S8b), and was then locked as design v3 and run once on the 108 main streams. Nothing was tuned on outcomes; patience and step counts were not changed after the timing benchmark. On the main streams the fits remain short (per trained fit, a median of 39 positive pairs in all, of which 10 supervision edges; 11 total steps; best after 1 step), and the macro-F1 of Yin moved by at most 0.6 pp in any domain and arm from design v2. The Yin results in Tables 6b, S6 and S8 come from design v3.
