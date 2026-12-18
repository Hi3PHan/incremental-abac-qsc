# Table S2: parameter settings

<table>
<thead>
<tr>
<th align="left"><strong>Group</strong></th>
<th align="center"><strong>Parameter</strong></th>
<th align="center"><strong>Value</strong></th>
<th align="center"><strong>How chosen</strong></th>
<th align="center"><strong>Sensitivity tested</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="5"><strong>QSC workflow (all flows of Table 3 share these settings unless stated)</strong></td>
</tr>
<tr>
<td>Stream</td>
<td>Batches T × requests per batch</td>
<td>8 × 120</td>
<td>Fixed</td>
<td>Batch size: no</td>
</tr>
<tr>
<td>Stream</td>
<td>Requests outside the truth; valid requests drawn from Sem(P*<sub>b</sub>) \ Sem(P<sub>0</sub>)</td>
<td>35% (42); 65% of the valid (51)</td>
<td>Fixed</td>
<td>No</td>
</tr>
<tr>
<td>Stream</td>
<td>Held-out targets per stream; hold-out seed</td>
<td>2; seed + 50,000</td>
<td>Fixed</td>
<td>No</td>
</tr>
<tr>
<td>Review</td>
<td>Budget K (slots per batch)</td>
<td>10</td>
<td>Fixed</td>
<td>Yes (K = 5, 10, 20; Table 5)</td>
</tr>
<tr>
<td>Review</td>
<td>Risk limit ρ</td>
<td>0.95 University; 1.0 Workforce; 1.0 eDocument</td>
<td>Development seeds</td>
<td>No</td>
</tr>
<tr>
<td>Triage</td>
<td>Gates of Eq. (2): support m<sub>g</sub>, batches k<sub>g</sub>, subjects, objects</td>
<td>≥ 4, ≥ 2, ≥ 2, ≥ 2</td>
<td>Fixed</td>
<td>No</td>
</tr>
<tr>
<td>Triage</td>
<td>AHP score threshold; group expiry</td>
<td>≥ 0.5; 20 batches without update</td>
<td>Fixed</td>
<td>No</td>
</tr>
<tr>
<td>Triage</td>
<td>Criterion weights (support, stability, diversity)</td>
<td>0.40, 0.30, 0.30 (AHP, CR = 0)</td>
<td>Authors' prior weights</td>
<td>Yes (Table S5)</td>
</tr>
<tr>
<td>Triage, ranking</td>
<td>Weight warm-up: weights and normalization bounds fixed from batch</td>
<td>2 on (the third batch)</td>
<td>Fixed</td>
<td>No</td>
</tr>
<tr>
<td>Triage, candidates</td>
<td>Attributes excluded from pattern keys and conditions</td>
<td>id, uid (subjects); id, rid (objects)</td>
<td>Fixed</td>
<td>No</td>
</tr>
<tr>
<td>Bicliques</td>
<td>Minimum subjects σ<sub>min</sub>; NextClosure iteration cap</td>
<td>2; 50,000 (never reached)</td>
<td>Fixed</td>
<td>No</td>
</tr>
<tr>
<td>Candidates</td>
<td>Conditions of a biclique candidate</td>
<td>values shared by all subjects and by all objects; both sides required</td>
<td>Fixed</td>
<td>No</td>
</tr>
<tr>
<td>Candidates</td>
<td>GENERALIZE limits</td>
<td>≤ 8 per rule, ≤ 128 per batch</td>
<td>Fixed</td>
<td>No</td>
</tr>
<tr>
<td>Candidates</td>
<td>Attribute-partition sources for bicliques without two-sided shared conditions</td>
<td>University only: ≤ 8 per biclique, ≤ 128 per batch, ≥ 2 subjects</td>
<td>Fixed in the domain profile</td>
<td>No</td>
</tr>
<tr>
<td>Candidates</td>
<td>Ranking weights (coverage, reliability, support, stability, diversity)</td>
<td>0.35, 0.15, 0.10, 0.25, 0.15 (AHP, CR = 0)</td>
<td>Authors' prior weights</td>
<td>Yes (Table S5, group Saaty matrix)</td>
</tr>
<tr>
<td>Q-search</td>
<td>Max literals L; atoms per operation; beam per shape; extensions X; proposals M</td>
<td>4; 96; 8; 65,536; 128</td>
<td>Development seeds</td>
<td>No</td>
</tr>
<tr>
<td>Q-search</td>
<td>Single-subject evidence (QSW)</td>
<td>Workforce only</td>
<td>Development seeds; confirmed on 18 unseen seeds</td>
<td>Yes (Section 6.2)</td>
</tr>
<tr>
<td>Q-review</td>
<td>Exponent γ in Q = d (d/n)<sup>γ</sup> / (1 + WSC)</td>
<td>1</td>
<td>Design</td>
<td>Yes (γ = 2, 3; Section 7.2)</td>
</tr>
<tr>
<td>Statistics</td>
<td>Main seeds; hold-out strategies</td>
<td>31138–31149; tail, diverse, random</td>
<td>Fixed before the inputs were generated</td>
<td>—</td>
</tr>
<tr>
<td>Statistics</td>
<td>Paired bootstrap over seeds</td>
<td>10,000 resamples, RNG seed 42, percentile 95% CI</td>
<td>Pre-specified</td>
<td>—</td>
</tr>
<tr>
<td colspan="5"><strong>External baselines (fixed by their design locks, not tuned on outcomes; details in Tables S7, S8 and Note S1)</strong></td>
</tr>
<tr>
<td>K-LOG</td>
<td>Clusters k; extraction thresholds; similarity; K-modes</td>
<td>[10, 20] by largest silhouette; all four 0.25; Jaccard &gt; 0.5; Cao initialization, ≤ 100 iterations</td>
<td>Design lock</td>
<td>No</td>
</tr>
<tr>
<td>You-style</td>
<td>Random forest (RF)</td>
<td>200 trees, balanced class weights, seed 0</td>
<td>Design lock</td>
<td>No</td>
</tr>
<tr>
<td>You-style</td>
<td>Linear classifier (SGD)</td>
<td>log loss, α = 0.0001, seed 0, one partial fit per batch</td>
<td>Design lock</td>
<td>No</td>
</tr>
<tr>
<td>You-style</td>
<td>Warm-up; matched selection</td>
<td>120 requests labelled by P<sub>0</sub> (seed + 70,000); random (seed + 80,000 + t) or uncertainty (smallest |p − 0.5|)</td>
<td>Design lock</td>
<td>No</td>
</tr>
<tr>
<td>Yin</td>
<td>Width; fan-out; batch; Adam learning rate; max epochs; patience</td>
<td>256; [20, 10]; 1,024; 0.001; 1,000; 10</td>
<td>Repository defaults, not tuned</td>
<td>No</td>
</tr>
<tr>
<td>Yin</td>
<td>Validation share of the positive pairs; sampled negatives per positive</td>
<td>10%; 2</td>
<td>Authors' code</td>
<td>No</td>
</tr>
<tr>
<td>Yin</td>
<td>Random forest</td>
<td>100 trees, depth 50, seed 0</td>
<td>Authors' code</td>
<td>No</td>
</tr>
</tbody>
</table>

Values are read from the pinned QSC profile registry and engine of the main runs and from the design files of the baselines. The AHP weights are the principal eigenvectors of the derived pairwise matrices (a<sub>ij</sub> = w<sub>i</sub>/w<sub>j</sub>, so CR = 0); the group Saaty matrices are tested in Section 6.4. Normalization bounds: before the warm-up batch, each AHP criterion is min–max normalized over the current pool (groups or candidates); from that batch on, the bounds of that batch are kept for the rest of the stream and values outside them are clipped to \[0, 1\] (0.5 if a bound pair is equal). The You-style SGD class weights balance the classes present in each update.
