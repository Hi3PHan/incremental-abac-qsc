# Table S7: detailed results of the K-LOG baseline (including engine times), its deviations from the original method and, as a sensitivity analysis, the results of the earlier per-operation K-LOG adapter and of the You-style classifiers without the P0 feature

## (a) Whole-log K-LOG adapter (main result, design 3.0.0): levels

<table>
<thead>
<tr>
<th align="left"><strong>Flow</strong></th>
<th align="center"><strong>CTR (%)</strong></th>
<th align="center"><strong>PR (%)</strong></th>
<th align="center"><strong>Queries F</strong></th>
<th align="center"><strong>QAR (%)</strong></th>
<th align="center"><strong>OGP</strong></th>
<th align="center"><strong>Engine time per stream (s)</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="7"><strong>University</strong></td>
</tr>
<tr>
<td>S0</td>
<td align="center">100.0</td>
<td align="center">100.0</td>
<td align="center">59.6</td>
<td align="center">6.1</td>
<td align="center">0</td>
<td align="center">0.15</td>
</tr>
<tr>
<td>M0</td>
<td align="center">100.0</td>
<td align="center">100.0</td>
<td align="center">62.6</td>
<td align="center">5.9</td>
<td align="center">0</td>
<td align="center">0.73</td>
</tr>
<tr>
<td>QSC (this work)</td>
<td align="center">100.0</td>
<td align="center">100.0</td>
<td align="center">49.5</td>
<td align="center">7.8</td>
<td align="center">0</td>
<td align="center">2.38</td>
</tr>
<tr>
<td>KLOG-S</td>
<td align="center">31.9</td>
<td align="center">41.4</td>
<td align="center">48.4</td>
<td align="center">3.5</td>
<td align="center">0</td>
<td align="center">5.68</td>
</tr>
<tr>
<td>KLOG-Q</td>
<td align="center">31.9</td>
<td align="center">41.4</td>
<td align="center">49.8</td>
<td align="center">3.4</td>
<td align="center">0</td>
<td align="center">6.12</td>
</tr>
<tr>
<td colspan="7"><strong>Workforce</strong></td>
</tr>
<tr>
<td>S0</td>
<td align="center">81.9</td>
<td align="center">95.4</td>
<td align="center">63.6</td>
<td align="center">7.9</td>
<td align="center">0</td>
<td align="center">1.50</td>
</tr>
<tr>
<td>M0</td>
<td align="center">79.2</td>
<td align="center">95.4</td>
<td align="center">63.6</td>
<td align="center">8.1</td>
<td align="center">0</td>
<td align="center">3.77</td>
</tr>
<tr>
<td>QSC (this work)</td>
<td align="center">90.3</td>
<td align="center">99.8</td>
<td align="center">34.9</td>
<td align="center">7.9</td>
<td align="center">0</td>
<td align="center">19.39</td>
</tr>
<tr>
<td>KLOG-S</td>
<td align="center">13.9</td>
<td align="center">26.9</td>
<td align="center">68.4</td>
<td align="center">1.3</td>
<td align="center">0</td>
<td align="center">58.81</td>
</tr>
<tr>
<td>KLOG-Q</td>
<td align="center">13.9</td>
<td align="center">27.0</td>
<td align="center">68.4</td>
<td align="center">1.3</td>
<td align="center">0</td>
<td align="center">62.18</td>
</tr>
<tr>
<td colspan="7"><strong>eDocument</strong></td>
</tr>
<tr>
<td>S0</td>
<td align="center">19.4</td>
<td align="center">65.1</td>
<td align="center">68.3</td>
<td align="center">12.4</td>
<td align="center">0</td>
<td align="center">4.21</td>
</tr>
<tr>
<td>M0</td>
<td align="center">19.4</td>
<td align="center">65.3</td>
<td align="center">68.3</td>
<td align="center">12.3</td>
<td align="center">0</td>
<td align="center">11.67</td>
</tr>
<tr>
<td>QSC (this work)</td>
<td align="center">81.9</td>
<td align="center">99.2</td>
<td align="center">46.2</td>
<td align="center">16.5</td>
<td align="center">0</td>
<td align="center">55.18</td>
</tr>
<tr>
<td>KLOG-S</td>
<td align="center">40.3</td>
<td align="center">66.4</td>
<td align="center">55.8</td>
<td align="center">8.9</td>
<td align="center">0</td>
<td align="center">197.91</td>
</tr>
<tr>
<td>KLOG-Q</td>
<td align="center">40.3</td>
<td align="center">67.6</td>
<td align="center">55.5</td>
<td align="center">13.0</td>
<td align="center">0</td>
<td align="center">196.89</td>
</tr>
</tbody>
</table>

Mean over the three hold-out strategies within a seed, then over the 12 main seeds (36 streams per domain and flow). S0, M0 and QSC are the stored runs (not re-run); every K-LOG run replayed the same request stream (request hashes checked for all 216 K-LOG runs). Engine time: mean wall time of the engine per stream, single-threaded; for K-LOG it includes mining after every batch.

## (b) Whole-log K-LOG adapter: paired differences

<table>
<thead>
<tr>
<th align="left"><strong>Contrast</strong></th>
<th align="center"><strong>CTR (pp)</strong></th>
<th align="center"><strong>PR (pp)</strong></th>
<th align="center"><strong>Queries per stream</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="4"><strong>University</strong></td>
</tr>
<tr>
<td>QSC − KLOG-S</td>
<td align="center">+68.1 [+52.8; +81.9]* (12/0/0)</td>
<td align="center">+58.6 [+44.8; +72.6]* (12/0/0)</td>
<td align="center">+1.1 [−1.1; +3.2] (8/4/0)</td>
</tr>
<tr>
<td>QSC − KLOG-Q</td>
<td align="center">+68.1 [+52.8; +81.9]* (12/0/0)</td>
<td align="center">+58.6 [+44.8; +72.6]* (12/0/0)</td>
<td align="center">−0.3 [−2.6; +2.0] (7/5/0)</td>
</tr>
<tr>
<td colspan="4"><strong>Workforce</strong></td>
</tr>
<tr>
<td>QSC − KLOG-S</td>
<td align="center">+76.4 [+65.3; +86.1]* (12/0/0)</td>
<td align="center">+72.9 [+62.4; +83.6]* (12/0/0)</td>
<td align="center">−33.5 [−35.6; −31.3]* (0/12/0)</td>
</tr>
<tr>
<td>QSC − KLOG-Q</td>
<td align="center">+76.4 [+65.3; +86.1]* (12/0/0)</td>
<td align="center">+72.8 [+62.3; +83.6]* (12/0/0)</td>
<td align="center">−33.5 [−35.6; −31.3]* (0/12/0)</td>
</tr>
<tr>
<td colspan="4"><strong>eDocument</strong></td>
</tr>
<tr>
<td>QSC − KLOG-S</td>
<td align="center">+41.7 [+33.3; +50.0]* (12/0/0)</td>
<td align="center">+32.7 [+24.5; +41.2]* (12/0/0)</td>
<td align="center">−9.7 [−12.1; −7.4]* (0/12/0)</td>
</tr>
<tr>
<td>QSC − KLOG-Q</td>
<td align="center">+41.7 [+33.3; +50.0]* (12/0/0)</td>
<td align="center">+31.6 [+24.0; +39.7]* (12/0/0)</td>
<td align="center">−9.3 [−11.8; −7.1]* (0/12/0)</td>
</tr>
</tbody>
</table>

Mean difference \[95% CI\] (seeds QSC higher/lower/tied); paired bootstrap over the 12 seeds, 10,000 resamples, RNG seed 42; \* CI excludes 0.

## (c) Mined rules and eligibility checks (sum over 36 streams × 8 batches)

<table>
<thead>
<tr>
<th align="left"><strong>Adapter</strong></th>
<th align="center"><strong>Rules mined</strong></th>
<th align="center"><strong>Empty NewAllow</strong></th>
<th align="center"><strong>No outstanding demand</strong></th>
<th align="center"><strong>Too few subjects or objects</strong></th>
<th align="center"><strong>Graph evidence</strong></th>
<th align="center"><strong>Pool cap</strong></th>
<th align="center"><strong>Entered pool</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="8"><strong>University</strong></td>
</tr>
<tr>
<td>KLOG-S, whole-log</td>
<td align="center">3,874</td>
<td align="center">124</td>
<td align="center">8</td>
<td align="center">601</td>
<td align="center">0</td>
<td align="center">0</td>
<td align="center">3,141</td>
</tr>
<tr>
<td>KLOG-Q, whole-log</td>
<td align="center">3,874</td>
<td align="center">124</td>
<td align="center">8</td>
<td align="center">601</td>
<td align="center">0</td>
<td align="center">0</td>
<td align="center">3,141</td>
</tr>
<tr>
<td>KLOG-S, per-operation</td>
<td align="center">5,524</td>
<td align="center">451</td>
<td align="center">91</td>
<td align="center">1,039</td>
<td align="center">0</td>
<td align="center">0</td>
<td align="center">3,943</td>
</tr>
<tr>
<td>KLOG-Q, per-operation</td>
<td align="center">5,517</td>
<td align="center">472</td>
<td align="center">92</td>
<td align="center">1,037</td>
<td align="center">0</td>
<td align="center">0</td>
<td align="center">3,916</td>
</tr>
<tr>
<td colspan="8"><strong>Workforce</strong></td>
</tr>
<tr>
<td>KLOG-S, whole-log</td>
<td align="center">4,743</td>
<td align="center">96</td>
<td align="center">4</td>
<td align="center">555</td>
<td align="center">0</td>
<td align="center">0</td>
<td align="center">4,088</td>
</tr>
<tr>
<td>KLOG-Q, whole-log</td>
<td align="center">4,743</td>
<td align="center">96</td>
<td align="center">4</td>
<td align="center">549</td>
<td align="center">0</td>
<td align="center">0</td>
<td align="center">4,094</td>
</tr>
<tr>
<td>KLOG-S, per-operation</td>
<td align="center">7,924</td>
<td align="center">945</td>
<td align="center">32</td>
<td align="center">1,755</td>
<td align="center">4</td>
<td align="center">0</td>
<td align="center">5,188</td>
</tr>
<tr>
<td>KLOG-Q, per-operation</td>
<td align="center">7,812</td>
<td align="center">952</td>
<td align="center">52</td>
<td align="center">1,559</td>
<td align="center">2</td>
<td align="center">0</td>
<td align="center">5,247</td>
</tr>
<tr>
<td colspan="8"><strong>eDocument</strong></td>
</tr>
<tr>
<td>KLOG-S, whole-log</td>
<td align="center">35,994</td>
<td align="center">11,407</td>
<td align="center">1,576</td>
<td align="center">19,223</td>
<td align="center">33</td>
<td align="center">0</td>
<td align="center">3,755</td>
</tr>
<tr>
<td>KLOG-Q, whole-log</td>
<td align="center">35,758</td>
<td align="center">11,332</td>
<td align="center">1,559</td>
<td align="center">19,094</td>
<td align="center">28</td>
<td align="center">0</td>
<td align="center">3,745</td>
</tr>
<tr>
<td>KLOG-S, per-operation</td>
<td align="center">30,597</td>
<td align="center">11,550</td>
<td align="center">683</td>
<td align="center">15,159</td>
<td align="center">11</td>
<td align="center">0</td>
<td align="center">3,194</td>
</tr>
<tr>
<td>KLOG-Q, per-operation</td>
<td align="center">30,614</td>
<td align="center">11,517</td>
<td align="center">687</td>
<td align="center">15,196</td>
<td align="center">11</td>
<td align="center">0</td>
<td align="center">3,203</td>
</tr>
</tbody>
</table>

Counts add over batches, so a rule mined again in a later batch is counted again. Every mined rule was evaluated in K-LOG's own semantics (no conversion losses in either adapter). The checks are those applied to our own candidates (Section 5.2): non-empty NewAllow, overlap with the outstanding demand D<sub>t</sub>, at least two subjects or objects of evidence, graph evidence and the pool cap of 128.

## (d) Deviations from Karimi et al. (2022)

<table>
<thead>
<tr>
<th align="left"><strong>Aspect</strong></th>
<th align="center"><strong>Karimi et al. (2022)</strong></th>
<th align="center"><strong>Our reimplementation</strong></th>
<th align="center"><strong>Deviation</strong></th>
<th align="center"><strong>Status</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td>Input log</td>
<td>Offline access log of permit and deny tuples</td>
<td>Re-mined after every batch on the accumulated stream: permit class = promoted demand up to the batch (it includes promoted correct denials, Table S1); deny class = other denied requests, without promoted ones and those permitted by the batch-start policy</td>
<td>Necessary</td>
<td>Kept</td>
</tr>
<tr>
<td>Extraction thresholds</td>
<td>Four thresholds chosen per dataset by 10-fold cross-validation (optimum 0.2–0.3 on their datasets)</td>
<td>All four fixed at 0.25 (strict &gt;), no cross-validation</td>
<td>Necessary (no balanced held-out set per batch)</td>
<td>Kept; no sensitivity analysis of the threshold</td>
</tr>
<tr>
<td>Number of clusters k</td>
<td>K-modes over the log, k in [10, 20] by silhouette</td>
<td>Design 2.0.1: one clustering per operation; design 3.0.0: one clustering of the whole log with the operation as an extra attribute</td>
<td>Avoidable</td>
<td>Fixed in design 3.0.0</td>
</tr>
<tr>
<td>Frequency background of the filters</td>
<td>Whole log</td>
<td>Design 2.0.1: rows of one operation; design 3.0.0: whole accumulated log</td>
<td>Avoidable</td>
<td>Fixed in design 3.0.0</td>
</tr>
<tr>
<td>Rule semantics</td>
<td>Rules with negated conditions and relations, on the log's attributes</td>
<td>Pilot v1 converted rules into our rule syntax and lost some; from design 2.0.0 every rule is evaluated in K-LOG's own semantics on S × O × Ops; one operation per rule (clusters split by operation)</td>
<td>Avoidable</td>
<td>Fixed before the main runs</td>
</tr>
<tr>
<td>Use of the mined policy</td>
<td>The mined policy is the output</td>
<td>Rules are proposed to the reviewer within K = 10 slots: static top-10 by K-LOG's quality score of each rule as a one-rule policy (KLOG-S), or Q-review with skipping (KLOG-Q)</td>
<td>Necessary</td>
<td>Kept</td>
</tr>
<tr>
<td>Eligibility checks</td>
<td>—</td>
<td>The checks of our candidates (panel c) and the risk limit ρ</td>
<td>Necessary (same reviewer interface)</td>
<td>Kept</td>
</tr>
<tr>
<td>K-modes implementation</td>
<td>K-modes with Cao initialization</td>
<td>Own NumPy K-modes: Cao initialization, Huang simple-matching distance, ≤ 100 iterations, duplicate rows weighted, constant columns dropped</td>
<td>Implementation choice</td>
<td>Kept</td>
</tr>
<tr>
<td>Encoding</td>
<td>Attributes of users, resources, sessions</td>
<td>Subject and object attributes only, identifiers excluded; one categorical column per single-valued attribute, one dummy column per value of a multi-valued attribute</td>
<td>Necessary (data)</td>
<td>Kept</td>
</tr>
<tr>
<td>Quality score and refinement</td>
<td>F-score with ΔWSC (α = 0.5); FN/FP refinement by Jaccard similarity</td>
<td>Same; unit weights, no operation term in WSC; Jaccard &gt; 0.5; a refinement round is kept only if the quality on the observed log rises</td>
<td>—</td>
<td>As in the paper</td>
</tr>
</tbody>
</table>

Necessary and avoidable deviations as defined in the glossary of the study: a necessary deviation is forced by the incremental, reviewer-budgeted setting and disclosed; an avoidable deviation may weaken the baseline and is fixed before comparison. The lock history of these designs is in Note S1.

## (e) Fidelity check on the data of Karimi et al. (2022): INCONCLUSIVE

<table>
<thead>
<tr>
<th align="left"><strong>Setting</strong></th>
<th align="center"><strong>F-score (%) [95% CI]</strong></th>
<th align="center"><strong>Qp</strong></th>
<th align="center"><strong>ACC (%)</strong></th>
<th align="center"><strong>Rules</strong></th>
<th align="center"><strong>WSC</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td>Karimi et al. (2022), Table 5, Partial p1</td>
<td align="center">74.2</td>
<td align="center">0.85</td>
<td align="center">96</td>
<td align="center">7</td>
<td align="center">29</td>
</tr>
<tr>
<td>P: whole log, thresholds by 10-fold CV (primary)</td>
<td align="center">79.1 [75.2; 82.7]</td>
<td align="center">0.879</td>
<td align="center">83.1</td>
<td align="center">36.5</td>
<td align="center">228</td>
</tr>
<tr>
<td>S1: per-operation k, 0.25, no CV (design 2.0.1)</td>
<td align="center">74.8 [71.6; 77.6]</td>
<td align="center">0.853</td>
<td align="center">80.2</td>
<td align="center">73.9</td>
<td align="center">758</td>
</tr>
<tr>
<td>S2: whole log, 0.25, no CV (design 3.0.0)</td>
<td align="center">75.0 [71.1; 78.5]</td>
<td align="center">0.853</td>
<td align="center">80.2</td>
<td align="center">45.0</td>
<td align="center">376</td>
</tr>
<tr>
<td>S3: P without the two uid rules</td>
<td align="center">66.0 [61.6; 70.2]</td>
<td align="center">0.788</td>
<td align="center">75.0</td>
<td align="center">33.2</td>
<td align="center">235</td>
</tr>
</tbody>
</table>

30 samples of the paper's generated log (seeds 91000–91029), metrics on the complete space, our reimplementation unchanged. Locked rule: PASS if the 95% CIs of the mean F-score and Qp both lie inside the bands 74.2 ± 2.0 and 0.85 ± 0.02; FAIL if a CI lies wholly outside its band. Result: INCONCLUSIVE. The mean F-score (79.1) and Qp (0.879) lie above the bands while their CIs overlap them; the sample-to-sample standard deviation of F (10.9 pp) exceeds the ±2.0 pp band, so a single sample, as reported in the paper, can neither confirm nor refute 74.2. The mined policies are structurally unlike the paper's (more rules, higher WSC, lower ACC), and the result depends on how the paper's generator is encoded (S3). Unavoidable differences: uid and rid are not tuple columns (two uid rules relaxed); the generated log is larger than the paper's; the operation is a categorical column; own K-modes; the CV grid is our reading of the paper. The setting of the main runs (S2) gives an F-score inside the band.

## (f) Sensitivity analysis: earlier per-operation K-LOG adapter (design 2.0.1)

<table>
<thead>
<tr>
<th align="left"><strong>Flow</strong></th>
<th align="center"><strong>CTR (%)</strong></th>
<th align="center"><strong>PR (%)</strong></th>
<th align="center"><strong>Queries F</strong></th>
<th align="center"><strong>QAR (%)</strong></th>
<th align="center"><strong>OGP</strong></th>
<th align="center"><strong>Engine time per stream (s)</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="7"><strong>University</strong></td>
</tr>
<tr>
<td>KLOG-S</td>
<td align="center">31.9</td>
<td align="center">52.1</td>
<td align="center">51.2</td>
<td align="center">7.0</td>
<td align="center">0</td>
<td align="center">3.02</td>
</tr>
<tr>
<td>KLOG-Q</td>
<td align="center">31.9</td>
<td align="center">57.6</td>
<td align="center">55.0</td>
<td align="center">10.9</td>
<td align="center">0</td>
<td align="center">2.97</td>
</tr>
<tr>
<td colspan="7"><strong>Workforce</strong></td>
</tr>
<tr>
<td>KLOG-S</td>
<td align="center">18.1</td>
<td align="center">29.9</td>
<td align="center">68.6</td>
<td align="center">2.7</td>
<td align="center">0</td>
<td align="center">25.89</td>
</tr>
<tr>
<td>KLOG-Q</td>
<td align="center">20.8</td>
<td align="center">40.4</td>
<td align="center">68.6</td>
<td align="center">8.4</td>
<td align="center">0</td>
<td align="center">25.36</td>
</tr>
<tr>
<td colspan="7"><strong>eDocument</strong></td>
</tr>
<tr>
<td>KLOG-S</td>
<td align="center">8.3</td>
<td align="center">24.0</td>
<td align="center">60.3</td>
<td align="center">7.1</td>
<td align="center">0</td>
<td align="center">58.26</td>
</tr>
<tr>
<td>KLOG-Q</td>
<td align="center">8.3</td>
<td align="center">25.1</td>
<td align="center">60.3</td>
<td align="center">11.9</td>
<td align="center">0</td>
<td align="center">59.86</td>
</tr>
</tbody>
</table>

<table>
<thead>
<tr>
<th align="left"><strong>Contrast</strong></th>
<th align="center"><strong>CTR (pp)</strong></th>
<th align="center"><strong>PR (pp)</strong></th>
<th align="center"><strong>Queries per stream</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="4"><strong>University</strong></td>
</tr>
<tr>
<td>QSC − KLOG-S</td>
<td align="center">+68.1 [+59.7; +75.0]* (12/0/0)</td>
<td align="center">+47.9 [+42.9; +53.7]* (12/0/0)</td>
<td align="center">−1.7 [−4.1; +0.5] (4/7/1)</td>
</tr>
<tr>
<td>QSC − KLOG-Q</td>
<td align="center">+68.1 [+59.7; +75.0]* (12/0/0)</td>
<td align="center">+42.4 [+36.2; +48.8]* (12/0/0)</td>
<td align="center">−5.6 [−8.0; −3.3]* (1/10/1)</td>
</tr>
<tr>
<td colspan="4"><strong>Workforce</strong></td>
</tr>
<tr>
<td>QSC − KLOG-S</td>
<td align="center">+72.2 [+59.7; +81.9]* (12/0/0)</td>
<td align="center">+69.9 [+61.5; +76.9]* (12/0/0)</td>
<td align="center">−33.7 [−35.5; −31.8]* (0/12/0)</td>
</tr>
<tr>
<td>QSC − KLOG-Q</td>
<td align="center">+69.4 [+58.3; +77.8]* (12/0/0)</td>
<td align="center">+59.4 [+47.5; +68.7]* (12/0/0)</td>
<td align="center">−33.6 [−35.4; −31.7]* (0/12/0)</td>
</tr>
<tr>
<td colspan="4"><strong>eDocument</strong></td>
</tr>
<tr>
<td>QSC − KLOG-S</td>
<td align="center">+73.6 [+65.3; +81.9]* (12/0/0)</td>
<td align="center">+75.2 [+66.2; +83.6]* (12/0/0)</td>
<td align="center">−14.1 [−16.8; −11.0]* (0/12/0)</td>
</tr>
<tr>
<td>QSC − KLOG-Q</td>
<td align="center">+73.6 [+65.3; +81.9]* (12/0/0)</td>
<td align="center">+74.1 [+65.1; +82.4]* (12/0/0)</td>
<td align="center">−14.1 [−16.8; −11.1]* (0/12/0)</td>
</tr>
</tbody>
</table>

Same 108 main streams, aggregation and bootstrap as panels (a) and (b); QSC, M0 and S0 as in panel (a). This adapter clustered and filtered each operation separately; it gave the earlier main results (first table: levels; second table: QSC minus K-LOG with seeds QSC higher/lower/tied).

## (g) Sensitivity analysis: You-style classifiers without the P0 feature

<table>
<thead>
<tr>
<th align="left"><strong>Flow</strong></th>
<th align="center"><strong>Macro-F1 (%)</strong></th>
<th align="center"><strong>Permit F1 (%)</strong></th>
<th align="center"><strong>Deny F1 (%)</strong></th>
<th align="center"><strong>False grants</strong></th>
<th align="center"><strong>False denials</strong></th>
<th align="center"><strong>Δh recall (%)</strong></th>
<th align="center"><strong>Granted outside truth</strong></th>
<th align="center"><strong>Supervision</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="9"><strong>University</strong></td>
</tr>
<tr>
<td>RF, all labels</td>
<td align="center">85.7</td>
<td align="center">88.7</td>
<td align="center">82.7</td>
<td align="center">16.9</td>
<td align="center">81.8</td>
<td align="center">100.0</td>
<td align="center">316</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>SGD, all labels</td>
<td align="center">68.1</td>
<td align="center">73.7</td>
<td align="center">62.5</td>
<td align="center">67.9</td>
<td align="center">153.7</td>
<td align="center">88.6</td>
<td align="center">1,652</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>RF, matched, random</td>
<td align="center">59.9</td>
<td align="center">55.9</td>
<td align="center">63.8</td>
<td align="center">2.8</td>
<td align="center">282.2</td>
<td align="center">92.9</td>
<td align="center">187</td>
<td align="center">169.5</td>
</tr>
<tr>
<td>RF, matched, uncertainty</td>
<td align="center">38.6</td>
<td align="center">22.1</td>
<td align="center">55.0</td>
<td align="center">3.2</td>
<td align="center">405.7</td>
<td align="center">24.4</td>
<td align="center">128</td>
<td align="center">169.5</td>
</tr>
<tr>
<td>SGD, matched, random</td>
<td align="center">52.2</td>
<td align="center">67.0</td>
<td align="center">37.4</td>
<td align="center">148.0</td>
<td align="center">143.2</td>
<td align="center">86.8</td>
<td align="center">3,243</td>
<td align="center">169.5</td>
</tr>
<tr>
<td>SGD, matched, uncertainty</td>
<td align="center">47.7</td>
<td align="center">63.7</td>
<td align="center">31.6</td>
<td align="center">161.0</td>
<td align="center">148.3</td>
<td align="center">73.1</td>
<td align="center">3,688</td>
<td align="center">169.5</td>
</tr>
<tr>
<td>QSC (this work)</td>
<td align="center">83.0</td>
<td align="center">85.1</td>
<td align="center">80.8</td>
<td align="center">0.0</td>
<td align="center">120.5</td>
<td align="center">100.0</td>
<td align="center">0</td>
<td align="center">49.5</td>
</tr>
<tr>
<td colspan="9"><strong>Workforce</strong></td>
</tr>
<tr>
<td>RF, all labels</td>
<td align="center">87.7</td>
<td align="center">90.2</td>
<td align="center">85.1</td>
<td align="center">12.3</td>
<td align="center">72.7</td>
<td align="center">99.9</td>
<td align="center">33,756</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>SGD, all labels</td>
<td align="center">77.7</td>
<td align="center">81.9</td>
<td align="center">73.5</td>
<td align="center">39.6</td>
<td align="center">115.1</td>
<td align="center">96.2</td>
<td align="center">95,894</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>RF, matched, random</td>
<td align="center">53.8</td>
<td align="center">46.4</td>
<td align="center">61.1</td>
<td align="center">0.7</td>
<td align="center">322.3</td>
<td align="center">86.4</td>
<td align="center">4,974</td>
<td align="center">154.9</td>
</tr>
<tr>
<td>RF, matched, uncertainty</td>
<td align="center">36.8</td>
<td align="center">19.1</td>
<td align="center">54.6</td>
<td align="center">1.8</td>
<td align="center">416.2</td>
<td align="center">7.3</td>
<td align="center">9,772</td>
<td align="center">154.9</td>
</tr>
<tr>
<td>SGD, matched, random</td>
<td align="center">51.5</td>
<td align="center">65.5</td>
<td align="center">37.6</td>
<td align="center">141.6</td>
<td align="center">156.3</td>
<td align="center">69.6</td>
<td align="center">382,899</td>
<td align="center">154.9</td>
</tr>
<tr>
<td>SGD, matched, uncertainty</td>
<td align="center">47.8</td>
<td align="center">59.8</td>
<td align="center">35.9</td>
<td align="center">131.2</td>
<td align="center">181.6</td>
<td align="center">57.6</td>
<td align="center">354,872</td>
<td align="center">154.9</td>
</tr>
<tr>
<td>QSC (this work)</td>
<td align="center">89.1</td>
<td align="center">91.2</td>
<td align="center">87.0</td>
<td align="center">0.0</td>
<td align="center">75.7</td>
<td align="center">99.8</td>
<td align="center">0</td>
<td align="center">34.9</td>
</tr>
<tr>
<td colspan="9"><strong>eDocument</strong></td>
</tr>
<tr>
<td>RF, all labels</td>
<td align="center">81.0</td>
<td align="center">85.5</td>
<td align="center">76.5</td>
<td align="center">42.3</td>
<td align="center">86.8</td>
<td align="center">99.8</td>
<td align="center">90,469</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>SGD, all labels</td>
<td align="center">74.0</td>
<td align="center">79.3</td>
<td align="center">68.7</td>
<td align="center">56.3</td>
<td align="center">122.8</td>
<td align="center">92.8</td>
<td align="center">107,737</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>RF, matched, random</td>
<td align="center">35.0</td>
<td align="center">16.0</td>
<td align="center">54.0</td>
<td align="center">1.4</td>
<td align="center">426.0</td>
<td align="center">40.6</td>
<td align="center">9,193</td>
<td align="center">166.2</td>
</tr>
<tr>
<td>RF, matched, uncertainty</td>
<td align="center">32.7</td>
<td align="center">12.3</td>
<td align="center">53.0</td>
<td align="center">3.8</td>
<td align="center">436.2</td>
<td align="center">20.2</td>
<td align="center">16,478</td>
<td align="center">166.2</td>
</tr>
<tr>
<td>SGD, matched, random</td>
<td align="center">60.2</td>
<td align="center">69.5</td>
<td align="center">51.0</td>
<td align="center">110.9</td>
<td align="center">157.1</td>
<td align="center">73.1</td>
<td align="center">233,669</td>
<td align="center">166.2</td>
</tr>
<tr>
<td>SGD, matched, uncertainty</td>
<td align="center">56.7</td>
<td align="center">65.0</td>
<td align="center">48.4</td>
<td align="center">112.6</td>
<td align="center">168.3</td>
<td align="center">66.6</td>
<td align="center">234,284</td>
<td align="center">166.2</td>
</tr>
<tr>
<td>QSC (this work)</td>
<td align="center">86.0</td>
<td align="center">88.1</td>
<td align="center">83.9</td>
<td align="center">0.0</td>
<td align="center">98.1</td>
<td align="center">99.2</td>
<td align="center">0</td>
<td align="center">46.2</td>
</tr>
</tbody>
</table>

<table>
<thead>
<tr>
<th align="left"><strong>Flow</strong></th>
<th align="center"><strong>Classifier − QSC, macro-F1 (pp) [95% CI]</strong></th>
<th align="center"><strong>Seeds classifier/QSC higher</strong></th>
<th align="center"><strong>With minus without P0 (pp) [95% CI]</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="4"><strong>University</strong></td>
</tr>
<tr>
<td>RF, all labels</td>
<td align="center">+2.7 [+1.4; +3.8]*</td>
<td align="center">10/2</td>
<td align="center">+2.2 [+1.6; +2.8]*</td>
</tr>
<tr>
<td>SGD, all labels</td>
<td align="center">−14.8 [−16.9; −13.0]*</td>
<td align="center">0/12</td>
<td align="center">+12.9 [+11.3; +14.4]*</td>
</tr>
<tr>
<td colspan="4"><strong>Workforce</strong></td>
</tr>
<tr>
<td>RF, all labels</td>
<td align="center">−1.4 [−1.9; −1.0]*</td>
<td align="center">1/11</td>
<td align="center">+1.0 [+0.5; +1.4]*</td>
</tr>
<tr>
<td>SGD, all labels</td>
<td align="center">−11.4 [−12.7; −10.4]*</td>
<td align="center">0/12</td>
<td align="center">+6.9 [+6.1; +7.7]*</td>
</tr>
<tr>
<td colspan="4"><strong>eDocument</strong></td>
</tr>
<tr>
<td>RF, all labels</td>
<td align="center">−5.0 [−5.9; −4.1]*</td>
<td align="center">0/12</td>
<td align="center">+5.3 [+4.8; +5.8]*</td>
</tr>
<tr>
<td>SGD, all labels</td>
<td align="center">−12.0 [−13.1; −10.9]*</td>
<td align="center">0/12</td>
<td align="center">+9.2 [+8.2; +10.1]*</td>
</tr>
</tbody>
</table>

Columns and aggregation as in Table S6. Same design as the main You-style runs except the P0 feature (the earlier main results). Second table: paired bootstrap over seeds (10,000 resamples, RNG seed 42); \* CI excludes 0.
