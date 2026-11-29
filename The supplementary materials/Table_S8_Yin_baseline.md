# Table S8: detailed results and configuration of the Yin et al. baseline

## (a) Configuration

<table>
<thead>
<tr>
<th align="left"><strong>Setting</strong></th>
<th align="center"><strong>Yin et al. (2024)</strong></th>
<th align="center"><strong>Our adaptation (main run)</strong></th>
<th align="center"><strong>Fidelity check</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td>Code</td>
<td>Authors' repository ACHG-SSLF, commit d3543b4, GPL-3.0</td>
<td>Encoder, dot-product head, loss, per-step training function and RF settings kept; data loading and training loop rewritten for the streams</td>
<td>Same training as the main run</td>
</tr>
<tr>
<td>Graph</td>
<td>ACHG-All: User and Resource nodes; separate node types for high-cardinality attributes (Title, Manager, Department)</td>
<td>User and Resource nodes; one shared Attribute node type keyed by (attribute, value), side-specific relations; access edges from the revealed permits not held out for supervision or validation</td>
<td>The authors' Amazon ACHG-All graph</td>
</tr>
<tr>
<td>Classifier features</td>
<td>NodeEmb+ (embeddings of both endpoints and their original attributes)</td>
<td>NodeEmb+ and a one-hot operation (pilot: NodeEmb)</td>
<td>NodeEmb+ (NodeEmb reported as context)</td>
</tr>
<tr>
<td>Encoder</td>
<td>Two SAGEConv layers, heterogeneous (to_hetero, sum)</td>
<td>Same</td>
<td>Same</td>
</tr>
<tr>
<td>Embedding width</td>
<td>Not stated for Tables 3–4; 64 in Fig. 7; repository default 256</td>
<td>256 (repository default, not tuned)</td>
<td>64</td>
</tr>
<tr>
<td>Mini-batches and optimizer</td>
<td>Fan-out [20, 10], batch 1,024, Adam, learning rate 0.001</td>
<td>Fan-out [20, 10], batch 1,024, Adam, learning rate 0.001</td>
<td>Same</td>
</tr>
<tr>
<td>Link-task supervision</td>
<td>Access edges with 2 sampled negatives per positive; 10% held out for validation</td>
<td>Unique (user, resource) pairs with a revealed permit; 10% held out for validation (fixed 2:1 sampled negatives), 30% of the rest supervised; 2 sampled negatives per positive, resampled every step</td>
<td>As the paper (2 sampled negatives per positive, resampled every step)</td>
</tr>
<tr>
<td>Training and stopping</td>
<td>Epochs of mini-batches; validation loss, patience 10, Δ = 10<sup>−5</sup>, ≤ 1,000 epochs</td>
<td>Epochs of mini-batches, ≤ 1,000; early stopping on validation loss, patience 10, minimum improvement 10<sup>−5</sup>, best state restored; encoder left untrained when a prefix has fewer than two positive pairs</td>
<td>Same rule (53 steps per epoch on the Amazon data)</td>
</tr>
<tr>
<td>Training on the main streams</td>
<td>—</td>
<td>1,834 fits, of which 73 untrained (fewer than two positive pairs); trained fits: median 39 positive pairs in all (max 625), of which a median of 10 are supervision edges; one gradient step per epoch; steps to best median 1 (max 17); total steps median 11 (max 27); best epoch 1 in 57%; last/best validation loss median 7.65</td>
<td>Median 4,876 steps to the best validation loss</td>
</tr>
<tr>
<td>Random forest</td>
<td>100 trees, depth 50, seed 0</td>
<td>100 trees, depth 50, seed 0</td>
<td>Same</td>
</tr>
<tr>
<td>Protocol</td>
<td>Offline: train/test split of the log</td>
<td>Online: predict each batch, then reveal its labels; GNN and RF refitted at every changed label prefix; 120 warm-up labels from P<sub>0</sub>; all labels or matched (random only)</td>
<td>Offline split as in the authors' scripts (test 33%)</td>
</tr>
<tr>
<td>Seeds</td>
<td>—</td>
<td>Stream seeds 31138–31149; pilot 31138–31140</td>
<td>94001–94005</td>
</tr>
</tbody>
</table>

## (b) Fidelity check on the authors' Amazon data: PASS

<table>
<thead>
<tr>
<th align="left"><strong>Seed</strong></th>
<th align="center"><strong>Epochs run</strong></th>
<th align="center"><strong>Best epoch</strong></th>
<th align="center"><strong>Steps to best</strong></th>
<th align="center"><strong>Accuracy (%)</strong></th>
<th align="center"><strong>Deny-class F1 (%)</strong></th>
<th align="center"><strong>Macro-F1 (%)</strong></th>
<th align="center"><strong>NodeEmb accuracy (%)</strong></th>
<th align="center"><strong>NodeEmb deny F1 (%)</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td>94001</td>
<td align="center">132</td>
<td align="center">122</td>
<td align="center">6,466</td>
<td align="center">76.55</td>
<td align="center">76.55</td>
<td align="center">76.55</td>
<td align="center">76.49</td>
<td align="center">76.48</td>
</tr>
<tr>
<td>94002</td>
<td align="center">102</td>
<td align="center">92</td>
<td align="center">4,876</td>
<td align="center">76.38</td>
<td align="center">76.25</td>
<td align="center">76.38</td>
<td align="center">76.21</td>
<td align="center">76.22</td>
</tr>
<tr>
<td>94003</td>
<td align="center">134</td>
<td align="center">124</td>
<td align="center">6,572</td>
<td align="center">76.12</td>
<td align="center">76.07</td>
<td align="center">76.12</td>
<td align="center">76.44</td>
<td align="center">76.25</td>
</tr>
<tr>
<td>94004</td>
<td align="center">95</td>
<td align="center">85</td>
<td align="center">4,505</td>
<td align="center">76.74</td>
<td align="center">76.64</td>
<td align="center">76.74</td>
<td align="center">76.24</td>
<td align="center">76.09</td>
</tr>
<tr>
<td>94005</td>
<td align="center">91</td>
<td align="center">81</td>
<td align="center">4,293</td>
<td align="center">75.98</td>
<td align="center">75.92</td>
<td align="center">75.98</td>
<td align="center">76.26</td>
<td align="center">76.26</td>
</tr>
<tr>
<td><strong>Mean (SD)</strong></td>
<td align="center"></td>
<td align="center"></td>
<td align="center">4,876 (median)</td>
<td align="center">76.35 (0.31)</td>
<td align="center">76.29 (0.31)</td>
<td align="center">76.35 (0.31)</td>
<td align="center">76.33</td>
<td align="center">76.26</td>
</tr>
<tr>
<td><strong>Yin et al. (2024), Table 3</strong></td>
<td align="center"></td>
<td align="center"></td>
<td align="center"></td>
<td align="center">76.25</td>
<td align="center">76.23</td>
<td align="center">—</td>
<td align="center"></td>
<td align="center"></td>
</tr>
</tbody>
</table>

Balanced log of the authors (21,142 requests), graph ACHG-All, features NodeEmb+, RF; width 64; 5 declared seeds; metrics on the RF test set (33%, 6,977 requests); deny class = access denied (the negative class of the paper). Locked rule: PASS if the mean accuracy and the mean deny-class F1 each lie within ±2.0 pp of 76.25% and 76.23%. Result: PASS (76.35% vs. 76.25%; 76.29% vs. 76.23%). The training of the main run before the fix (one gradient step per fit epoch on observed denials only) was replaced by this procedure, which panel (c) uses on the main streams.

## (c) Results of the main run (corrected training)

<table>
<thead>
<tr>
<th align="left"><strong>Arm</strong></th>
<th align="center"><strong>Macro-F1 (%)</strong></th>
<th align="center"><strong>Permit F1 (%)</strong></th>
<th align="center"><strong>Deny F1 (%)</strong></th>
<th align="center"><strong>False grants</strong></th>
<th align="center"><strong>False denials</strong></th>
<th align="center"><strong>Granted outside truth</strong></th>
<th align="center"><strong>Labels</strong></th>
<th align="center"><strong>QSC − Yin, macro-F1 (pp) [95% CI] (seeds +/−)</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="9"><strong>University</strong></td>
</tr>
<tr>
<td>All labels</td>
<td align="center">81.8</td>
<td align="center">85.5</td>
<td align="center">78.0</td>
<td align="center">29.1</td>
<td align="center">96.6</td>
<td align="center">798</td>
<td align="center">1,080</td>
<td align="center">+1.2 [+0.1; +2.4]* (9/3)</td>
</tr>
<tr>
<td>Matched, random</td>
<td align="center">44.3</td>
<td align="center">32.3</td>
<td align="center">56.3</td>
<td align="center">7.4</td>
<td align="center">374.1</td>
<td align="center">414</td>
<td align="center">169.5</td>
<td align="center">+38.7 [+35.8; +41.6]* (12/0)</td>
</tr>
<tr>
<td colspan="9"><strong>Workforce</strong></td>
</tr>
<tr>
<td>All labels</td>
<td align="center">73.3</td>
<td align="center">78.0</td>
<td align="center">68.7</td>
<td align="center">48.3</td>
<td align="center">137.7</td>
<td align="center">164,863</td>
<td align="center">1,080</td>
<td align="center">+15.8 [+14.8; +16.8]* (12/0)</td>
</tr>
<tr>
<td>Matched, random</td>
<td align="center">35.6</td>
<td align="center">17.0</td>
<td align="center">54.2</td>
<td align="center">2.3</td>
<td align="center">421.5</td>
<td align="center">13,605</td>
<td align="center">154.9</td>
<td align="center">+53.5 [+51.3; +55.5]* (12/0)</td>
</tr>
<tr>
<td colspan="9"><strong>eDocument</strong></td>
</tr>
<tr>
<td>All labels</td>
<td align="center">69.6</td>
<td align="center">74.0</td>
<td align="center">65.2</td>
<td align="center">52.0</td>
<td align="center">162.1</td>
<td align="center">137,492</td>
<td align="center">1,080</td>
<td align="center">+16.4 [+15.6; +17.2]* (12/0)</td>
</tr>
<tr>
<td>Matched, random</td>
<td align="center">31.3</td>
<td align="center">9.8</td>
<td align="center">52.9</td>
<td align="center">2.1</td>
<td align="center">443.3</td>
<td align="center">13,433</td>
<td align="center">166.2</td>
<td align="center">+54.7 [+53.6; +55.7]* (12/0)</td>
</tr>
</tbody>
</table>

216 runs (108 main streams × 2 arms), all completed; request metrics over batches 2–7 (720 requests per stream); means over strategies within seed, then over the 12 main seeds; counts per stream; labels include the 120 warm-up labels from P<sub>0</sub>. Differences: paired bootstrap over seeds (10,000 resamples, RNG seed 42); \* CI excludes 0; seeds +/−: seeds in which QSC is higher/lower. The You-style and QSC rows on the same streams are in Table S6.

Early stopping keeps the encoder after a median of 1 gradient step (at most 17), because the model memorises its few supervision edges (median 10 per fit) and the validation loss then rises; in 57% of the trained fits, no step lowered the validation loss below its value at the initial weights.
