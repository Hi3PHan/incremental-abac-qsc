# Table S4: review load and query size

## (a) Levels

<table>
<thead>
<tr>
<th align="left"><strong>Flow</strong></th>
<th align="center"><strong>Queries asked (36 streams)</strong></th>
<th align="center"><strong>Queries per stream</strong></th>
<th align="center"><strong>Review load per stream (permissions)</strong></th>
<th align="center"><strong>Median |NewAllow| per query (Q1–Q3)</strong></th>
<th align="center"><strong>Mean of per-stream medians</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="6"><strong>University</strong></td>
</tr>
<tr>
<td>S0</td>
<td align="center">2,144</td>
<td align="center">59.6</td>
<td align="center">2,112</td>
<td align="center">16 (4–24)</td>
<td align="center">14.7</td>
</tr>
<tr>
<td>M0</td>
<td align="center">2,254</td>
<td align="center">62.6</td>
<td align="center">2,240</td>
<td align="center">16 (6–24)</td>
<td align="center">15.6</td>
</tr>
<tr>
<td>QSC</td>
<td align="center">1,781</td>
<td align="center">49.5</td>
<td align="center">1,053</td>
<td align="center">4 (2–12)</td>
<td align="center">5.1</td>
</tr>
<tr>
<td colspan="6"><strong>Workforce</strong></td>
</tr>
<tr>
<td>S0</td>
<td align="center">2,289</td>
<td align="center">63.6</td>
<td align="center">266,318</td>
<td align="center">186 (36–1,059)</td>
<td align="center">237.5</td>
</tr>
<tr>
<td>M0</td>
<td align="center">2,289</td>
<td align="center">63.6</td>
<td align="center">273,696</td>
<td align="center">248 (63–1,260)</td>
<td align="center">300.4</td>
</tr>
<tr>
<td>QSC</td>
<td align="center">1,258</td>
<td align="center">34.9</td>
<td align="center">2,614</td>
<td align="center">33 (18–74)</td>
<td align="center">38.4</td>
</tr>
<tr>
<td colspan="6"><strong>eDocument</strong></td>
</tr>
<tr>
<td>S0</td>
<td align="center">2,460</td>
<td align="center">68.3</td>
<td align="center">1,105,476</td>
<td align="center">762 (254–10,584)</td>
<td align="center">1,661.0</td>
</tr>
<tr>
<td>M0</td>
<td align="center">2,460</td>
<td align="center">68.3</td>
<td align="center">1,158,154</td>
<td align="center">816.5 (307.5–11,462)</td>
<td align="center">1,964.9</td>
</tr>
<tr>
<td>QSC</td>
<td align="center">1,662</td>
<td align="center">46.2</td>
<td align="center">74,748</td>
<td align="center">36 (17–98)</td>
<td align="center">75.5</td>
</tr>
</tbody>
</table>

## (b) Differences

<table>
<thead>
<tr>
<th align="left"><strong>Contrast</strong></th>
<th align="center"><strong>Review load [95% CI] (seeds +/−)</strong></th>
<th align="center"><strong>Load saving (%)</strong></th>
<th align="center"><strong>Per-stream median query size [95% CI] (seeds +/−)</strong></th>
<th align="center"><strong>Pooled median ratio (×)</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="5"><strong>University</strong></td>
</tr>
<tr>
<td>QSC − S0</td>
<td align="center">−1,059 [−1,264; −826]* (0/12)</td>
<td align="center">50</td>
<td align="center">−9.6 [−11.9; −7.1]* (0/12)</td>
<td align="center">4.0</td>
</tr>
<tr>
<td>QSC − M0</td>
<td align="center">−1,187 [−1,410; −931]* (0/12)</td>
<td align="center">53</td>
<td align="center">−10.5 [−12.4; −8.4]* (0/12)</td>
<td align="center">4.0</td>
</tr>
<tr>
<td colspan="5"><strong>Workforce</strong></td>
</tr>
<tr>
<td>QSC − S0</td>
<td align="center">−263,704 [−304,587; −225,427]* (0/12)</td>
<td align="center">99</td>
<td align="center">−199.1 [−260.3; −143.7]* (0/12)</td>
<td align="center">5.6</td>
</tr>
<tr>
<td>QSC − M0</td>
<td align="center">−271,082 [−312,910; −232,468]* (0/12)</td>
<td align="center">99</td>
<td align="center">−262.0 [−342.5; −195.5]* (0/12)</td>
<td align="center">7.5</td>
</tr>
<tr>
<td colspan="5"><strong>eDocument</strong></td>
</tr>
<tr>
<td>QSC − S0</td>
<td align="center">−1,030,728 [−1,227,485; −866,467]* (0/12)</td>
<td align="center">93</td>
<td align="center">−1,585.5 [−2,364.5; −997.9]* (0/12)</td>
<td align="center">21.2</td>
</tr>
<tr>
<td>QSC − M0</td>
<td align="center">−1,083,405 [−1,287,830; −907,911]* (0/12)</td>
<td align="center">94</td>
<td align="center">−1,889.4 [−3,101.4; −1,062.2]* (0/12)</td>
<td align="center">22.7</td>
</tr>
</tbody>
</table>

12 main seeds × 3 hold-out strategies per domain and flow. Query size \|NewAllow\| is measured when the query is asked, i.e., after the approvals earlier in the same batch; the review load is the sum of these sizes over the queries asked (rejection-implied skips of QSC are not queries). Levels: mean over strategies within a seed, then over seeds; the pooled median and quartiles pool all queries of the 36 streams. Differences: paired bootstrap over seeds (10,000 resamples, RNG seed 42); \* CI excludes 0; seeds +/−: seeds in which QSC is higher/lower. Load saving: 1 − load(QSC)/load(flow). Pooled median ratio: pooled median of the flow divided by that of QSC (how many times narrower the median QSC query is). The QSC sizes equal the stored ones in all 108 runs; for S0 and M0 the sizes replace earlier values measured at the start of the batch.
