# Table S1: composition of the request streams

<table>
<thead>
<tr>
<th align="left"><strong>Flow</strong></th>
<th align="center"><strong>Permitted by P<sub>t</sub></strong></th>
<th align="center"><strong>Missed permissions (valid, denied)</strong></th>
<th align="center"><strong>Correct denials (outside the truth)</strong></th>
<th align="center"><strong>Promoted by triage</strong></th>
<th align="center"><strong>of which correct denials</strong></th>
<th align="center"><strong>Correct denials promoted (%)</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="7"><strong>University</strong></td>
</tr>
<tr>
<td>S0</td>
<td align="center">504.4</td>
<td align="center">119.6</td>
<td align="center">336.0</td>
<td align="center">363.9</td>
<td align="center">243.1</td>
<td align="center">72</td>
</tr>
<tr>
<td>M0</td>
<td align="center">504.0</td>
<td align="center">120.0</td>
<td align="center">336.0</td>
<td align="center">364.3</td>
<td align="center">243.1</td>
<td align="center">72</td>
</tr>
<tr>
<td>QSC</td>
<td align="center">503.5</td>
<td align="center">120.5</td>
<td align="center">336.0</td>
<td align="center">364.7</td>
<td align="center">243.2</td>
<td align="center">72</td>
</tr>
<tr>
<td colspan="7"><strong>Workforce</strong></td>
</tr>
<tr>
<td>S0</td>
<td align="center">518.6</td>
<td align="center">105.4</td>
<td align="center">336.0</td>
<td align="center">441.1</td>
<td align="center">335.8</td>
<td align="center">100</td>
</tr>
<tr>
<td>M0</td>
<td align="center">520.9</td>
<td align="center">103.1</td>
<td align="center">336.0</td>
<td align="center">438.8</td>
<td align="center">335.8</td>
<td align="center">100</td>
</tr>
<tr>
<td>QSC</td>
<td align="center">548.3</td>
<td align="center">75.7</td>
<td align="center">336.0</td>
<td align="center">411.4</td>
<td align="center">335.8</td>
<td align="center">100</td>
</tr>
<tr>
<td colspan="7"><strong>eDocument</strong></td>
</tr>
<tr>
<td>S0</td>
<td align="center">441.8</td>
<td align="center">182.3</td>
<td align="center">336.0</td>
<td align="center">518.2</td>
<td align="center">336.0</td>
<td align="center">100</td>
</tr>
<tr>
<td>M0</td>
<td align="center">443.6</td>
<td align="center">180.4</td>
<td align="center">336.0</td>
<td align="center">516.3</td>
<td align="center">336.0</td>
<td align="center">100</td>
</tr>
<tr>
<td>QSC</td>
<td align="center">525.9</td>
<td align="center">98.1</td>
<td align="center">336.0</td>
<td align="center">434.1</td>
<td align="center">336.0</td>
<td align="center">100</td>
</tr>
</tbody>
</table>

Mean per stream over the 36 clean streams of each domain (12 main seeds 31138–31149 × 3 hold-out strategies); 960 requests per stream (8 batches of 120). Each batch has 42 requests outside the truth (correct denials), so 336 per stream by construction. Missed permissions: valid requests denied by P<sub>t</sub> when they arrive. Promoted by triage: requests promoted to outstanding demand over the stream (Section 3.2). Columns 5–6 judge a promoted request by the truth of the batch in which it is promoted; judged by the truth of the batch in which it arrives, University would have 244.3 (73%) in every flow. Under an exact reviewer no flow grants a request outside the truth, so every permitted request is valid.
