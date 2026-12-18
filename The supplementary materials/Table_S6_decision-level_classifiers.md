# Table S6: full comparison with the decision-level classifiers

## (a) Levels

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
<td align="center">87.9</td>
<td align="center">90.1</td>
<td align="center">85.6</td>
<td align="center">1.3</td>
<td align="center">83.0</td>
<td align="center">100.0</td>
<td align="center">23</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>SGD, all labels</td>
<td align="center">81.0</td>
<td align="center">84.5</td>
<td align="center">77.6</td>
<td align="center">25.2</td>
<td align="center">106.8</td>
<td align="center">90.4</td>
<td align="center">412</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>RF, matched, random</td>
<td align="center">64.1</td>
<td align="center">61.7</td>
<td align="center">66.4</td>
<td align="center">1.6</td>
<td align="center">254.6</td>
<td align="center">93.2</td>
<td align="center">122</td>
<td align="center">169.5</td>
</tr>
<tr>
<td>RF, matched, uncertainty</td>
<td align="center">45.4</td>
<td align="center">33.4</td>
<td align="center">57.4</td>
<td align="center">0.1</td>
<td align="center">373.6</td>
<td align="center">8.9</td>
<td align="center">7</td>
<td align="center">169.5</td>
</tr>
<tr>
<td>SGD, matched, random</td>
<td align="center">56.6</td>
<td align="center">70.2</td>
<td align="center">42.9</td>
<td align="center">135.6</td>
<td align="center">128.9</td>
<td align="center">78.1</td>
<td align="center">2,761</td>
<td align="center">169.5</td>
</tr>
<tr>
<td>SGD, matched, uncertainty</td>
<td align="center">51.8</td>
<td align="center">67.3</td>
<td align="center">36.4</td>
<td align="center">153.2</td>
<td align="center">128.8</td>
<td align="center">65.0</td>
<td align="center">2,950</td>
<td align="center">169.5</td>
</tr>
<tr>
<td>Yin, all labels</td>
<td align="center">81.8</td>
<td align="center">85.5</td>
<td align="center">78.0</td>
<td align="center">29.1</td>
<td align="center">96.6</td>
<td align="center">99.1</td>
<td align="center">798</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>Yin, matched, random</td>
<td align="center">44.3</td>
<td align="center">32.3</td>
<td align="center">56.3</td>
<td align="center">7.4</td>
<td align="center">374.1</td>
<td align="center">53.6</td>
<td align="center">414</td>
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
<td align="center">88.6</td>
<td align="center">90.8</td>
<td align="center">86.5</td>
<td align="center">2.2</td>
<td align="center">76.7</td>
<td align="center">100.0</td>
<td align="center">9,465</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>SGD, all labels</td>
<td align="center">84.6</td>
<td align="center">87.5</td>
<td align="center">81.7</td>
<td align="center">16.4</td>
<td align="center">90.5</td>
<td align="center">95.6</td>
<td align="center">35,649</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>RF, matched, random</td>
<td align="center">56.9</td>
<td align="center">51.1</td>
<td align="center">62.6</td>
<td align="center">0.4</td>
<td align="center">303.0</td>
<td align="center">85.0</td>
<td align="center">3,359</td>
<td align="center">154.9</td>
</tr>
<tr>
<td>RF, matched, uncertainty</td>
<td align="center">42.5</td>
<td align="center">28.5</td>
<td align="center">56.5</td>
<td align="center">0.1</td>
<td align="center">389.1</td>
<td align="center">4.8</td>
<td align="center">1,020</td>
<td align="center">154.9</td>
</tr>
<tr>
<td>SGD, matched, random</td>
<td align="center">55.1</td>
<td align="center">68.2</td>
<td align="center">42.1</td>
<td align="center">132.5</td>
<td align="center">144.4</td>
<td align="center">69.9</td>
<td align="center">360,093</td>
<td align="center">154.9</td>
</tr>
<tr>
<td>SGD, matched, uncertainty</td>
<td align="center">50.6</td>
<td align="center">60.8</td>
<td align="center">40.4</td>
<td align="center">118.9</td>
<td align="center">184.6</td>
<td align="center">55.5</td>
<td align="center">319,853</td>
<td align="center">154.9</td>
</tr>
<tr>
<td>Yin, all labels</td>
<td align="center">73.3</td>
<td align="center">78.0</td>
<td align="center">68.7</td>
<td align="center">48.3</td>
<td align="center">137.7</td>
<td align="center">99.5</td>
<td align="center">164,863</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>Yin, matched, random</td>
<td align="center">35.6</td>
<td align="center">17.0</td>
<td align="center">54.2</td>
<td align="center">2.3</td>
<td align="center">421.5</td>
<td align="center">32.2</td>
<td align="center">13,605</td>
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
<td align="center">86.3</td>
<td align="center">89.2</td>
<td align="center">83.4</td>
<td align="center">16.1</td>
<td align="center">78.3</td>
<td align="center">99.7</td>
<td align="center">42,232</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>SGD, all labels</td>
<td align="center">83.2</td>
<td align="center">86.4</td>
<td align="center">79.9</td>
<td align="center">21.6</td>
<td align="center">95.0</td>
<td align="center">93.2</td>
<td align="center">42,644</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>RF, matched, random</td>
<td align="center">35.6</td>
<td align="center">16.8</td>
<td align="center">54.3</td>
<td align="center">0.7</td>
<td align="center">423.7</td>
<td align="center">38.8</td>
<td align="center">7,054</td>
<td align="center">166.2</td>
</tr>
<tr>
<td>RF, matched, uncertainty</td>
<td align="center">34.5</td>
<td align="center">15.3</td>
<td align="center">53.6</td>
<td align="center">3.3</td>
<td align="center">428.1</td>
<td align="center">13.5</td>
<td align="center">14,995</td>
<td align="center">166.2</td>
</tr>
<tr>
<td>SGD, matched, random</td>
<td align="center">64.6</td>
<td align="center">72.7</td>
<td align="center">56.5</td>
<td align="center">94.7</td>
<td align="center">144.4</td>
<td align="center">70.1</td>
<td align="center">197,004</td>
<td align="center">166.2</td>
</tr>
<tr>
<td>SGD, matched, uncertainty</td>
<td align="center">60.1</td>
<td align="center">67.3</td>
<td align="center">52.9</td>
<td align="center">96.8</td>
<td align="center">166.0</td>
<td align="center">59.8</td>
<td align="center">196,600</td>
<td align="center">166.2</td>
</tr>
<tr>
<td>Yin, all labels</td>
<td align="center">69.6</td>
<td align="center">74.0</td>
<td align="center">65.2</td>
<td align="center">52.0</td>
<td align="center">162.1</td>
<td align="center">98.1</td>
<td align="center">137,492</td>
<td align="center">1,080</td>
</tr>
<tr>
<td>Yin, matched, random</td>
<td align="center">31.3</td>
<td align="center">9.8</td>
<td align="center">52.9</td>
<td align="center">2.1</td>
<td align="center">443.3</td>
<td align="center">19.8</td>
<td align="center">13,433</td>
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

## (b) Classifier minus QSC, macro-F1

<table>
<thead>
<tr>
<th align="left"><strong>Flow</strong></th>
<th align="center"><strong>Difference in pp [95% CI]</strong></th>
<th align="center"><strong>Seeds classifier/QSC higher</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="3"><strong>University</strong></td>
</tr>
<tr>
<td>RF, all labels</td>
<td align="center">+4.9 [+4.0; +5.7]*</td>
<td align="center">12/0</td>
</tr>
<tr>
<td>SGD, all labels</td>
<td align="center">−2.0 [−3.5; −0.6]*</td>
<td align="center">3/9</td>
</tr>
<tr>
<td>RF, matched, random</td>
<td align="center">−18.9 [−22.2; −15.9]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>RF, matched, uncertainty</td>
<td align="center">−37.6 [−39.2; −36.1]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>SGD, matched, random</td>
<td align="center">−26.4 [−31.0; −21.5]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>SGD, matched, uncertainty</td>
<td align="center">−31.2 [−35.6; −25.8]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>Yin, all labels</td>
<td align="center">−1.2 [−2.4; −0.1]*</td>
<td align="center">3/9</td>
</tr>
<tr>
<td>Yin, matched, random</td>
<td align="center">−38.7 [−41.6; −35.8]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td colspan="3"><strong>Workforce</strong></td>
</tr>
<tr>
<td>RF, all labels</td>
<td align="center">−0.5 [−0.6; −0.3]*</td>
<td align="center">1/11</td>
</tr>
<tr>
<td>SGD, all labels</td>
<td align="center">−4.5 [−6.1; −3.4]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>RF, matched, random</td>
<td align="center">−32.2 [−33.9; −30.7]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>RF, matched, uncertainty</td>
<td align="center">−46.6 [−49.0; −44.3]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>SGD, matched, random</td>
<td align="center">−34.0 [−37.7; −30.7]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>SGD, matched, uncertainty</td>
<td align="center">−38.5 [−41.2; −35.9]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>Yin, all labels</td>
<td align="center">−15.8 [−16.8; −14.8]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>Yin, matched, random</td>
<td align="center">−53.5 [−55.5; −51.3]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td colspan="3"><strong>eDocument</strong></td>
</tr>
<tr>
<td>RF, all labels</td>
<td align="center">+0.2 [−0.5; +1.1]</td>
<td align="center">5/7</td>
</tr>
<tr>
<td>SGD, all labels</td>
<td align="center">−2.9 [−3.8; −1.8]*</td>
<td align="center">1/11</td>
</tr>
<tr>
<td>RF, matched, random</td>
<td align="center">−50.5 [−51.9; −49.2]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>RF, matched, uncertainty</td>
<td align="center">−51.6 [−53.3; −49.7]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>SGD, matched, random</td>
<td align="center">−21.4 [−23.1; −19.6]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>SGD, matched, uncertainty</td>
<td align="center">−25.9 [−27.8; −24.1]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>Yin, all labels</td>
<td align="center">−16.4 [−17.2; −15.6]*</td>
<td align="center">0/12</td>
</tr>
<tr>
<td>Yin, matched, random</td>
<td align="center">−54.7 [−55.7; −53.6]*</td>
<td align="center">0/12</td>
</tr>
</tbody>
</table>

Requests of batches 2–7 (720 per stream), pooled per stream; levels are means over the three hold-out strategies within a seed, then over the 12 main seeds; counts are per stream. RF and SGD: our You-style reimplementation with the P0 feature (Section 5.2); matched: labels revealed per batch equal to QSC's queries in that batch, plus the 120 warm-up requests labelled by P<sub>0</sub>, chosen at random or by uncertainty sampling (Yin: random only). Permit and deny F1: F1 of the permit and deny classes. Δh recall: share of the permissions of the two held-out targets (union of their Δh) that the final model or policy grants. Granted outside truth: permissions of S × O × Ops granted by the final model or policy but denied by the final truth. Supervision: request labels for the classifiers, reviewer queries for QSC; the units differ. (b): paired bootstrap over seeds (10,000 resamples, RNG seed 42); \* CI excludes 0.

Yin: our adaptation of the authors' code with the corrected training (Table S8), re-run on the same 108 main streams.
