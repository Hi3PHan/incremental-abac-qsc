# Algorithm S1: per-batch policy update

<table>
<tbody>
<tr>
<td align="right"></td>
<td><strong>Input: </strong>policy P<sub>t</sub>; batch B<sub>t</sub>; triage groups 𝒢 and promoted requests Π from earlier batches; demand graphs G<sup>−</sup><sub>op</sub> with biclique index ℐ<sub>op</sub>; budget K; risk limit ρ</td>
</tr>
<tr>
<td align="right"></td>
<td><strong>Output: </strong>policy P<sub>t+1</sub>; approved rules ΔR<sub>t</sub></td>
</tr>
<tr>
<td align="right">1:</td>
<td>for each request e = (s, o, op) of B<sub>t</sub> do &nbsp;&nbsp;▹ Step 1: policy evaluation</td>
</tr>
<tr>
<td align="right">2:</td>
<td>&emsp;&emsp;AD(e) ← decision of P<sub>t</sub> on e</td>
</tr>
<tr>
<td align="right">3:</td>
<td>&emsp;&emsp;if AD(e) = permit then update the usage statistics of the rules of P<sub>t</sub> that permit e</td>
</tr>
<tr>
<td align="right">4:</td>
<td>Den<sub>t</sub> ← denied requests of B<sub>t</sub> with complete entity data &nbsp;&nbsp;▹ Step 2: request triage</td>
</tr>
<tr>
<td align="right">5:</td>
<td>for each r ∈ Den<sub>t</sub> and each pattern key g = (op, a = v, b = w) of r do &nbsp;&nbsp;▹ identifiers excluded</td>
</tr>
<tr>
<td align="right">6:</td>
<td>&emsp;&emsp;add r to group g ∈ 𝒢 and update m<sub>g</sub>, k<sub>g</sub>, S<sub>g</sub>, O<sub>g</sub> &nbsp;&nbsp;▹ denial records persist across batches</td>
</tr>
<tr>
<td align="right">7:</td>
<td>Score<sub>AHP</sub>(g) ← AHP-weighted sum of normalized m<sub>g</sub>, k<sub>g</sub> and √(|S<sub>g</sub>||O<sub>g</sub>|), for every g ∈ 𝒢</td>
</tr>
<tr>
<td align="right">8:</td>
<td>𝒬<sub>t</sub> ← {g ∈ 𝒢 : m<sub>g</sub> ≥ 4, k<sub>g</sub> ≥ 2, |S<sub>g</sub>| ≥ 2, |O<sub>g</sub>| ≥ 2, Score<sub>AHP</sub>(g) ≥ 0.5} &nbsp;&nbsp;▹ Eq. (2)</td>
</tr>
<tr>
<td align="right">9:</td>
<td>Prom<sub>t</sub> ← requests of groups in 𝒬<sub>t</sub> not promoted before; Π ← Π ∪ Prom<sub>t</sub></td>
</tr>
<tr>
<td align="right">10:</td>
<td>remove from 𝒢 the groups not updated for more than 20 batches</td>
</tr>
<tr>
<td align="right">11:</td>
<td>E<sub>new</sub> ← ∅ &nbsp;&nbsp;▹ Step 3: graph update</td>
</tr>
<tr>
<td align="right">12:</td>
<td>for each r = (s, o, op) ∈ Prom<sub>t</sub> do</td>
</tr>
<tr>
<td align="right">13:</td>
<td>&emsp;&emsp;add edge (s, o) to G<sup>−</sup><sub>op</sub>, or update its count, batches and request identifiers; if the edge is new, E<sub>new</sub> ← E<sub>new</sub> ∪ {(s, o, op)}</td>
</tr>
<tr>
<td align="right">14:</td>
<td>group the edges (u, o, op) ∈ E<sub>new</sub> by (op, V) with V = N(u) ∪ N(o) ∪ {u, o}</td>
</tr>
<tr>
<td align="right">15:</td>
<td>for each group (op, V) do</td>
</tr>
<tr>
<td align="right">16:</td>
<td>&emsp;&emsp;enumerate the maximal bicliques of G<sup>−</sup><sub>op</sub>[V] with at least σ<sub>min</sub> = 2 subjects (NextClosure)</td>
</tr>
<tr>
<td align="right">17:</td>
<td>&emsp;&emsp;for each such biclique β that contains a new edge: remove from ℐ<sub>op</sub> every biclique contained in β; add β</td>
</tr>
<tr>
<td align="right">18:</td>
<td>D<sub>t</sub> ← permissions of the requests in Π that P<sub>t</sub> denies &nbsp;&nbsp;▹ Eq. (1)</td>
</tr>
<tr>
<td align="right">19:</td>
<td>C ← ∅ &nbsp;&nbsp;▹ Step 4: candidate mining</td>
</tr>
<tr>
<td align="right">20:</td>
<td>for each operation op and each β = (S<sub>β</sub>, O<sub>β</sub>) ∈ ℐ<sub>op</sub> do</td>
</tr>
<tr>
<td align="right">21:</td>
<td>&emsp;&emsp;c ← (subject values shared by all of S<sub>β</sub>) ∧ (object values shared by all of O<sub>β</sub>) → op; skip c unless both sides have conditions</td>
</tr>
<tr>
<td align="right">22:</td>
<td>&emsp;&emsp;drop the conditions of c that do not change Sem(c) on S × O × Ops; skip c if its canonical key was seen</td>
</tr>
<tr>
<td align="right">23:</td>
<td>&emsp;&emsp;if NewAllow(c) = Sem(c) \ Sem(P<sub>t</sub>) ≠ ∅ and NewAllow(c) ∩ D<sub>t</sub> ≠ ∅ then add c to C (EXPAND if Sem(c) ⊋ Sem(r) for some r ∈ P<sub>t</sub>, else ADD)</td>
</tr>
<tr>
<td align="right">24:</td>
<td>University profile only: bicliques without shared conditions on both sides are split by attribute value into further sources (≤ 8 per biclique, ≤ 128 per batch, ≥ 2 subjects), treated as in lines 21–23</td>
</tr>
<tr>
<td align="right">25:</td>
<td>for each c ∈ C and each of its first 8 conditions, until 128 generalizations were tried: c′ ← c without that condition; add c′ to C if its key is new and NewAllow(c′) ∩ D<sub>t</sub> ≠ ∅ &nbsp;&nbsp;▹ GENERALIZE</td>
</tr>
<tr>
<td align="right">26:</td>
<td>compute coverage, reliability 1 − Risk(c), support, stability and diversity and Score<sub>AHP</sub>(c) for every c ∈ C &nbsp;&nbsp;▹ Eq. (4)</td>
</tr>
<tr>
<td align="right">27:</td>
<td>if the flow uses Q-search then C ← C ∪ Q-search(P<sub>t</sub>, Π, D<sub>t</sub>) (Algorithm S2), dropping proposals whose canonical key or NewAllow equals that of a candidate already in C</td>
</tr>
<tr>
<td align="right">28:</td>
<td>(P<sub>t</sub>, ΔR<sub>t</sub>) ← Algorithm 1 on (C, P<sub>t</sub>, D<sub>t</sub>, K, ρ) &nbsp;&nbsp;▹ Step 5; M0: same loop, selection by Score<sub>AHP</sub>, no skipping</td>
</tr>
<tr>
<td align="right">29:</td>
<td>if ΔR<sub>t</sub> ≠ ∅ then &nbsp;&nbsp;▹ Step 6: policy update (Section 4.6)</td>
</tr>
<tr>
<td align="right">30:</td>
<td>&emsp;&emsp;visit the accepted rules by increasing |Sem| and decreasing WSC; remove a rule whose Sem lies in the union of the remaining rules</td>
</tr>
<tr>
<td align="right">31:</td>
<td>&emsp;&emsp;merge accepted rules with identical conditions over the union of their operations; drop conjuncts that do not change a rule's Sem; repeat line 30</td>
</tr>
<tr>
<td align="right">32:</td>
<td>&emsp;&emsp;if Sem(P<sub>t</sub>) changed, a rule of P<sub>0</sub> was removed or the WSC increased then halt the run &nbsp;&nbsp;▹ Eq. (7)</td>
</tr>
<tr>
<td align="right">33:</td>
<td>return P<sub>t+1</sub> ← P<sub>t</sub> and ΔR<sub>t</sub></td>
</tr>
</tbody>
</table>

Steps 1–6 are the numbered boxes of Fig. 1. Lines 4–10 keep every valid denied request as a denial record in the triage groups, which persist across batches; only promoted requests reach the demand graphs (line 13), and the graphs are insertion-only. In Algorithm 1, approved rules are added to P<sub>t</sub> as soon as they are approved, so NewAllow is recomputed against the updated policy at every slot. AHP normalization: see the note of Table S2. Flows: M0 skips line 27 and selects by Score<sub>AHP</sub> in line 28; QSC uses Q-search, Q-review and rejection-implied skipping (with single-subject evidence in Q-search on Workforce).
