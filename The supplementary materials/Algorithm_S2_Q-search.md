# Algorithm S2: demand-guided candidate search (Q-search)

<table>
<tbody>
<tr>
<td align="right"></td>
<td><strong>Input: </strong>catalogue S × O × Ops with attributes; policy P<sub>t</sub>; promoted permissions Π; outstanding demand D<sub>t</sub> ⊆ Π; limits L = 4, A = 96, B = 8, X = 65,536, M = 128; risk limit ρ; flag QSW</td>
</tr>
<tr>
<td align="right"></td>
<td><strong>Output: </strong>proposals R for the candidate pool</td>
</tr>
<tr>
<td align="right">1:</td>
<td>for each operation op that occurs in Π do</td>
</tr>
<tr>
<td align="right">2:</td>
<td>&emsp;&emsp;T<sub>op</sub> ← the permissions of Π with operation op (sorted); masks below are bitsets over T<sub>op</sub></td>
</tr>
<tr>
<td align="right">3:</td>
<td>&emsp;&emsp;for each atom α = (side, attribute = value) of the subjects and objects in T<sub>op</sub> (identifiers excluded): mask(α) ← {p ∈ T<sub>op</sub> : p matches α}</td>
</tr>
<tr>
<td align="right">4:</td>
<td>&emsp;&emsp;keep the atoms whose mask meets D<sub>t</sub> and covers at least two subjects (QSW: or at least two permissions of one subject)</td>
</tr>
<tr>
<td align="right">5:</td>
<td>&emsp;&emsp;order them by |mask(α) ∩ D<sub>t</sub>|, then |mask(α)|, both decreasing; keep the first A</td>
</tr>
<tr>
<td align="right">6:</td>
<td>&emsp;&emsp;F<sub>op</sub> ← the single atoms (level 1)</td>
</tr>
<tr>
<td align="right">7:</td>
<td>x ← 0</td>
</tr>
<tr>
<td align="right">8:</td>
<td>for ℓ = 2 to L do</td>
</tr>
<tr>
<td align="right">9:</td>
<td>&emsp;&emsp;while some operation has an unvisited extension and x &lt; X do &nbsp;&nbsp;▹ operations in turn</td>
</tr>
<tr>
<td align="right">10:</td>
<td>&emsp;&emsp;&emsp;&emsp;c′ ← c ∧ α for the next node c ∈ F<sub>op</sub> and atom α of higher index on another (side, attribute); x ← x + 1</td>
</tr>
<tr>
<td align="right">11:</td>
<td>&emsp;&emsp;&emsp;&emsp;mask(c′) ← mask(c) ∩ mask(α); discard c′ if mask(c′) ∩ D<sub>t</sub> = ∅ or mask(c′) covers one subject only (QSW: unless it holds two permissions)</td>
</tr>
<tr>
<td align="right">12:</td>
<td>&emsp;&emsp;&emsp;&emsp;n ← |Sem(c′) \ Sem(P<sub>t</sub>)|; d ← |mask(c′) ∩ D<sub>t</sub>|; Q(c′) ← d<sup>2</sup> / (n (ℓ + 2)) &nbsp;&nbsp;▹ Eq. (5), WSC = ℓ + 1; exact bitset counts</td>
</tr>
<tr>
<td align="right">13:</td>
<td>&emsp;&emsp;&emsp;&emsp;if c′ has atoms on both sides then add c′ to the pool Z<sub>op,ℓ</sub></td>
</tr>
<tr>
<td align="right">14:</td>
<td>&emsp;&emsp;for each op: F<sub>op</sub> ← the B best level-ℓ nodes of each shape (number of subject atoms), ordered by Q, d, |mask| (decreasing) and canonical key &nbsp;&nbsp;▹ beam</td>
</tr>
<tr>
<td align="right">15:</td>
<td>&emsp;&emsp;if x = X then stop deepening</td>
</tr>
<tr>
<td align="right">16:</td>
<td>order each pool Z<sub>op,ℓ</sub> by the same key; R ← ∅; m ← 0</td>
</tr>
<tr>
<td align="right">17:</td>
<td>while some pool is non-empty and m &lt; M do &nbsp;&nbsp;▹ pools in turn, shortest rules first</td>
</tr>
<tr>
<td align="right">18:</td>
<td>&emsp;&emsp;c ← next node of the next pool; m ← m + 1</td>
</tr>
<tr>
<td align="right">19:</td>
<td>&emsp;&emsp;if n = 0 or d = 0 or (n − d)/n &gt; ρ then continue</td>
</tr>
<tr>
<td align="right">20:</td>
<td>&emsp;&emsp;if NewAllow(c) equals that of a proposal in R then continue</td>
</tr>
<tr>
<td align="right">21:</td>
<td>&emsp;&emsp;R ← R ∪ {c} &nbsp;&nbsp;▹ the rule (conjunction of the atoms of c) → op</td>
</tr>
<tr>
<td align="right">22:</td>
<td>return R &nbsp;&nbsp;▹ merged into the pool in line 27 of Algorithm S1</td>
</tr>
</tbody>
</table>

Q-search sees only the policy, the catalogue and the promoted demand, never the truth. Atoms are single attribute = value conditions, so a node with ℓ atoms is a rule with ℓ single-valued conditions and one operation, whose WSC is ℓ + 1; hence the beam key equals Q of Eq. (5) (Proposition 1). The budget X counts extensions over all operations and levels; M counts every proposal taken from the pools, including those dropped in lines 19–20.
