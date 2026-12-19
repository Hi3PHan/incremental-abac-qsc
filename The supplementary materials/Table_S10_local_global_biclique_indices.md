# Table S10: exact comparison of local and global maximal biclique indices (Section 4.2)

| Update mode | Streams | Batches | ≥2 new edges | Pruned batches | Mismatches |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Insertion only | 3,000 | 19,470 | 11,700 | 0 | 0 |
| Insertion and pruning | 1,000 | 6,650 | 4,175 | 1,985 | 0 |
| Total | 4,000 | 26,120 | 15,875 | 1,985 | 0 |

After each batch, the local maximal biclique sets for every operation matched both global recomputation and exhaustive enumeration (zero mismatches, no truncation). Streams had 2–7 subjects, 2–7 objects, 1–2 operations and 3–10 batches of 1–8 requests. Minimum support was 1, 2 or 3. The insertion-only test (seed 20261127) included 11,584 batches at minimum support 2. The stress test (seed 20261128) removed one random edge with probability 0.3 per batch and rebuilt the affected index. New edges were counted before pruning.
