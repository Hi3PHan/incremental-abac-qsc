# Benchmark policies

`university.abac`, `workforce.abac` and `edocument.abac` are the three ABAC policy catalogues used in the paper. They come from ABAC Lab (manuscript reference [55]), `DATASETS/abac-datasets/` at commit `3539fc9cc153f6084f9590f0aa08dca00d105fe2` of https://github.com/ABAC-Lab-Admin/ABAC-Lab. The University policy is also one of the case studies released by Xu and Stoller (Stony Brook University, https://www3.cs.stonybrook.edu/~stoller/software/) under GPL-3.0; that release's licence notice is copied here as `LICENSE`. For the original authors and terms of the Workforce and eDocument policies, see ABAC Lab. These files keep their upstream licences; they are not covered by the MIT licence of this repository.

The files here have CRLF line endings. Apart from line endings they are identical to the ABAC Lab files at that commit. The code checks each one against the SHA-256 recorded in `experiments/qsc_profiles_v1.json` and refuses to run on any other bytes:

| File | SHA-256 |
|---|---|
| university.abac | `b4ecf2a1285f892153f6464e96b302b93027e90e12bc9522a59641d048671736` |
| workforce.abac | `d033ca2c8a4046abf6d04669b22bfc88dc1592ab1c1d340fda199261477a0bfe` |
| edocument.abac | `075e2a6709099ee935a60e7d8329c485e2bdaff605e08903725fbc60378a73fd` |
