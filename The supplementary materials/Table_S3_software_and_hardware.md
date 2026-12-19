# Table S3: software and hardware

<table>
<thead>
<tr>
<th align="left"><strong>Item</strong></th>
<th align="center"><strong>Value</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td>Machine (all main runs)</td>
<td>Intel Core i7-13700H (14 cores, 20 threads), 32 GB RAM (MemTotal 32,532,080 kB), CachyOS Linux, Linux kernel 7.3.1</td>
</tr>
<tr>
<td>Engine (QSC, S0, M0, ablation)</td>
<td>Python 3.12.14; numpy 2.2.6, scipy 1.15.3, networkx 3.4.2, pandas 2.2.3, matplotlib 3.10.0 (figures)</td>
</tr>
<tr>
<td>Execution</td>
<td>One process per run, single-threaded BLAS and OpenMP (OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = 1; the external baselines also set MKL_NUM_THREADS = 1), PYTHONHASHSEED = 0; independent runs in parallel processes</td>
</tr>
<tr>
<td>K-LOG reimplementation</td>
<td>Same environment as the engine; own NumPy K-modes (no kmodes package)</td>
</tr>
<tr>
<td>You-style classifiers</td>
<td>Same environment; scikit-learn 1.6.1, networkx 3.4.2 (Louvain), numpy 2.2.6, scipy 1.15.3</td>
</tr>
<tr>
<td>Yin adaptation (main run)</td>
<td>Python 3.12.14; torch 2.5.1+cpu, torch-geometric 2.6.1, pyg-lib 0.4.0+pt25cpu, scikit-learn 1.6.1, numpy 2.2.6, scipy 1.15.3, networkx 3.4.2 (the versions recorded in the design-v3 lock); CPU only, one thread per worker, 20 workers</td>
</tr>
<tr>
<td>Yin fidelity check</td>
<td>torch 2.5.1+cpu, torch-geometric 2.6.1, pyg-lib 0.4.0+pt25cpu, scikit-learn 1.6.1, numpy 2.2.6, pandas 2.2.3, category_encoders 2.11.2; 4 torch threads per run, 5 runs in parallel</td>
</tr>
<tr>
<td>Weight-sensitivity grid</td>
<td>Of the 5,832 grid runs, 1,655 ran on the main machine and 4,177 on a separate server with 24 parallel workers (its CPU and memory were not recorded); a run repeated on both machines gave the same metrics, review order and decisions</td>
</tr>
<tr>
<td>Code and data</td>
<td>Repository Hi3PHan/incremental-abac-qsc, release v1.0.0, archived at Zenodo (<a href="https://doi.org/10.5281/zenodo.25395122">https://doi.org/10.5281/zenodo.25395122</a>)</td>
</tr>
</tbody>
</table>

The engine is single-threaded; wall times in Section 6.6 were measured on the machine above. Library versions are those of the project environment and of the lock files of the Yin adaptation and its fidelity check.
