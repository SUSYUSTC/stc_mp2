# Stochastic tensor contraction for MP2

Code, data and plotting scripts for *Stochastic Tensor Contraction for Efficient
MP2* (J. Sun and G. K.-L. Chan).

The $O(N^5)$ bottleneck of Laplace-transformed density-fitted MP2 is the
evaluation of the direct and exchange terms from the dressed three-index
tensor. This repository evaluates both terms by stochastic tensor contraction
(STC), combined with a hybrid deterministic--stochastic split and grouped
sampling of the auxiliary index, so that the step costs an $O(N^3)$
deterministic setup plus $O(N^2)$ sampling at a fixed absolute error, after the
$O(N^4)$ preparation of the input tensor (DF transform and Laplace dressing).

## Layout

    scf.py                        Hartree--Fock, cached to data_MP2/<label>/RHF.chk
    mp2.py                        PySCF DF-MP2 reference energies (optional)
    lt_mp2.py                     exact LT-MP2 reference on the same minimax grid
    laplace_mp2_exchange_stc.py   the STC-MP2 driver (direct and exchange terms)
    stc_repeat.py                 repeated sampling on fixed deterministic input
    libstc.py                     Laplace transform, screening, guides, estimators
    libquad.py                    minimax Laplace quadrature (Remez)
    stc_cc/                       the parts of the STC library this work uses
    data/                         Hackbusch minimax tables (see data/README.md)
    lattice/                      BN sheet and n-alkane geometries
    molecules/                    the large molecules (C3GC, valinomycin,
                                  vancomycin, C60 dimer)
    xyz/C60ISO/                   the ten C60 isomers of the GMTKN55 C60ISO set
    xyz/ACONF20/                  the 22 C20H42 conformers of ACONF20
    xyz/Ni2021/                   noncovalent complexes a-e, their monomers, and
                                  the counterpoise monomers (ghost atoms)
    figures_and_results/          paper data, logs and plotting scripts

`stc_cc/` is an extract of the STC library of the companion paper, containing
only what the MP2 code calls: the alias samplers (`sample`, `alias_numba`),
tensor helpers (`la`, `utils`), the PySCF interface (`utils_pyscf`) and the
orbital localizers (`orbopt`).

## Running

    pip install -r requirements.txt

Run the scripts from the repository root: `stc_cc` is imported as a local
package, and the cached SCF and reference files are written to `data_MP2/`
relative to the working directory.

    python scf.py lattice/BN_2x2.xyz cc-pvtz --save
    python mp2.py lattice/BN_2x2.xyz cc-pvtz --save          # DF-MP2 reference, optional
    python lt_mp2.py lattice/BN_2x2.xyz cc-pvtz -M 6 --save  # LT-MP2 reference, optional
    python laplace_mp2_exchange_stc.py lattice/BN_2x2.xyz cc-pvtz 3e-4 \
        -direct_error 1e-4 -direct_screen 0.005 -M 6 -screens 0.01 \
        --group_aux -std_tol 0.03 -stdp 1.4 --vir_oao -verbose 2

The third positional argument is the requested standard error of the exchange
term $K$ in Hartree, and `-direct_error` that of the direct contribution $-2J$.
`-screens` and `-direct_screen` are the thresholds $\tau$ of the
deterministic--stochastic split for $K$ and $J$, `--group_aux` samples the
auxiliary index in atom-sized groups, and `--vir_oao` spans the virtual space
with projected orthogonalized atomic orbitals. Frozen core is the default. If
the DF-MP2 reference file is absent the driver runs as usual and omits the
error lines.

The production calculations of the paper used the command above (requested
errors of 0.3 mEh for $K$ and 0.1 mEh for $-2J$, $\tau = 10^{-2}$ for $K$ and
$5\times10^{-3}$ for $J$, $M = 6$; $M = 8$ for the C60 isomers), on 8 CPU cores.
Diffuse basis sets on compact systems need the overlap cutoff of the SCF,
`python scf.py ... -lindep 1e-7`.

For counterpoise-corrected binding energies, the monomers in the basis of the
complex (`xyz/Ni2021/*_cp.xyz`, ghost atoms written as `GHOST-X`) are evaluated
on the quadrature grid of the complex, so that the quadrature errors cancel:

    python lt_mp2.py xyz/Ni2021/a_UDPy_A_cp.xyz cc-pvtz -M 6 -grid_from xyz/Ni2021/a_UDPy.xyz --save

## Figures

The scripts in `figures_and_results/` read the data and log files beside them
and write a `.png` and a `.pdf`:

    Fig. 1   diagrams/plot_diagram.py
    Fig. 2   main_plot_unbiasedness_v2.py      (data_repeat_v2/, ref_MP2/)
    Fig. 3   main_plot_threshold_v2.py         (log_sweep_BN_4x4_v2_stdonly_opt, log_crossover32_job*/)
    Fig. 4   main_plot_samples_rev.py          (data_stc_v2)
    Fig. 5   main_plot_scaling_v2.py           (data_stc_v2, data_scaling)
    Fig. 6   plot_c60iso_vs_wang.py, then analyze_benchmarks_vs_wang.py, then
             plot_benchmarks_vs_wang.py        (c60iso_scan/, log_stc_v2/, aconf20/, ni2021/, ref_MP2/)
    Fig. 7   main_plot_large_v2.py             (data_stc_v2)

`data_stc_v2` is assembled from the run logs (`log_stc_v2/`, `log_prepare/`,
`ref_MP2/`, `log_crossover32_job*/`) by `collect_stc_v2.py`; the comments in
that script describe how the timings were selected (median of repeated runs for
the small systems, reruns for jobs on a slow node, and the rescaling of the
exact exchange block of the earlier code version for the large systems).
`data_scaling` holds the DLPNO-MP2 timings and errors. The cost--accuracy
curves of Fig. 6 are built from the screening-threshold scans (`*_stdonly*`)
and the sampling rates and preparation times of the production runs.

The local MP2 and DLPNO-MP2 data of Wang et al., J. Chem. Theory Comput. 2025,
21, 10910 (Figs. 6, 9 and 11, and Fig. S1 of its Supporting Information) were
digitized from the published figures and are stored in
`wang2025_digitized.json`; copyright 2025 American Chemical Society.

## Data sources

- C60ISO: L. Goerigk et al., Phys. Chem. Chem. Phys. 19, 32184 (2017) (GMTKN55).
- ACONF20: S. Ehlert, S. Grimme, A. Hansen, J. Phys. Chem. A 126, 3521 (2022),
  CC BY 4.0 (`xyz/ACONF20/LICENSE_ACONFL`); conformer `00` is the reference.
- Complexes a-e: Z. Ni et al., J. Chem. Theory Comput. 17, 756 (2021),
  Supporting Information; split into monomers by connectivity.
- C3GC: R. Sedlak et al., J. Chem. Theory Comput. 9, 3364 (2013) (L7).
