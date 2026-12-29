# Cost-accuracy of STC-MP2 against Wang et al. JCTC 2025 for ACONF20 (cc-pVTZ, Fig. 9;
# aug-cc-pVTZ, SI Fig. S1) and the complexes a-e (cc-pVTZ, Fig. 6). Curves from
# analyze_benchmarks_vs_wang.py (benchmark_curves.npy); Wang et al. points digitised
# (wang2025_digitized.json). CPU time = cores x wall time: 32 threads for Wang et al.,
# 8 cores here. a-e: complex time only, as in Wang et al.
import json
import numpy as np
import config
import libformat
import matplotlib as mpl
fs = 15
mpl.rc('font', size=fs)
mpl.rc('axes', titlesize=fs)
import matplotlib.pyplot as plt

HARTREE_KJ = 2625.4996
KJ_MEH = 1e3 / HARTREE_KJ
THEIR_CORES = 32
OUR_CORES = 8
res = np.load('benchmark_curves.npy', allow_pickle=True).item()
wang = json.load(open('wang2025_digitized.json'))
# C60 isomers from plot_c60iso_vs_wang.py (Wang et al. Fig. 11, digitised by eye)
c60 = np.load('c60iso_curve.npy', allow_pickle=True).item()
res['c60iso'] = dict(t_curve=c60['t_curve'], e_curve=c60['e_curve'], t_meas=c60['t_meas'], e_meas=c60['e_meas'], key='c60iso')
wang['c60iso'] = {'numerical_new': [[t, e] for t, e in zip(c60['wang_t'], c60['wang_e'])],
                  'dlpno': [[t, e] for t, e in zip(c60['dlpno_t'], c60['dlpno_e'])]}
panels = [('cc-pvtz', 'C$_{20}$H$_{42}$ conformers, cc-pVTZ', 'Conformational energy RMSE (m$E_h$)'),
          ('aug-cc-pvtz', 'C$_{20}$H$_{42}$ conformers, aug-cc-pVTZ', 'Conformational energy RMSE (m$E_h$)'),
          ('c60iso', 'C$_{60}$ isomers, cc-pVTZ', 'Isomerization energy RMSE (m$E_h$)'),
          ('ni2021', 'Noncovalent complexes, cc-pVTZ', 'Binding energy RMSE (m$E_h$)')]
style = dict(markeredgecolor='k', markeredgewidth=0.5, markersize=7, linewidth=1.8)
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.ravel()
e_min = 1e-2
xticks = {'cc-pvtz': [0.05, 0.1, 0.2, 0.5, 1, 2], 'aug-cc-pvtz': [0.2, 0.5, 1, 2, 5],
          'c60iso': [0.5, 1, 2, 5, 10, 20, 50, 100], 'ni2021': [2, 5, 10, 20, 50]}
for ax, (k, title, ylabel) in zip(axes, panels):
    plt.sca(ax)
    r = res[k]
    w = wang[r['key']]
    for name, c, m, lab in [('numerical_new', '#2a37c8', 'o', 'Wang 2025'), ('dlpno', '#d62728', '^', 'DLPNO-MP2 (ORCA)')]:
        if name in w:
            t = np.array([p[0] for p in w[name]]) * THEIR_CORES / 3600
            e = np.array([p[1] for p in w[name]]) * KJ_MEH
            k2 = e >= e_min
            plt.plot(t[k2], e[k2], m + '-', color=c, label=lab, **style)
    keep = r['e_curve'] * 1e3 > e_min
    plt.plot(r['t_curve'][keep] * OUR_CORES / 3600, r['e_curve'][keep] * 1e3, '-', color=config.color_STC,
             linewidth=3, label='STC-MP2, optimal $\\tau$')
    plt.plot([r['t_meas'] * OUR_CORES / 3600], [r['e_meas'] * 1e3], '*', color=config.color_STC,
             markeredgecolor='k', markersize=16, label='STC-MP2, default $\\tau$')
    plt.xscale('log')
    plt.yscale('log')
    plt.ylim(e_min, 10)
    ticks = xticks[k]
    plt.xticks(ticks, [f'{t:g}' for t in ticks])
    plt.minorticks_off()
    plt.xlabel('CPU time per system (core hours)')
    plt.ylabel(ylabel)
    plt.title(title, fontsize=fs)
# panel (d) has no DLPNO curve, so its legend is built from all four entries explicitly
handles = [plt.Line2D([], [], color='#2a37c8', marker='o', label='Wang 2025', **style),
           plt.Line2D([], [], color='#d62728', marker='^', label='DLPNO-MP2 (ORCA)', **style),
           plt.Line2D([], [], color=config.color_STC, linewidth=3, label='STC-MP2, optimal $\\tau$'),
           plt.Line2D([], [], color=config.color_STC, marker='*', linestyle='', markeredgecolor='k', markersize=16,
                      label='STC-MP2, default $\\tau$')]
axes[3].legend(handles=handles, frameon=False, fontsize=12, loc='lower right')
for ax, lab in zip(axes, 'abcd'):
    ax.text(-0.15, 1.02, f'({lab})', transform=ax.transAxes, fontsize=20, fontweight='bold', va='bottom')
plt.tight_layout()
plt.savefig('benchmarks_vs_wang.png', dpi=200)
plt.savefig('benchmarks_vs_wang.pdf')
plt.close()
