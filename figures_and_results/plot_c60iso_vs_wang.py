# STC-MP2 cost vs C60ISO isomerization RMSE, from the M = 8 screen scans
# (c60iso_scan/, --std_only), overlaid on Fig. 11(a) of Wang et al. JCTC 2025, 21, 10910.
#
# Per isomer and screen tau the scan gives the deterministic times of each term and
# sigma_beta of each term; the draw rate of each term comes from the M = 6 production
# run of the same isomer (N ~ 1e9, so no small-N overhead). For a per-isomer target
# error sigma on E = K - 2J, split as sigma^2 = eps_K^2 + eps_J^2:
#   t = t_pre + t_det,K(tau_K) + (sum_b sigma_K)^2 / (eps_K^2 r_K)
#             + t_det,J(tau_J) + (2 sum_b sigma_J)^2 / (eps_J^2 r_J)
# with t_pre = localization + DF transform + Laplace dressing. tau_K, tau_J and the
# split are common to all isomers and minimize the mean time. Std pilot not counted.
# The isomerization RMSE is sqrt(2) sigma (independent, unbiased errors).
#
# Wang et al. curves are digitised by eye (+-15% time, +-20% error); their timings are
# 32 threads on 2x AMD EPYC 7763 (2.45 GHz), ours 8 cores of a Xeon Platinum 8352Y (2.2 GHz).
import glob
import numpy as np
import config
import libformat
import matplotlib as mpl
fs = 15
mpl.rc('font', size=fs)
mpl.rc('axes', titlesize=fs)
import matplotlib.pyplot as plt

HARTREE_KJ = 2625.4996
THEIR_CORES = 32
OUR_CORES = 8

wang_new_t = np.array([308, 641, 1026, 1410, 1744, 2051, 2308, 2564, 2872])
wang_new_e = np.array([5.48, 2.58, 1.69, 0.74, 0.424, 0.180, 0.0927, 0.0328, 0.0160])
dlpno_t = np.array([949, 1410, 4359, 13282])
dlpno_e = np.array([18.2, 3.87, 0.90, 0.94])


def read_scan(path):
    pre = 0.0
    sigma = {'K': {}, 'J': {}}
    summary = {}
    screen = None
    for line in open(path):
        w = line.split()
        if not w:
            continue
        if w[0] in ['time_DF_transform', 'time_laplace_transform']:
            pre += float(w[1])
        elif w[0] == 'beta':
            s = float(w[3])
            term = 'J' if w[4] == 'direct' else 'K'
            sigma[term][s] = sigma[term].get(s, 0.0) + float(w[-1])
        elif w[0] == 'screen_started':
            screen = float(w[1])
            summary[screen] = {}
        elif screen is not None and w[0].startswith('time_') and len(w) == 2:
            summary[screen][w[0]] = float(w[1])
    screens = np.array(sorted(summary))
    det_K = np.array([summary[s]['time_build_screen'] + summary[s]['time_table'] + summary[s]['time_sampler']
                      + summary[s]['time_exact'] for s in screens])
    det_J = np.array([summary[s]['time_direct_table'] + summary[s]['time_direct_exact'] for s in screens])
    S_K = np.array([sigma['K'][s] for s in screens])
    S_J = np.array([sigma['J'][s] for s in screens])
    return screens, pre, det_K, det_J, S_K, S_J


def read_pairs(path):
    return dict(l.split() for l in open(path) if len(l.split()) == 2)


def read_production(path):
    v = {}
    for line in open(path):
        w = line.split()
        if len(w) == 2:
            v[w[0]] = w[1]
    rate_K = float(v['production_nsamples_total']) / float(v['time_sample'])
    rate_J = float(v['direct_nsamples_total']) / float(v['time_direct_sample'])
    t_full = float(v['time_DF_transform']) + float(v['time_MP2_total'])
    return rate_K, rate_J, t_full


isomers = range(1, 11)
# optimized code (numba exact exchange block); localization is not counted
scan = [read_scan(f'c60iso_scan/c60_{i}_cc-pvtz_M8_stdonly_8threads_opt') for i in isomers]
prod = [read_production(f'log_stc_v2/c60_{i}_cc-pvtz_K3e-4_J1e-4_M8_8threads_opt') for i in isomers]
screens = scan[0][0]
# preparation (DF transform + dressing) from the production run, the same job as the measured
# point, so the curve and the point use consistent timings (scan jobs ran on other nodes)
pre = np.array([float(read_pairs(f'log_stc_v2/c60_{i}_cc-pvtz_K3e-4_J1e-4_M8_8threads_opt')['time_DF_transform'])
                + float(read_pairs(f'log_stc_v2/c60_{i}_cc-pvtz_K3e-4_J1e-4_M8_8threads_opt')['time_laplace_transform'])
                for i in isomers])
det_K = np.array([s[2] for s in scan])
det_J = np.array([s[3] for s in scan])
S_K = np.array([s[4] for s in scan])
S_J = np.array([s[5] for s in scan])
rate_K = np.array([p[0] for p in prod])
rate_J = np.array([p[1] for p in prod])
print('rate_K', rate_K.mean(), 'rate_J', rate_J.mean(), 'pre', pre.mean())

# a[k, s] / eps^2 is the sampling time of isomer k at screen s
a_K = S_K**2 / rate_K[:, None]
a_J = (2 * S_J)**2 / rate_J[:, None]
theta = np.linspace(0.02, np.pi / 2 - 0.02, 300)
sigmas = np.geomspace(3e-3, 3e-6, 120)
t_best = []
choice = []
for sigma in sigmas:
    eps_K = sigma * np.cos(theta)
    eps_J = sigma * np.sin(theta)
    # mean over isomers, for every (theta, tau)
    t_K = np.mean(det_K[:, None, :] + a_K[:, None, :] / eps_K[None, :, None]**2, axis=0)
    t_J = np.mean(det_J[:, None, :] + a_J[:, None, :] / eps_J[None, :, None]**2, axis=0)
    iK = np.argmin(t_K, axis=1)
    iJ = np.argmin(t_J, axis=1)
    t = t_K[np.arange(len(theta)), iK] + t_J[np.arange(len(theta)), iJ]
    j = np.argmin(t)
    t_best.append(pre.mean() + t[j])
    choice.append((screens[iK[j]], screens[iJ[j]], eps_K[j], eps_J[j]))
t_best = np.array(t_best)
rmse = np.sqrt(2) * sigmas * HARTREE_KJ

print(f'{"RMSE":>8s} {"sigma":>9s} {"t_wall":>9s} {"core_s":>9s} {"tau_K":>8s} {"tau_J":>8s} {"eps_K":>9s} {"eps_J":>9s}')
for target in [5.0, 3.0, 1.0, 0.7, 0.4, 0.2, 0.1, 0.05, 0.03, 0.016]:
    j = int(np.argmin(np.abs(rmse - target)))
    tK, tJ, eK, eJ = choice[j]
    print(f'{rmse[j]:8.3f} {sigmas[j]:9.2e} {t_best[j]:9.0f} {t_best[j] * OUR_CORES:9.0f} {tK:8.1e} {tJ:8.1e} {eK:9.2e} {eJ:9.2e}')

# measured production point: M = 8 with the fixed production settings, RMSE of the nine
# isomerization energies against LT-MP2
# stochastic error against exact LT-MP2 on the same M = 8 quadrature (differs from DF-MP2 by 0.002 mEh RMSE)
err = np.array([float(read_pairs(f'log_stc_v2/c60_{i}_cc-pvtz_K3e-4_J1e-4_M8_8threads_opt')['total_MP2_energy'])
                - float(read_pairs(f'ref_MP2/c60_{i}_cc-pvtz_chg0/ltmp2_fc_M8.txt')['E_mp2_lt']) for i in isomers])
t_meas = np.mean([p[2] for p in prod])
rmse_meas = np.sqrt(np.mean((err[1:] - err[0])**2)) * HARTREE_KJ
print(f'measured: RMSE {rmse_meas} kJ/mol at {t_meas:.0f} s')

# CPU time in core hours, RMSE in mEh, shown down to 0.05 mEh
KJ_MEH = 1e3 / HARTREE_KJ
e_min = 0.05
keep = rmse * KJ_MEH > 0.97 * e_min
style = dict(markeredgecolor='k', markeredgewidth=0.5, markersize=7, linewidth=1.8)
fig = plt.figure(figsize=(6.5, 5.2))
plt.plot(wang_new_t * THEIR_CORES / 3600, wang_new_e * KJ_MEH, 'o-', color='#2a37c8', label='Wang 2025', **style)
plt.plot(dlpno_t * THEIR_CORES / 3600, dlpno_e * KJ_MEH, '^-', color='#d62728', label='DLPNO-MP2 (ORCA)', **style)
plt.plot(t_best[keep] * OUR_CORES / 3600, rmse[keep] * KJ_MEH, '-', color=config.color_STC, linewidth=3,
         label='STC-MP2, optimal $\\tau$')
plt.plot([t_meas * OUR_CORES / 3600], [rmse_meas * KJ_MEH], '*', color=config.color_STC, markeredgecolor='k',
         markersize=16, label='STC-MP2, default $\\tau$')
plt.xscale('log')
plt.yscale('log')
plt.ylim(e_min, 10)
libformat.set_log_ticks(plt.gca().xaxis)
plt.xlabel('CPU time per isomer (core hours)')
plt.ylabel('Isomerization RMSE (m$E_h$)')
plt.title('C$_{60}$ isomerization, cc-pVTZ', fontsize=fs)
plt.legend(frameon=False, fontsize=12, loc='upper right')
plt.tight_layout()
plt.savefig('c60iso_vs_wang.png', dpi=200)
plt.savefig('c60iso_vs_wang.pdf')
plt.close()

# CPU time per isomer at given RMSE (mEh) on the STC curve and on the Wang 2025 curve
def cpu_h_at(e_meh, t, e):
    o = np.argsort(e)
    return 10**np.interp(np.log10(e_meh), np.log10(e[o] * KJ_MEH), np.log10(t[o]))


for e_meh in [2.0, 1.0, 0.26, 0.1, 0.076, 0.05]:
    stc = cpu_h_at(e_meh, t_best * OUR_CORES / 3600, rmse)
    wang = cpu_h_at(e_meh, wang_new_t * THEIR_CORES / 3600, wang_new_e)
    print(f'RMSE {e_meh:5.3f} mEh  STC {stc:6.2f} CPU-h  Wang {wang:6.2f} CPU-h  ratio {wang / stc:5.1f}')

# curve and production point for the combined benchmark figure (plot_benchmarks_vs_wang.py)
np.save('c60iso_curve.npy', dict(t_curve=t_best, e_curve=sigmas * np.sqrt(2), t_meas=t_meas, e_meas=rmse_meas / HARTREE_KJ,
                                 wang_t=wang_new_t, wang_e=wang_new_e, dlpno_t=dlpno_t, dlpno_e=dlpno_e), allow_pickle=True)
