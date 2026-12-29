# ACONF20 (cc-pVTZ, aug-cc-pVTZ) and the Ni 2021 complexes a-e (cc-pVTZ, counterpoise)
# against Wang et al. JCTC 2025 (Fig. 9, SI Fig. S1, Fig. 6). Same cost model as
# plot_c60iso_vs_wang.py: per system the wide std-only scan gives the deterministic
# times and sum_beta sigma_beta of each term at every screen, the production run gives
# the draw rates; thresholds and the K/J error split are common to the set and
# minimize the mean time. ACONF20: RMSE of the 21 conformational energies = sqrt(2)
# sigma. a-e: monomers in the complex basis are exact DF-MP2, so the binding-energy
# RMSE = sigma, and (as in Wang et al.) only the complex timings are counted.
import json
import sys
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
wang = json.load(open('wang2025_digitized.json'))


def read_pairs(path):
    return dict(l.split() for l in open(path) if len(l.split()) == 2)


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


def curve(scan, prod, factor):
    # factor: RMSE / sigma (sqrt(2) for differences against one reference, 1 for a-e)
    screens = scan[0][0]
    # preparation (DF transform + dressing) from the production run, the same job as the
    # measured point: the scan jobs ran on other nodes, whose preparation times differ by ~10%
    pre = np.array([float(p['time_DF_transform']) + float(p['time_laplace_transform']) for p in prod])
    # the pilot variance estimation is not counted, consistent with time_MP2_total of the measured point
    det_K = np.array([s[2] for s in scan])
    det_J = np.array([s[3] for s in scan])
    S_K = np.array([s[4] for s in scan])
    S_J = np.array([s[5] for s in scan])
    rate_K = np.array([float(p['production_nsamples_total']) / float(p['time_sample']) for p in prod])
    rate_J = np.array([float(p['direct_nsamples_total']) / float(p['time_direct_sample']) for p in prod])
    a_K = S_K**2 / rate_K[:, None]
    a_J = (2 * S_J)**2 / rate_J[:, None]
    theta = np.linspace(0.02, np.pi / 2 - 0.02, 300)
    sigmas = np.geomspace(3e-3, 1e-6, 150)
    t_best, choice = [], []
    for sigma in sigmas:
        eps_K = sigma * np.cos(theta)
        eps_J = sigma * np.sin(theta)
        t_K = np.mean(det_K[:, None, :] + a_K[:, None, :] / eps_K[None, :, None]**2, axis=0)
        t_J = np.mean(det_J[:, None, :] + a_J[:, None, :] / eps_J[None, :, None]**2, axis=0)
        iK = np.argmin(t_K, axis=1)
        iJ = np.argmin(t_J, axis=1)
        t = t_K[np.arange(len(theta)), iK] + t_J[np.arange(len(theta)), iJ]
        j = np.argmin(t)
        t_best.append(pre.mean() + t[j])
        choice.append((screens[iK[j]], screens[iJ[j]], eps_K[j], eps_J[j]))
    return np.array(t_best), factor * sigmas, choice, pre.mean()


def at(e, t, e_curve):
    o = np.argsort(e_curve)
    return 10**np.interp(np.log10(e), np.log10(e_curve[o]), np.log10(t[o]))


results = {}
# ------------------------------------------------------------------ ACONF20
confs = ['00'] + [str(i) for i in range(21)]
for basis, key in [('cc-pvtz', 'fig9_aconf20_ccpvtz'), ('aug-cc-pvtz', 'figS1_aconf20_augccpvtz')]:
    prod = [read_pairs(f'aconf20/aconf20_{c}_{basis}_K3e-4_J1e-4_M6_8threads') for c in confs]
    prep = [read_pairs(f'aconf20/aconf20_{c}_{basis}_prepare') for c in confs]
    lt = [read_pairs(f'aconf20/aconf20_{c}_{basis}_ltmp2_M6_M8_32threads') for c in confs]
    scan = [read_scan(f'aconf20/aconf20_{c}_{basis}_M6_stdonly_8threads') for c in confs]
    E_stc = np.array([float(p['total_MP2_energy']) for p in prod])
    E_df = np.array([float(p['E_mp2_pyscf']) for p in prep])
    E_lt6 = np.array([float(p['E_mp2_lt_M6']) for p in lt])
    E_lt8 = np.array([float(p['E_mp2_lt_M8']) for p in lt])
    conf = lambda E: (E[1:] - E[0])
    rms = lambda x: np.sqrt(np.mean(x**2))
    err_df = conf(E_stc) - conf(E_df)
    err_lt = conf(E_stc) - conf(E_lt6)
    quad6 = conf(E_lt6) - conf(E_df)
    quad8 = conf(E_lt8) - conf(E_df)
    sig = np.sqrt(np.array([float(p['exchange_std'])**2 + (2 * float(p['direct_std']))**2 for p in prod]))
    t_stc = np.array([float(p['time_DF_transform']) + float(p['time_MP2_total']) for p in prod])
    t_loc = np.array([float(p['time_localization']) for p in prod])
    t_dfmp2 = np.array([float(p['time_dfmp2']) for p in prep])
    t_scf = np.array([float(p['time_scf']) for p in prep])
    t_curve, e_curve, choice, pre = curve(scan, prod, np.sqrt(2))
    print(f'=== ACONF20 {basis}: nao {prod[0]["nao"]}')
    print(f'  production: RMSE vs DF-MP2 {rms(err_df) * 1e3:.3f} mEh ({rms(err_df) * HARTREE_KJ:.3f} kJ/mol), '
          f'vs LT-MP2(M6) {rms(err_lt) * 1e3:.3f} mEh; expected sqrt(2) sigma {np.sqrt(2) * sig.mean() * 1e3:.3f} mEh')
    print(f'  max |err| {np.abs(err_df).max() * 1e3:.3f} mEh; quadrature RMSE M6 {rms(quad6) * 1e3:.4f} M8 {rms(quad8) * 1e3:.5f} mEh')
    print(f'  mean time: STC-MP2 {t_stc.mean():.1f} s (loc {t_loc.mean():.1f} not counted), prep part {pre:.1f} s, '
          f'DF-MP2 {t_dfmp2.mean():.1f} s, DF-HF {t_scf.mean():.1f} s  [8 cores]')
    w = wang[key]
    for name in ['numerical_new', 'dlpno']:
        wt = np.array([p[0] for p in w[name]]) * THEIR_CORES
        we = np.array([p[1] for p in w[name]])
        line = []
        for e_kj in [1.0, 0.5, 0.25, 0.1]:
            if we.min() <= e_kj <= we.max():
                ours = at(e_kj, t_curve * OUR_CORES, e_curve * HARTREE_KJ)
                theirs = at(e_kj, wt, we)
                line.append(f'{e_kj} kJ/mol: STC {ours:.0f} vs {theirs:.0f} core-s (x{theirs / ours:.2f})')
        print(f'  vs {name}: ' + '; '.join(line))
    print('  STC curve (kJ/mol, core-s):', [(round(e * HARTREE_KJ, 3), round(t * OUR_CORES))
                                             for e, t in zip(e_curve[::15], t_curve[::15])])
    # measured stochastic error: against exact LT-MP2 on the same quadrature
    results[basis] = dict(t_curve=t_curve, e_curve=e_curve, t_meas=t_stc.mean(), e_meas=rms(err_lt), key=key)
np.save('aconf20_curves.npy', results, allow_pickle=True)

# ------------------------------------------------------------------ complexes a-e
systems = ['a_UDPy', 'b_benZSM5', 'c_dendrimer', 'd_CycPep', 'e_AB3Pep']
prod = [read_pairs(f'ni2021/{s}_cc-pvtz_K3e-4_J1e-4_M6_8threads') for s in systems]
prep = [read_pairs(f'ni2021/{s}_cc-pvtz_prepare') for s in systems]
scan = [read_scan(f'ni2021/{s}_cc-pvtz_M6_stdonly_8threads') for s in systems]
lt = [read_pairs(f'ni2021/{s}_cc-pvtz_M6_M8_32threads') for s in systems]
# binding-energy error = error of the complex (monomers exact DF-MP2); stochastic part against exact LT-MP2
err_df = np.array([float(p['total_MP2_error']) for p in prod])
err = np.array([float(p['total_MP2_energy']) - float(q['E_mp2_lt_M6']) for p, q in zip(prod, lt)])
sig = np.array([np.hypot(float(p['exchange_std']), 2 * float(p['direct_std'])) for p in prod])
t_stc = np.array([float(p['time_DF_transform']) + float(p['time_MP2_total']) for p in prod])
t_dfmp2 = np.array([float(p['time_dfmp2']) for p in prep])
t_curve, e_curve, choice, pre = curve(scan, prod, 1.0)
print('=== complexes a-e, cc-pVTZ, counterpoise; monomers exact DF-MP2')
print(f'  production: binding RMSE vs LT-MP2 {np.sqrt(np.mean(err**2)) * 1e3:.3f} mEh, vs DF-MP2 {np.sqrt(np.mean(err_df**2)) * 1e3:.3f} mEh '
      f'({np.sqrt(np.mean(err**2)) * HARTREE_KJ:.3f} kJ/mol), sigma {sig.mean() * 1e3:.3f} mEh, z {np.round(err / sig, 2)}')
print(f'  mean complex time: STC-MP2 {t_stc.mean():.0f} s, prep part {pre:.0f} s, DF-MP2 {t_dfmp2.mean():.0f} s [8 cores]')
w = wang['fig6_systems_ae_ccpvtz']['numerical_new']
wt = np.array([p[0] for p in w]) * THEIR_CORES
we = np.array([p[1] for p in w])
for e_kj in [2.0, 1.0, 0.5, 0.25, 0.1]:
    ours = at(e_kj, t_curve * OUR_CORES, e_curve * HARTREE_KJ)
    theirs = at(e_kj, wt, we)
    print(f'  {e_kj} kJ/mol: STC {ours:.0f} vs Wang {theirs:.0f} core-s (x{theirs / ours:.2f})')
print('  STC curve (kJ/mol, core-s):', [(round(float(e * HARTREE_KJ), 3), round(float(t * OUR_CORES)))
                                         for e, t in zip(e_curve[::15], t_curve[::15])])
results['ni2021'] = dict(t_curve=t_curve, e_curve=e_curve, t_meas=t_stc.mean(), e_meas=np.sqrt(np.mean(err**2)),
                         key='fig6_systems_ae_ccpvtz')
np.save('benchmark_curves.npy', results, allow_pickle=True)
