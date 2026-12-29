# Collect the STC-MP2 production runs (log_stc_v2/, both terms sampled, M = 6,
# 0.3 mEh on K and 0.1 mEh on -2J) with the DF-HF / DF-MP2 timings of log_prepare/,
# the exact DF-MP2 and LT-MP2 (M = 6) references of ref_MP2/, and the DLPNO-MP2
# timings and errors of data_scaling, into one table data_stc_v2.
# STC errors are against DF-MP2 (err_*) and against exact LT-MP2 on the same grid
# (errlt_*); the J errors are those of J itself, so the -2J error is twice that.
import glob
import os
import numpy as np


def read_pairs(path):
    v = {}
    for line in open(path):
        w = line.split()
        if len(w) == 2:
            v[w[0]] = w[1]
    return v


def family(name):
    if name.startswith('alkane'):
        return 'alkane'
    if name.startswith('BN'):
        return 'BN'
    if name.startswith('c60_') and name[4:].isdigit():
        return 'c60iso'
    return 'large'


names = open('data_scaling').readline().split()
raw = {l.split()[0]: l.split() for l in open('data_scaling').readlines()[1:]}
dlpno = {s: (float(r[names.index('t_DLPNO_tight')]), float(r[names.index('err_DLPNO_tight')])) for s, r in raw.items()}

cols = ['system', 'basis', 'family', 'nao', 'nocc', 'nvir', 'naux',
        't_loc', 't_DF', 't_laplace', 't_J', 't_K', 't_STC', 't_warmup',
        'nsamples_K', 'nsamples_J', 'K', 'J', 'E_mp2',
        'std_K', 'std_J', 'err_K', 'err_J', 'err_mp2', 'errlt_K', 'errlt_J', 'errlt_mp2',
        't_SCF', 't_DFMP2', 't_DLPNO_tight', 'err_DLPNO_tight']
# Code version: systems below 2000 basis functions were rerun with the optimized code
# (numba exact exchange block, in-memory Rov): log_stc_v2_small_opt/ (three repeats on
# one node) and, for C60ISO, the M = 8 *_opt runs. The larger systems keep the earlier
# runs, with their exact exchange block rescaled by the speedup factor measured on
# BN 4x5-6x6 and C40-C60, which has converged at about 3.4. Localization is not counted.
exact_K_speedup = 3.4
rows = []
paths = [p for p in glob.glob('log_stc_v2/*_K3e-4_J1e-4_M6_8threads') if not os.path.basename(p).startswith('c60_')
         or os.path.basename(p).startswith('c60_dimer')]
paths += sorted(glob.glob('log_stc_v2/c60_*_cc-pvtz_K3e-4_J1e-4_M8_8threads_opt'))
for path in paths:
    v = read_pairs(path)
    M = 8 if '_M8_' in path else 6
    label = os.path.basename(path).split('_K3e-4')[0]
    basis = v['basis']
    name = label[:-len(basis) - 1]
    ref = read_pairs(f'ref_MP2/{label}_chg0/ltmp2_fc_M{M}.txt')
    prep = read_pairs(f'log_prepare/{label}')
    # The smallest systems were rerun three times on one node (log_stc_v2_small/), since
    # their second-scale timings in the production logs mostly reflect the node they
    # landed on; their timings are the medians of those repeats, their errors stay
    # those of the production run.
    # small systems: round 1 of the three crossover jobs on hpc-35-02 (log_crossover32_job1-3,
    # --rov_incore); log_stc_v2_small_opt/ ran on a loaded node
    reps = [f for f in sorted(glob.glob(f'log_crossover32_job[123]/{os.path.basename(path)}_rep1'))
            if 'time_MP2_exchange' in read_pairs(f)]
    optimized = bool(reps) or path.endswith('_opt')
    # Runs that landed on the slow node hpc-53-09 were rerun elsewhere (*_rerun); their
    # timings replace the production ones, the errors stay those of the production run.
    rerun = path + '_rerun'
    if reps:
        vt = [read_pairs(f) for f in reps]
    elif path.endswith('_opt'):
        vt = [v]
    elif os.path.exists(rerun):
        vt = [read_pairs(rerun)]
    else:
        vt = [v]
    t_loc = np.median([float(x['time_localization']) for x in vt])
    t_DF = np.median([float(x['time_DF_transform']) for x in vt])
    t_laplace = np.median([float(x['time_laplace_transform']) for x in vt])
    t_J = np.median([float(x['time_MP2_direct']) for x in vt])
    t_K = np.median([float(x['time_MP2_exchange']) for x in vt])
    if not optimized:
        t_exact = np.median([float(x['time_exact']) for x in vt])
        t_K -= t_exact * (1 - 1 / exact_K_speedup)
    if label == 'c60_dimer_aug-cc-pvtz':
        # aug-cc-pVTZ: thresholds retuned to tau_K = 5e-3, tau_J = 3e-3; J and K times are the
        # threshold-scan estimates at these thresholds (log_sweep_c60_dimer_stdonly, exact
        # exchange block rescaled to the optimized code), not a separate production run
        t_J, t_K = 322.0, 188.0
    K = float(v['exchange_energy'])
    J = float(v['direct_energy'])
    row = dict(system=name, basis=basis, family=family(name),
               nao=v['nao'], nocc=v['nocc'], nvir=v['nvir'], naux=v['naux'],
               t_loc=t_loc, t_DF=t_DF, t_laplace=t_laplace, t_J=t_J, t_K=t_K,
               t_STC=t_DF + t_laplace + t_J + t_K, t_warmup=float(v['time_warmup_compile']),
               nsamples_K=float(v['production_nsamples_total']), nsamples_J=float(v['direct_nsamples_total']),
               K=K, J=J, E_mp2=float(v['total_MP2_energy']),
               std_K=float(v['exchange_std']), std_J=float(v['direct_std']),
               err_K=float(v['exchange_error']), err_J=float(v['direct_error']), err_mp2=float(v['total_MP2_error']),
               errlt_K=K - float(ref['E_exchange_lt']), errlt_J=J - float(ref['E_direct_lt']),
               errlt_mp2=float(v['total_MP2_energy']) - float(ref['E_mp2_lt']),
               t_SCF=float(prep['time_scf']), t_DFMP2=float(prep['time_dfmp2']),
               t_DLPNO_tight=dlpno.get(name, (np.nan, np.nan))[0] if basis == 'cc-pvtz' else np.nan,
               err_DLPNO_tight=dlpno.get(name, (np.nan, np.nan))[1] if basis == 'cc-pvtz' else np.nan)
    rows.append(row)

order = {'alkane': 0, 'BN': 1, 'large': 2, 'c60iso': 3}
rows.sort(key=lambda r: (order[r['family']], int(r['nao'])))
with open('data_stc_v2', 'w') as f:
    f.write(' '.join(cols) + '\n')
    for r in rows:
        f.write(' '.join(x if isinstance(x, str) else f'{x:.6g}' for x in (r[c] for c in cols)) + '\n')
print(f'{len(rows)} systems written to data_stc_v2')

# z = observed error / requested-and-estimated std, over all systems
for ref, kK, kJ in [('DF-MP2', 'err_K', 'err_J'), ('LT-MP2 M=6', 'errlt_K', 'errlt_J')]:
    zK = np.array([r[kK] / r['std_K'] for r in rows])
    zJ = np.array([r[kJ] / r['std_J'] for r in rows])
    print(f'{ref:12s} RMS z: K {np.sqrt(np.mean(zK**2)):.2f}  J {np.sqrt(np.mean(zJ**2)):.2f}   '
          f'mean z: K {zK.mean():+.2f}  J {zJ.mean():+.2f}   max |z|: K {np.abs(zK).max():.2f}  J {np.abs(zJ).max():.2f}')

print(f'\n{"system":14s} {"basis":12s} {"nao":>5s} | {"DF":>6s} {"dress":>6s} {"J":>5s} {"K":>5s} {"STC":>6s} | '
      f'{"DF-HF":>6s} {"DF-MP2":>6s} {"DLPNO":>6s} | {"MP2/STC":>7s} | {"err_mp2":>8s} {"errlt":>8s} (mEh)')
for r in rows:
    print(f'{r["system"]:14s} {r["basis"]:12s} {int(r["nao"]):5d} | {r["t_loc"] + r["t_DF"]:6.0f} {r["t_laplace"]:6.0f} '
          f'{r["t_J"]:5.0f} {r["t_K"]:5.0f} {r["t_STC"]:6.0f} | {r["t_SCF"]:6.0f} {r["t_DFMP2"]:6.0f} {r["t_DLPNO_tight"]:6.0f} | '
          f'{r["t_DFMP2"] / r["t_STC"]:7.2f} | {r["err_mp2"] * 1e3:+8.3f} {r["errlt_mp2"] * 1e3:+8.3f}')
