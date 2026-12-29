import glob
import numpy as np
import config
import libformat
import matplotlib as mpl
fs = 16
mpl.rc('font', size=fs)
mpl.rc('axes', titlesize=fs)
import matplotlib.pyplot as plt
legend_opts = dict(handlelength=1.5, handletextpad=0.5, columnspacing=1.2)

# BN 4x4 / cc-pVTZ screening sweep with --std_only (run_screen_sweep_v2.sh): deterministic
# times are measured, the sampling time at each tau is modelled from sigma_beta as
#   t = (sum_beta sigma_beta)^2 / (eps^2 r)
# with the draw rate r of each term measured in the BN 4x4 production run.
eps = {'K': 3e-4, 'J': 1.5e-4}          # 0.3 mEh on K and on -2J
# optimized code (numba exact exchange block); draw rates from the three optimized
# production repeats of BN 4x4
log = 'log_sweep_BN_4x4_v2_stdonly_opt'
prods = sorted(glob.glob('log_crossover32_job[123]/BN_4x4_cc-pvtz_K3e-4_J1e-4_M6_8threads_rep1'))
ref = dict(l.split() for l in open('ref_MP2/BN_4x4_cc-pvtz_chg0/ltmp2_fc_M6.txt') if len(l.split()) == 2)


def read_pairs(path):
    return dict(l.split() for l in open(path) if len(l.split()) == 2)


vs = [read_pairs(p) for p in prods]
rate = {'K': np.median([float(v['production_nsamples_total']) / float(v['time_sample']) for v in vs]),
        'J': np.median([float(v['direct_nsamples_total']) / float(v['time_direct_sample']) for v in vs])}

sigma = {'K': {}, 'J': {}}
summary = {}
screen = None
for line in open(log):
    w = line.split()
    if not w:
        continue
    if w[0] == 'beta':
        s = float(w[3])
        term = 'J' if w[4] == 'direct' else 'K'
        sigma[term][s] = sigma[term].get(s, 0.0) + float(w[-1])
    elif w[0] == 'screen_started':
        screen = float(w[1])
        summary[screen] = {}
    elif screen is not None and len(w) == 2:
        summary[screen][w[0]] = float(w[1])
screens = np.array(sorted(summary))
g = lambda k: np.array([summary[s][k] for s in screens])
nvir = g('screen_nvir_per_occ_avg')
t_det = {'K': g('time_build_screen') + g('time_table') + g('time_sampler') + g('time_exact'),
         'J': g('time_direct_table') + g('time_direct_exact')}
t_stc = {t: np.array([sigma[t][s] for s in screens])**2 / (eps[t]**2 * rate[t]) for t in 'KJ'}
# deterministic truncation error, as a contribution to the MP2 energy (K - 2J)
err_det = {'K': np.abs(g('exchange_energy_screen') - float(ref['E_exchange_lt'])),
           'J': np.abs(2 * (g('direct_energy_screen') - float(ref['E_direct_lt'])))}
target = {'K': 3e-4, 'J': 3e-4}

ms = 9
lw = 1.2
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))


# colour tells the term, marker tells the channel; the domain in (a) is shared by J and K
color = {'K': config.color_STC, 'J': config.color_1}


def plot(x, y, color, marker, label):
    plt.plot(x, y, color=color, linewidth=lw, zorder=1)
    plt.scatter(x, y, s=ms**2, color=color, marker=marker, label=label, zorder=2,
                edgecolors='k', linewidths=0.6)


# ----------------------------------------- (a) size of the deterministic domain
plt.sca(axes[0])
plot(screens, nvir, config.color_exact, 'o', None)
plt.xscale('log')
plt.ylim(0, 1150)
plt.xlabel('Screening threshold $\\tau$')
plt.ylabel('Virtuals per occupied (rms)')
plt.title('Size of the deterministic domain')

# ---------------------------------------------------------------- (b) timing
plt.sca(axes[1])
for t in 'KJ':
    plot(screens, t_det[t], color[t], 'o', f'${t}$ deterministic')
    plot(screens, t_stc[t], color[t], '^', f'${t}$ STC')
    tot = t_det[t] + t_stc[t]
    i = np.argmin(tot)
    print(f'{t}: optimum tau {screens[i]:.0e} total {tot[i]:.1f} s, pure det {tot[0]:.0f} s ({tot[0]/tot[i]:.0f}x), '
          f'pure STC {tot[-1]:.0f} s ({tot[-1]/tot[i]:.0f}x); det/stc at opt {t_det[t][i]:.1f}/{t_stc[t][i]:.1f}')
    for s_, d_, st_ in zip(screens, t_det[t], t_stc[t]):
        print(f'   {s_:.0e} det {d_:9.2f} stc {st_:11.2f}')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Screening threshold $\\tau$')
plt.ylabel('Wall time (s)')
plt.title('Cost of each channel')

# ------------------------------------------------- (c) what the threshold discards
plt.sca(axes[2])
plot(screens, err_det['K'], color['K'], 'o', None)
plot(screens, err_det['J'], color['J'], 'o', None)
plt.axhline(3e-4, color='0.4', linestyle='--', linewidth=2, zorder=0)
for t in 'KJ':
    i = np.where(err_det[t] < target[t])[0]
    print(f'{t}: det truncation error at 1e-2 {np.interp(-2, np.log10(screens), err_det[t])*1e3:.1f} mEh; '
          f'reaches target below tau {screens[i].max() if len(i) else None}')
plt.text(2.2e-1, 4.5e-4, 'STC target error', fontsize=13, color='0.4', ha='right', va='bottom')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Screening threshold $\\tau$')
plt.ylabel('Energy error ($E_h$)')
plt.title('Deterministic truncation error')

for ax, lab in zip(axes, 'abc'):
    ax.text(-0.15, 1.02, f'({lab})', transform=ax.transAxes, fontsize=20, fontweight="bold",
            va='bottom', ha='left')
    libformat.set_log_ticks(ax.xaxis)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax.xaxis.set_major_formatter(mpl.ticker.LogFormatterMathtext())

handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, loc='upper center', ncols=4,
           bbox_to_anchor=(0.5, 1.005), **legend_opts)
plt.tight_layout(rect=(0, 0, 1, 0.90))
plt.savefig("threshold_v2.png", dpi=200)
plt.savefig("threshold_v2.pdf")
plt.close()
