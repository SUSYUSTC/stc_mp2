import numpy as np
import config
import libformat
import matplotlib as mpl
fs = 16
mpl.rc('font', size=fs)
mpl.rc('axes', titlesize=fs)
import matplotlib.pyplot as plt
legend_opts = dict(handlelength=1.5, handletextpad=0.5, columnspacing=1.2)

# production runs (collect_stc_v2.py): both terms sampled, 0.3 mEh on K and 0.1 mEh on -2J
names = open("./data_stc_v2").readline().split()
col = {n: i for i, n in enumerate(names)}
raw = [l.split() for l in open("./data_stc_v2").readlines()[1:]]
family = np.array([r[col['family']] for r in raw])


def get(key):
    return np.array([float(r[col[key]]) for r in raw])


nbf = get('nao')
target = np.sqrt(0.3**2 + 0.1**2)          # requested total standard error, mEh
mk = {'BN': 's', 'alkane': '^'}
fam_label = {'BN': '2D BN sheet', 'alkane': 'linear alkane'}

t_prep = get('t_DF') + get('t_laplace')
t_stc = get('t_J') + get('t_K')
t_total = get('t_STC')
color_total = '#8e5aa8'

ms = 7
lw = 1.2
fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))


def plot(x, y, color, marker, label=None, connect=True):
    o = np.argsort(x)
    x, y = x[o], y[o]
    good = np.isfinite(y)
    if connect:
        plt.plot(x[good], y[good], 'k', linewidth=lw, zorder=1)
    plt.scatter(x[good], y[good], s=ms**2, color=color, marker=marker, label=label,
                zorder=2, edgecolors='k', linewidths=0.6)


def powerfit(x, y):
    good = np.isfinite(y)
    big = good & (x > 2000)
    return np.polyfit(np.log10(x[big]), np.log10(y[big]), 1)[0]


# ---------------------------------------------------- (a) BN sheets: sets the colours
plt.sca(axes[0])
s = family == 'BN'
series = [
    (get('t_SCF')[s], config.color_2, 'PySCF DF-HF'),
    (get('t_DFMP2')[s], config.color_exact, 'PySCF DF-MP2'),
    (t_prep[s], config.color_1, 'DF transform + dressing'),
    (t_stc[s], config.color_STC, 'STC $J$+$K$'),
    (get('t_DLPNO_tight')[s], config.color_DLPNO, 'ORCA DLPNO-MP2'),
]
for y, color, label in series:
    plot(nbf[s], y, color, 's', label)
    print(f'{label:24s} N^{powerfit(nbf[s], y):.2f}')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Number of basis functions')
plt.ylabel('Wall time (s)')
plt.title('Timing of 2D BN sheets')
plt.legend(frameon=False, loc='upper left', fontsize=11.5, **legend_opts)

# ---------------------------------------------------- (b) timing: complete STC-MP2 vs DLPNO
plt.sca(axes[1])
for fam in ['BN', 'alkane']:
    s = family == fam
    plot(nbf[s], get('t_DLPNO_tight')[s], config.color_DLPNO, mk[fam])
    # plot(nbf[s], t_stc[s], config.color_STC, mk[fam])
    plot(nbf[s], t_total[s], color_total, mk[fam])
    print(f'STC total {fam:8s} N^{powerfit(nbf[s], t_total[s]):.2f}')
    print(f'STC J+K {fam:8s} N^{powerfit(nbf[s], t_stc[s]):.2f}   DLPNO N^{powerfit(nbf[s], get("t_DLPNO_tight")[s]):.2f}')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Number of basis functions')
plt.ylabel('Wall time (s)')
plt.title('Timing versus system type')

# ---------------------------------------------------- (c) error: observed STC vs DLPNO
plt.sca(axes[2])
for fam in ['BN', 'alkane']:
    s = family == fam
    plot(nbf[s], np.abs(get('err_DLPNO_tight')[s]) * 1000, config.color_DLPNO, mk[fam])
    # observed errors only illustrate that they fall within the requested sigma
    o = np.argsort(nbf[s])
    plt.scatter(nbf[s][o], np.abs(get('err_mp2')[s][o]) * 1000, s=(0.75 * ms)**2, facecolors='none',
                edgecolors=config.color_STC, marker=mk[fam], linewidths=1.0, zorder=1)
plt.axhline(target, color=config.color_STC, linewidth=2.5, zorder=0)
plt.xscale('log')
plt.yscale('log')
plt.ylim(3e-3, 3e2)
plt.xlabel('Number of basis functions')
plt.ylabel('Energy error (m$E_h$)')
plt.title('Accuracy versus system type')

for ax in axes:
    libformat.set_log_ticks(ax.xaxis)
    ax.set_xticks([200, 500, 1000, 2000, 5000])

# in (b, c) only the marker shape needs explaining; the colours are set in (a)
handles = [plt.Line2D([], [], color='0.75', marker=mk[f], linestyle='',
                      markeredgecolor='k', markeredgewidth=0.6, markersize=ms, label=fam_label[f])
           for f in ['BN', 'alkane']]
handles_b = [plt.Line2D([], [], color=c, linewidth=lw, label=l) for c, l in
             [(color_total, 'STC-MP2 total'), (config.color_DLPNO, 'ORCA DLPNO-MP2')]]
axes[1].legend(handles=handles_b + handles, frameon=False, loc='upper left', fontsize=14, **legend_opts)
handle_target = plt.Line2D([], [], color=config.color_STC, linewidth=2.5, label='STC requested $\\sigma$')
handle_obs = plt.Line2D([], [], color=config.color_STC, marker='o', markerfacecolor='none', linestyle='',
                        markersize=0.75 * ms, label='STC observed')
axes[2].legend(handles=handles + [handle_target, handle_obs], frameon=False, loc='upper left', fontsize=13, **legend_opts)

for ax, lab in zip(axes, 'abc'):
    ax.text(-0.15, 1.02, f'({lab})', transform=ax.transAxes, fontsize=20, fontweight="bold",
            va='bottom', ha='left')

plt.tight_layout()
plt.savefig("scaling_v2.png", dpi=200)
plt.savefig("scaling_v2.pdf")
plt.close()
