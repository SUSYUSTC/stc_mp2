import numpy as np
import config
import libformat
import matplotlib as mpl
fs = 16
mpl.rc('font', size=fs)
mpl.rc('axes', titlesize=fs)
import matplotlib.pyplot as plt
legend_opts = dict(handlelength=1.5, handletextpad=0.5, columnspacing=1.2)

# production runs (collect_stc_v2.py) of the large molecules
names = open("./data_stc_v2").readline().split()
col = {n: i for i, n in enumerate(names)}
raw = [l.split() for l in open("./data_stc_v2").readlines()[1:] if l.split()[col['family']] == 'large']


def get(key):
    return np.array([float(r[col[key]]) for r in raw])


basis_label = {'cc-pvtz': 'TZ', 'cc-pvqz': 'QZ', 'aug-cc-pvtz': 'aug-TZ'}
name_label = {'c60_dimer': 'C$_{60}$ dimer'}
label = [f"{name_label.get(r[0], r[0])}/{basis_label[r[1]]}\n{r[col['nao']]} AOs" for r in raw]
order = np.argsort(get('nao'))

series = [(get('t_DFMP2'), config.color_exact, 'PySCF DF-MP2'),
          (get('t_DF') + get('t_laplace'), config.color_1, 'DF transform + dressing'),
          (get('t_J') + get('t_K'), config.color_STC, 'STC $J$+$K$')]

x = np.arange(len(raw))
width = 0.27

fig, ax = plt.subplots(1, 1, figsize=(11, 5))
for i, (y, color, lab) in enumerate(series):
    off = (i - 1) * width
    ax.bar(x + off, y[order], width, color=color, edgecolor='k', linewidth=0.8, label=lab, zorder=2)
    for xi, yi in zip(x + off, y[order]):
        ax.text(xi, yi * 1.12, f'{yi:.0f}', ha='center', va='bottom', fontsize=8)
ax.set_yscale('log')
ax.set_ylim(20, 1.2e6)
libformat.set_log_ticks(ax.yaxis)
ax.set_yticks([1e2, 1e3, 1e4, 1e5])
ax.set_xticks(x)
ax.set_xticklabels([label[i] for i in order], fontsize=12)
ax.set_ylabel('Wall time (s)')
ax.set_title('Benchmark on large molecules')
ax.legend(frameon=False, loc='upper left', ncols=3, fontsize=12, **legend_opts)

plt.tight_layout()
plt.savefig('large_v2.png', dpi=200)
plt.savefig('large_v2.pdf')
plt.close()
