import numpy as np
import config
import libformat
import matplotlib as mpl
fs = 16
mpl.rc('font', size=fs)
mpl.rc('axes', titlesize=fs)
import matplotlib.pyplot as plt
legend_opts = dict(handlelength=1.5, handletextpad=0.5, columnspacing=1.2)

# production runs (collect_stc_v2.py): 0.3 mEh on K, 0.1 mEh on -2J
names = open("./data_stc_v2").readline().split()
col = {n: i for i, n in enumerate(names)}
raw = [l.split() for l in open("./data_stc_v2").readlines()[1:]]
family = np.array([r[col['family']] for r in raw])


def get(key):
    return np.array([float(r[col[key]]) for r in raw])


nbf = get('nao')
mk = {'BN': 's', 'alkane': '^'}
fam_label = {'BN': 'BN', 'alkane': 'alkane'}
color = {'BN': config.color_STC, 'alkane': config.color_1}
term_label = {'nsamples_K': '$K$', 'nsamples_J': '$J$'}

ms = 9
fig, ax = plt.subplots(1, 1, figsize=(6.4, 5.0))


def plot(x, y, c, marker, filled, label=None):
    o = np.argsort(x)
    x, y = x[o], y[o]
    plt.plot(x, y, 'k' if filled else '0.5', linewidth=1.2, zorder=1)
    plt.scatter(x, y, s=ms**2, color=c if filled else 'white', marker=marker, label=label, zorder=2,
                edgecolors='k' if filled else c, linewidths=0.6 if filled else 1.8)


def powerfit(x, y, xfit):
    a, b = np.polyfit(np.log10(x), np.log10(y), 1)
    return a, 10**(a * np.log10(xfit) + b)


plt.sca(ax)
for key, filled in [('nsamples_K', True), ('nsamples_J', False)]:
    nsamples = get(key)
    for fam in ['BN', 'alkane']:
        s = family == fam
        # fit the asymptotic regime only (the smallest systems are pre-asymptotic)
        big = s & (nbf > 2000)
        xall = np.sort(nbf[s])
        a, yfit = powerfit(nbf[big], nsamples[big], xall)
        plot(nbf[s], nsamples[s], color[fam], mk[fam], filled,
             f'{term_label[key]}, {fam_label[fam]}: $N^{{{a:.2f}}}$')
        plt.plot(xall, yfit, '--', color=color[fam], linewidth=2, zorder=0)
        print(f'{key} {fam:8s} N^{a:.2f}')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Number of basis functions')
plt.ylabel('$N_\\text{sample}$')
plt.title('Samples at fixed absolute error')
plt.legend(frameon=False, loc='upper left', fontsize=12, **legend_opts)

libformat.set_log_ticks(ax.xaxis)
ax.set_xticks([200, 500, 1000, 2000, 5000])

plt.tight_layout()
plt.savefig("samples_rev.png", dpi=200)
plt.savefig("samples_rev.pdf")
plt.close()
