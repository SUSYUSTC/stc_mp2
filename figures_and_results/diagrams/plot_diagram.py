import numpy as np
import matplotlib as mpl
mpl.rc('mathtext', fontset='cm')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from quimb import schematic


presets = {
    'bond': {'linewidth': 3},
    'phys': {'linewidth': 1.5},
    'center': {
        'color': '#75D2F0',
    },
    'A': {
        'color': (1.0, 0.4, 0.4),
    },
    'B': {
        'color': '#b8dbb3',
    },
    'C': {
        'color': '#fcb6a5',
    },
}

r = 0.42
text_kwargs = {'ha': 'center', 'va': 'center', 'fontsize': 22, 'color': 'k'}
index_kwargs = {'ha': 'center', 'va': 'center', 'fontsize': 22, 'color': 'k'}
cond_kwargs = {'ha': 'center', 'va': 'center', 'fontsize': 18, 'color': '#555555'}

l = 1.6
ly = 1.15            # vertical half-size: the panels are flattened to save height
BL, BR = (-l, -ly), (l, -ly)
TL, TR = (-l, ly), (l, ly)
sep = 0.13          # half-separation of a double bond


def limits(ax, pad_left=0.0, pad_right=0.0, pad_bottom=0.0, pad_top=0.0):
    ax.set_aspect('equal', adjustable='box')
    ax.relim(); ax.autoscale_view()
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    return (xmin - pad_left, xmax + pad_right, ymin - pad_bottom, ymax + pad_top)


def draw_J(ax):
    # J = sum_xy (sum_ia R_iax R_iay)(sum_jb R_jbx R_jby): the pairs (i,a) and (j,b)
    # are each shared by two tensors, so the diagram is a four-cycle with two double
    # bonds, which is why J factorizes.
    d = schematic.Drawing(presets=presets, ax=ax)
    d.line(BL, TL, preset='bond')                                      # x
    d.line(BR, TR, preset='bond')                                      # y
    for off in (-sep, sep):
        d.line((-l, -ly + off), (l, -ly + off), preset='bond')           # i and a
        d.line((-l, ly + off), (l, ly + off), preset='bond')             # j and b
    for p in [BL, BR, TL, TR]:
        d.circle(p, radius=r, preset='center')
        ax.text(*p, "$\\tilde{\\boldsymbol{R}}$", **text_kwargs)

    ax.text(-l - 0.3, 0, "$P$", **index_kwargs)
    ax.text(l + 0.3, 0, "$Q$", **index_kwargs)
    ax.text(0, -ly - sep - 0.3, "$i$", **index_kwargs)
    ax.text(0, -ly + sep + 0.3, "$a$", **index_kwargs)
    ax.text(0, ly + sep + 0.3, "$j$", **index_kwargs)
    ax.text(0, ly - sep - 0.3, "$b$", **index_kwargs)
    return limits(ax, 0.5, 0.5, 0.5, 0.5)


def draw_K(ax):
    # Every pair of the four tensors shares exactly one index: the complete graph.
    d = schematic.Drawing(presets=presets, ax=ax)
    for p, q in [(BL, TL), (BR, TR), (TL, TR), (BL, BR), (BL, TR), (TL, BR)]:
        d.line(p, q, preset='bond')
    for p in [BL, BR, TL, TR]:
        d.circle(p, radius=r, preset='center')
        ax.text(*p, "$\\tilde{\\boldsymbol{R}}$", **text_kwargs)

    ax.text(-l - 0.3, 0, "$P$", **index_kwargs)
    ax.text(l + 0.3, 0, "$Q$", **index_kwargs)
    ax.text(0, -ly - 0.3, "$a$", **index_kwargs)
    ax.text(0, ly + 0.3, "$b$", **index_kwargs)
    ax.text(0.55, 0.05, "$i$", **index_kwargs)
    ax.text(-0.55, 0.05, "$j$", **index_kwargs)
    return limits(ax, 0.5, 0.5, 0.45, 0.45)


def draw_guide_J(ax):
    # The lower-right tensor R_iaQ is split into an A and a B factor (dashed outline),
    # which opens the ring into the chain ia -> P -> jb -> Q.
    d = schematic.Drawing(presets=presets, ax=ax)
    s = 0.68
    A_R, C_R = (l, -ly), (l + s, -ly + s)

    d.line(BL, TL, preset='bond')          # P
    d.line(C_R, TR, preset='bond')         # Q
    for off in (-sep, sep):
        d.line((-l, -ly + off), (l, -ly + off), preset='bond')           # i and a
        d.line((-l, ly + off), (l, ly + off), preset='bond')             # j and b

    centre = (0.5 * (A_R[0] + C_R[0]), 0.5 * (A_R[1] + C_R[1]))
    span = np.hypot(A_R[0] - C_R[0], A_R[1] - C_R[1])
    ax.add_patch(Ellipse(centre, span + 2 * r + 0.24, 2 * r + 0.24, angle=45,
                         fill=False, linestyle=(0, (4, 3)), linewidth=1.8,
                         edgecolor='0.35', zorder=5))

    for p in [BL, TL, TR]:
        d.circle(p, radius=r, preset='center')
        ax.text(*p, "$|\\tilde{\\boldsymbol{R}}|$", **text_kwargs)
    d.circle(A_R, radius=r, preset='B')
    ax.text(*A_R, "$\\boldsymbol{A}$", **text_kwargs)
    d.circle(C_R, radius=r, preset='C')
    ax.text(*C_R, "$\\boldsymbol{B}$", **text_kwargs)

    ax.text(-l - 0.3, 0, "$P$", **index_kwargs)
    ax.text(l + 0.55, 0.45, "$Q$", **index_kwargs)
    ax.text(0, -ly - sep - 0.3, "$i$", **index_kwargs)
    ax.text(0, -ly + sep + 0.3, "$a$", **index_kwargs)
    ax.text(0, ly + sep + 0.3, "$j$", **index_kwargs)
    ax.text(0, ly - sep - 0.3, "$b$", **index_kwargs)

    ax.text(-l - 1.1, 0, "$p(P|ia)$", **cond_kwargs)
    ax.text(l + 1.35, 0.45, "$p(Q|jb)$", **cond_kwargs)
    ax.text(0, -ly - 0.85, "$p(ia)$", **cond_kwargs)
    ax.text(0, ly + 0.85, "$p(jb|P)$", **cond_kwargs)
    return limits(ax, 1.15, 1.15, 0.85, 0.85)


def draw_guide_K(ax):
    # The two upper tensors are each split into an A and a C factor (dashed outlines);
    # the occupied pair is enumerated exactly, which leaves a tree.
    d = schematic.Drawing(presets=presets, ax=ax)
    s = 0.68
    A_L, C_L = (-l, ly), (-l - s, ly - s)
    A_R, C_R = (l, ly), (l + s, ly - s)

    d.line(C_L, BL, preset='bond')         # x
    d.line(C_R, BR, preset='bond')         # y
    d.line(A_L, A_R, preset='bond')        # b
    d.line(BL, BR, preset='bond')          # a
    d.line(A_R, BL, preset='bond')         # i
    d.line(A_L, BR, preset='bond')         # j

    for (A, C), angle in [((A_L, C_L), 45), ((A_R, C_R), -45)]:
        centre = (0.5 * (A[0] + C[0]), 0.5 * (A[1] + C[1]))
        span = np.hypot(A[0] - C[0], A[1] - C[1])
        ax.add_patch(Ellipse(centre, span + 2 * r + 0.24, 2 * r + 0.24, angle=angle,
                             fill=False, linestyle=(0, (4, 3)), linewidth=1.8,
                             edgecolor='0.35', zorder=5))

    for p in [BL, BR]:
        d.circle(p, radius=r, preset='center')
        ax.text(*p, "$|\\tilde{\\boldsymbol{R}}|$", **text_kwargs)
    for p in [A_L, A_R]:
        d.circle(p, radius=r, preset='B')
        ax.text(*p, "$\\boldsymbol{A}$", **text_kwargs)
    for p in [C_L, C_R]:
        d.circle(p, radius=r, preset='C')
        ax.text(*p, "$\\boldsymbol{B}$", **text_kwargs)

    ax.text(-l - 0.55, -0.4, "$P$", **index_kwargs)
    ax.text(l + 0.55, -0.4, "$Q$", **index_kwargs)
    ax.text(0, -ly - 0.3, "$a$", **index_kwargs)
    ax.text(0, ly + 0.3, "$b$", **index_kwargs)
    ax.text(0.55, 0.05, "$i$", **index_kwargs)
    ax.text(-0.55, 0.05, "$j$", **index_kwargs)

    ax.text(-l - 1.35, -0.4, "$p(P|ia)$", **cond_kwargs)
    ax.text(l + 1.35, -0.4, "$p(Q|ja)$", **cond_kwargs)
    ax.text(0, -ly - 0.75, "$p(a|ij)$", **cond_kwargs)
    ax.text(0, ly + 0.75, "$p(b|ij)$", **cond_kwargs)
    ax.text(0, -0.75, "$p(ij)$", **cond_kwargs)
    return limits(ax, 1.15, 1.15, 0.85, 0.85)


def draw_factor(ax):
    # |R_ia^P| ~ A_ia B^P: the tensor with its two bonds, and the two factors that each
    # keep one of them.
    d = schematic.Drawing(presets=presets, ax=ax)
    R0, A0, B0 = (0.0, 0.0), (2.6, 0.0), (3.9, 0.0)
    d.line((R0[0] - 0.95, R0[1]), R0, preset='bond')          # ia
    d.line(R0, (R0[0] + 0.95, R0[1]), preset='bond')          # P
    d.line((A0[0] - 0.95, A0[1]), A0, preset='bond')          # ia
    d.line(B0, (B0[0] + 0.95, B0[1]), preset='bond')          # P
    d.circle(R0, radius=r, preset='center')
    ax.text(*R0, "$|\\tilde{\\boldsymbol{R}}|$", **text_kwargs)
    d.circle(A0, radius=r, preset='B')
    ax.text(*A0, "$\\boldsymbol{A}$", **text_kwargs)
    d.circle(B0, radius=r, preset='C')
    ax.text(*B0, "$\\boldsymbol{B}$", **text_kwargs)
    ax.text(R0[0] - 0.75, 0.32, "$ia$", **index_kwargs)
    ax.text(R0[0] + 0.75, 0.32, "$P$", **index_kwargs)
    ax.text(A0[0] - 0.75, 0.32, "$ia$", **index_kwargs)
    ax.text(B0[0] + 0.75, 0.32, "$P$", **index_kwargs)
    ax.text(1.3, 0.0, "$\\approx$", ha='center', va='center', fontsize=30)
    return limits(ax, 0.3, 0.3, 0.3, 0.3)


# ---------------------------------------------------------------- assemble
# J -> loop-broken J on top, K -> loop-broken K below; the factorization that the
# arrows stand for sits between the two arrows.
scale = 0.85            # inches per data unit
gap_v = -0.2            # inches between the two rows (they may touch: the middle column is empty there)
mid_w = 4.4             # inches of the middle column (arrows and factorization)
label_h = 0.0           # no row labels; the caption names the panels
scale_f = 0.7           # the factorization is drawn smaller

fig = plt.figure()
axes = [fig.add_axes([0, 0, 1, 1]) for _ in range(5)]
lims = [draw_J(axes[0]), draw_guide_J(axes[1]), draw_K(axes[2]), draw_guide_K(axes[3]), draw_factor(axes[4])]
w = [(x1 - x0) * scale for x0, x1, y0, y1 in lims]
h = [(y1 - y0) * scale for x0, x1, y0, y1 in lims]
w[4] *= scale_f / scale
h[4] *= scale_f / scale
col_l = max(w[0], w[2])
col_r = max(w[1], w[3])
row_t = max(h[0], h[1]) + label_h
row_b = max(h[2], h[3]) + label_h
total_w = col_l + mid_w + col_r
total_h = row_t + gap_v + row_b
fig.set_size_inches(total_w, total_h, forward=True)


def place(ax, lim, wi, hi, x_center, y_center):
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[2], lim[3])
    ax.set_position([(x_center - wi / 2) / total_w, (y_center - hi / 2) / total_h, wi / total_w, hi / total_h])
    ax.set_axis_off()


yc_t = total_h - label_h - (row_t - label_h) / 2
yc_b = (row_b - label_h) / 2
xc_l = col_l / 2
xc_r = col_l + mid_w + col_r / 2
place(axes[0], lims[0], w[0], h[0], xc_l, yc_t)
place(axes[1], lims[1], w[1], h[1], xc_r, yc_t)
place(axes[2], lims[2], w[2], h[2], xc_l, yc_b)
place(axes[3], lims[3], w[3], h[3], xc_r, yc_b)
place(axes[4], lims[4], w[4], h[4], col_l + mid_w / 2, total_h / 2)

for yc in [yc_t, yc_b]:
    fig.patches.append(mpl.patches.FancyArrowPatch(
        ((col_l + 0.25) / total_w, yc / total_h), ((col_l + mid_w - 0.25) / total_w, yc / total_h),
        transform=fig.transFigure, arrowstyle='-|>', mutation_scale=30, linewidth=2.5, color='0.3'))
fig.text((col_l + mid_w / 2) / total_w, (yc_t + 0.35) / total_h, 'loop breaking', fontsize=20,
         ha='center', va='bottom', color='0.3')
fig.text((col_l + mid_w / 2) / total_w, (yc_b + 0.35) / total_h, 'loop breaking', fontsize=20,
         ha='center', va='bottom', color='0.3')
fig.savefig("diagram.png", dpi=200, bbox_inches="tight", pad_inches=0.03)
fig.savefig("diagram.pdf", bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
