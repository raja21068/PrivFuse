"""Figures 1-8 of the revised manuscript, drawn at final print size (174 mm / 84 mm). Run from 02_Code/.
Usage: python scripts/r1_figures.py [1] ... [8]   -> 04_Outputs/figures/r1_fig{1,2,3}.pdf (vector) and .png (600 dpi)
Fig. 1 data: Fed-ISIC2019 training images (same draw as kbs_fig1_samples.py), cached t-SNE embeddings (kbs_fig_motivation.py),
results/v7/analysis/shift_structure*.csv. Figs. 2-3 are schematics; Fig. 3 positions are computed from the stated weights."""
import io
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch
from PIL import Image

mpl.rcParams.update({'pdf.fonttype': 42, 'font.family': 'sans-serif', 'font.sans-serif': ['Arial'], 'font.size': 7,
                     'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6, 'axes.linewidth': .5,
                     'xtick.major.width': .5, 'ytick.major.width': .5, 'legend.frameon': False,
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
                     'mathtext.bf': 'Arial:bold', 'mathtext.sf': 'Arial', 'mathtext.cal': 'Arial:italic'})
MM = 1 / 25.4
FIG, RES = Path('../04_Outputs/figures'), Path('../04_Outputs/results')
BLUE, ORANGE, PURPLE, GREY = '#0072B2', '#D55E00', '#CC79A7', '#666666'
WONG = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#000000', '#D55E00', '#F0E442']


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf', dpi=600); fig.savefig(FIG / f'{name}.png', dpi=600); plt.close(fig)
    print('saved', name)


# ------------------------------------------------------------------ Figure 1
def fig1():
    W, H = 174, 84
    fig = plt.figure(figsize=(W * MM, H * MM))
    box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    lab = lambda x, s: fig.text(x / W, (H - 1) / H, s, fontsize=8, fontweight='bold', va='top')
    head = lambda x, s: fig.text(x / W, (H - 1.2) / H, s, fontsize=7, va='top')
    lab(0, 'a'); head(4, 'Same lesion types, three centers')
    df = pd.read_parquet('data/fed-isic2019/data/train-00000-of-00001.parquet')
    rng = np.random.default_rng(7)
    s = 18.8
    for i, (c, cn) in enumerate([(0, 'Center A'), (2, 'Center C'), (3, 'Center D')]):
        for j, (k, kn) in enumerate([(0, 'Melanoma'), (1, 'Nevus'), (4, 'Benign\nkeratosis')]):
            sub = df[(df.center == c) & (df.label == k)]
            im = Image.open(io.BytesIO(sub.iloc[int(rng.integers(len(sub)))]['image']['bytes'])).convert('RGB')
            w, h = im.size; q = min(w, h)
            im = im.crop(((w - q) // 2, (h - q) // 2, (w + q) // 2, (h + q) // 2))
            if q > 420:
                im = im.resize((420, 420), Image.LANCZOS)
            print(f'panel a {cn} {kn!r}: {im.size[0] / (s * MM):.0f} dpi')
            ax = box(4 + j * (s + 1), 53 - i * (s + 1), s, s); ax.imshow(im); ax.axis('off')
            if i == 0:
                fig.text((4 + j * (s + 1) + s / 2) / W, 72.6 / H, kn, ha='center', va='bottom', fontsize=6)
            if j == 0:
                fig.text(2.9 / W, (53 - i * (s + 1) + s / 2) / H, cn, rotation=90, ha='center', va='center', fontsize=6)
    lab(65, 'b'); head(69, 'Frozen image features (t-SNE)')
    p = 30.5
    names = {'fedisic': [f'{x}' for x in 'ABCDEF'], 'camelyon': [f'{x}' for x in range(1, 6)]}
    cls = {'fedisic': ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC'], 'camelyon': ['Normal', 'Tumor']}
    for r, (ds, title) in enumerate((('fedisic', 'Fed-ISIC2019'), ('camelyon', 'Camelyon17'))):
        z = np.load(RES / f'kbs/tsne_cache/{ds}_biomedclip_4000_0.npz')
        e, cen = z['emb'], np.searchsorted(np.unique(z['center']), z['center'])
        y0 = 43.5 if r == 0 else 5.5
        fig.text(67.2 / W, (y0 + p / 2) / H, title, rotation=90, ha='center', va='center', fontsize=6)
        for q, (l, nm, hd) in enumerate(((cen, names[ds], 'Colored by center'), (z['y'], cls[ds], 'Colored by class'))):
            ax = box(69 + q * (p + 2), y0, p, p)
            for k in np.random.default_rng(0).permutation(len(nm)):
                m = l == k
                ax.scatter(e[m, 0], e[m, 1], s=1.1, color=WONG[k], lw=0, rasterized=True)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(hd, fontsize=6, pad=2)
            hs = [plt.Line2D([], [], ls='', marker='o', ms=2.6, color=WONG[k], mew=0) for k in range(len(nm))]
            ax.legend(hs, nm, loc='upper center', bbox_to_anchor=(.5, .01), ncol=4 if len(nm) == 8 else 3 if len(nm) == 6 else len(nm),
                      fontsize=5.5, handletextpad=-.2, columnspacing=.35, borderpad=.1, labelspacing=.15)
    lab(138, 'c'); head(142, 'Site shift relative to\nclass separation')
    ax = box(143, 10, 30, 63.5)   # one horizontal row per dataset; name and median are written above the dots
    S = pd.concat([pd.read_csv(RES / 'v7/analysis/shift_structure.csv'), pd.read_csv(RES / 'v7/analysis/shift_structure_tcga.csv')])
    S['ratio'] = S.shift_energy / S.class_separation
    ax.set_xscale('log'); ax.set_xlim(.125, 4); ax.set_ylim(2.42, -.62)
    ax.axvline(1, color='0.45', lw=.6, ls=(0, (3, 2)), zorder=0)
    for i, d in enumerate(('Camelyon17', 'TCGA-CRC-DX', 'Fed-ISIC2019')):
        v = np.sort(S[S.dataset == d].ratio.values); m = np.median(v)
        off = np.zeros(len(v))                                  # stack neighbours that would overlap
        for k in range(len(v)):
            for o in (0, .09, -.09, .18, -.18):
                if all(abs(np.log(v[k] / v[j])) > .17 or abs(o - off[j]) > .085 for j in range(k)):
                    off[k] = o; break
            else:
                raise ValueError('dots overlap')
        ax.plot([m, m], [i - .25, i + .25], color='k', lw=1.4, solid_capstyle='butt', zorder=1)
        ax.scatter(v, i + off, s=11, color=BLUE, lw=.4, edgecolor='w', zorder=2)
        ax.text(.13, i - .43, f'{d} ({len(v)})', fontsize=6, va='center', bbox=dict(fc='w', ec='none', pad=.5))
        ax.text(3.95, i - .43, f'{m:.2f}', fontsize=6, va='center', ha='right', fontweight='bold')
        print('panel c', d, len(v), 'median %.3f' % m)
    ax.set_xticks([.2, .5, 1, 2]); ax.set_xticklabels(['0.2', '0.5', '1', '2']); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_yticks([]); ax.set_xlabel('Shift / separation (ratio)', labelpad=2); ax.spines[['top', 'right', 'left']].set_visible(False)
    save(fig, 'r1_fig1')


# ------------------------------------------------------------------ Figure 2
def canvas(W, H):
    fig = plt.figure(figsize=(W * MM, H * MM)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    return fig, ax


def rbox(ax, x, y, w, h, fc='white', ec='#555555', lw=.6, r=1.2, z=2, ls='-'):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f'round,pad={r}', fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))


def arrow(ax, *pts, lw=.8, color='#333333', z=3):
    if len(pts) > 2:
        ax.plot(*zip(*pts[:-1]), color=color, lw=lw, zorder=z, solid_joinstyle='miter')
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>,head_width=1.5,head_length=2.6', mutation_scale=1.0,
                                 lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=z))


def mark(ax, x, y, kind, s=20, z=6):
    m, c = {'local': ('o', BLUE), 'peer': ('s', ORANGE), 'fused': ('D', PURPLE)}[kind]
    ax.scatter([x], [y], marker=m, s=s, color=c, ec='k', lw=.5, zorder=z)


def fig2():
    W, H = 174, 88
    fig, ax = canvas(W, H)
    T = lambda x, y, s, **k: ax.text(x, y, s, **{**dict(ha='center', va='center', fontsize=6.5, zorder=7, linespacing=1.25), **k})
    img = lambda f, x, y, s: ax.imshow(plt.imread(FIG / 'thumbs' / f), extent=(x, x + s, y, y + s), zorder=4, interpolation='lanczos')
    rbox(ax, .3, 57, 113, 30.5, fc='#F3F3F3', ec='none', z=0)
    rbox(ax, 118, 57, 55.7, 30.5, fc='#F3F3F3', ec='none', z=0)
    rbox(ax, .3, 6.5, 173.4, 45.5, fc='#EAF3F9', ec='none', z=0)
    T(3, 84.3, 'Each peer institution', ha='left', fontweight='bold', fontsize=7)
    T(120.5, 84.3, 'Server', ha='left', fontweight='bold', fontsize=7)
    T(3, 48.8, 'Target institution', ha='left', fontweight='bold', fontsize=7)
    # peers
    for f, dx in (('peer3.png', 3), ('peer2.png', 1.5), ('peer1.png', 0)):
        img(f, 4 + dx, 65 + dx * .8, 11)
    T(11, 61.5, 'Labeled images')
    y = 71; h = 13
    for x, w, s in ((24, 17, 'Frozen\nencoder'), (47, 26, 'Class sums and\ncounts of features'), (79, 27, 'Add Gaussian noise\n($\\varepsilon$, $\\delta$)-DP')):
        rbox(ax, x, y - h / 2, w, h); T(x + w / 2, y, s)
    arrow(ax, (18.6, y), (24, y)); arrow(ax, (41, y), (47, y)); arrow(ax, (73, y), (79, y))
    # server
    rbox(ax, 122, y - h / 2, 21, h); T(132.5, y, 'Sum of all\npeer packets')
    rbox(ax, 149, y - h / 2, 21.5, h); T(159.8, y + 2.6, 'Private peer\nprototypes'); mark(ax, 155.6, y - 3.7, 'peer'); T(161.5, y - 3.8, '$\\tilde{p}_k$')
    arrow(ax, (106, y), (122, y)); arrow(ax, (143, y), (149, y))
    ax.plot([115.7, 115.7], [58, 87], color='#333333', lw=.7, ls=(0, (3, 2)), zorder=1)
    T(92.5, 61.5, 'Only this noisy packet leaves, once')
    # target
    img('target.png', 4, 27.5, 11); T(9.5, 23.5, 'Few labeled\nimages', va='top')
    y2 = 33
    rbox(ax, 19.5, y2 - h / 2, 15, h); T(27, y2, 'Frozen\nencoder')
    rbox(ax, 39, y2 - h / 2, 21, h); T(49.5, y2 + 2.6, 'Local prototypes,\ncovariance', fontsize=6.2); mark(ax, 44.5, y2 - 3.7, 'local'); T(51.5, y2 - 3.8, '$m_k$,  $\\hat{\\Sigma}$')
    arrow(ax, (15, y2), (19.5, y2)); arrow(ax, (34.5, y2), (39, y2))
    # step 1
    rbox(ax, 64.5, 13, 27, 34); T(78, 43.6, '1  Check and align', fontweight='bold')
    T(78, 36.2, 'Use class $k$ only if its\nnoisy count is reliable')
    ax.plot([67.5, 88.5], [31.4, 31.4], color='#BBBBBB', lw=.5, zorder=3)
    T(78, 23.3, 'Optional offset\ncorrection (OC):\nremove the shift\nshared by all classes')
    # step 2
    rbox(ax, 96, 9, 50, 38); T(121, 43.6, '2  Shift-aware fusion', fontweight='bold')
    rbox(ax, 97.5, 20.3, 47, 10, fc='#F8E9F1', ec=PURPLE, lw=.8, z=3)
    for yy, nm, tx, off in ((35.6, 'Gap-based scalar', 'one weight, shift from\nthe gap of that class', 0),
                            (25.3, 'EB-Shrink (default)', 'one weight, shift pooled\nover all classes', 0),
                            (15, 'PrivFuse', 'one weight per direction\nof the covariance', 1)):
        a, b = np.array([101, yy + 2.3]), np.array([111, yy - 2.3])
        ax.plot(*zip(a, b), color=GREY, lw=.6, ls=(0, (2, 1.5)), zorder=4)
        mark(ax, *a, 'peer', 12); mark(ax, *b, 'local', 12)
        f = a + .55 * (b - a) if not off else np.array([103.2, yy - 1.7])
        mark(ax, *f, 'fused', 12)
        T(114.5, yy + 2.6, nm, ha='left', fontweight='bold', fontsize=6.2); T(114.5, yy - 1.5, tx, ha='left', fontsize=6, linespacing=1.1)
    # step 3
    rbox(ax, 150.5, 13, 21, 34); T(161, 43.6, '3  Classify', fontweight='bold')
    ax.fill([153, 162.5, 159.5, 153], [38.5, 38.5, 25, 25], color='#E2E2E2', lw=0, zorder=3)
    ax.plot([162.5, 159.5], [38.5, 25], color='k', lw=.8, zorder=4); ax.plot([153, 169, 169, 153, 153], [25, 25, 38.5, 38.5, 25], color=GREY, lw=.5, zorder=4)
    mark(ax, 156.7, 32.5, 'fused'); mark(ax, 165.4, 31, 'fused')
    T(161, 19.2, 'LDA with fused $\\hat{\\mu}_k$\nand local $\\hat{\\Sigma}$')
    arrow(ax, (60, y2), (64.5, y2)); arrow(ax, (91.5, 28), (96, 28)); arrow(ax, (146, 28), (150.5, 28))
    arrow(ax, (159.8, 64.5), (159.8, 54.5), (78, 54.5), (78, 47))
    # key
    for x, k, s in ((40, 'local', 'Local prototype'), (72, 'peer', 'Private peer prototype'), (111, 'fused', 'Fused prototype')):
        mark(ax, x, 3, k); T(x + 2.5, 3, s, ha='left')
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('auto')
    save(fig, 'r1_fig2_old')  # superseded by r1_fig2_diagram.py


# ------------------------------------------------------------------ Figure 3
def fig3():
    W, H = 84, 56
    fig = plt.figure(figsize=(W * MM, H * MM))
    m, p = np.array([7.4, 1.9]), np.array([2.0, 6.6])
    vl, vd = np.array([3.2, .3]), np.array([.9, .9])        # local sampling variance; peer error (isotropic noise)
    ws, wd = vl.sum() / (vl.sum() + vd.sum()), vl / (vl + vd)
    print('fig3 weights: scalar %.2f, direction-wise %.2f %.2f' % (ws, *wd))
    for i, (t, w) in enumerate((('One weight for all directions', np.array([ws, ws])), ('One weight per direction', wd))):
        x0 = 4.5 + i * 41
        ax = fig.add_axes([x0 / W, 14 / H, 37.5 / W, 34.5 / H])
        fig.text((x0 - 4) / W, (H - .8) / H, 'ab'[i], fontsize=8, fontweight='bold', va='top')
        fig.text((x0 - .8) / W, (H - 1.1) / H, t, fontsize=6.5, va='top')
        f = m + w * (p - m)
        ax.add_patch(Ellipse(m, 2 * np.sqrt(vl[0]), 2 * np.sqrt(vl[1]), fc=BLUE, alpha=.16, lw=0))
        ax.add_patch(Ellipse(m, 2 * np.sqrt(vl[0]), 2 * np.sqrt(vl[1]), fc='none', ec=BLUE, lw=.7))
        ax.add_patch(Circle(p, np.sqrt(vd[0]), fc=ORANGE, alpha=.16, lw=0)); ax.add_patch(Circle(p, np.sqrt(vd[0]), fc='none', ec=ORANGE, lw=.7, ls=(0, (3, 2))))
        ax.plot(*zip(m, p), color=GREY, lw=.7, ls=(0, (2, 2)), zorder=1)
        if i:
            c = (f[0], m[1])
            arrow(ax, tuple(m), c, z=4); arrow(ax, c, tuple(f - [0, .28]), z=4)
            ax.text((m[0] + c[0]) / 2 - .3, m[1] - .85, f'$w_1$ = {w[0]:.2f}', ha='center', va='top', fontsize=6)
            ax.text(c[0] - .45, (m[1] + f[1]) / 2, f'$w_2$ = {w[1]:.2f}', ha='right', va='center', fontsize=6)
        else:
            arrow(ax, tuple(m), tuple(f + .3 * (m - p) / np.linalg.norm(m - p)), z=4)
            ax.text(*(m + .5 * (f - m) + [.35, .3]), f'$w$ = {ws:.2f}', ha='left', va='bottom', fontsize=6)
        mark(ax, *m, 'local', 22); mark(ax, *p, 'peer', 22); mark(ax, *f, 'fused', 22)
        ax.set_xlim(0, 9.8); ax.set_ylim(0, 9.8 * 34.5 / 37.5); ax.set_xticks([]); ax.set_yticks([])
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlabel('Direction $u_1$ (high local variance)', fontsize=6, labelpad=2)
        if i == 0:
            ax.set_ylabel('Direction $u_2$ (low local variance)', fontsize=6, labelpad=2)
    L = plt.Line2D
    hs = [L([], [], ls='', marker=mk, ms=4.2, color=c, mec='k', mew=.5) for mk, c in (('o', BLUE), ('s', ORANGE), ('D', PURPLE))]
    pt = [mpl.patches.Patch(fc=BLUE, alpha=.3), mpl.patches.Patch(fc=ORANGE, alpha=.3)]
    fig.legend([hs[0], pt[0], hs[1], pt[1], hs[2]],
               ['Local $m_k$', 'Local sampling error', 'Private peer $\\tilde{p}_k$', 'Privacy noise', 'Fused $\\hat{\\mu}_k$'],
               loc='lower center', ncol=3, fontsize=6, handletextpad=.4, columnspacing=1.2, bbox_to_anchor=(.5, -.01), handlelength=1.2)
    save(fig, 'r1_fig3_old')  # superseded by r1_fig3_diagram.py


# ------------------------------------------------------------------ Figures 4-8 (results; stored data only)
def panel(fig, W, H, x, y, s, title=None):
    fig.text(x / W, y / H, s, fontsize=8, fontweight='bold', va='top')
    if title:
        fig.text((x + 4) / W, (y - .2) / H, title, fontsize=7, va='top')


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)


def fig4():
    """EB-Shrink+OC minus each comparator by dataset; loo_paired.csv and paired.csv (scripts/r1_loo_report.py)."""
    P = pd.concat([pd.read_csv(RES / 'r1/paired.csv'), pd.read_csv(RES / 'r1/loo_paired.csv')])
    P = P[P.conf == 'main_eps1'].drop_duplicates(['ds', 'n_b', 'a', 'b']).set_index(['ds', 'n_b', 'a', 'b'])
    W, H = 174, 70
    fig = plt.figure(figsize=(W * MM, H * MM))
    rows = [('local_lda', None, 'Local LDA'), ('glda_loo', 'glda_all', 'Global-DP'), ('dppl_loo', 'dppl_all', 'DPPL'), ('dpgh_loo', 'dpgh_all', 'DP Gaussian head')]
    for j, (ds, t) in enumerate((('fi', 'Fed-ISIC2019 (6)'), ('ca', 'Camelyon17 (5)'), ('tc', 'TCGA-CRC-DX (10)'), ('st', 'TCGA-STAD (5)'))):
        x0 = 26 + j * 37.3
        ax = fig.add_axes([x0 / W, 17 / H, 34 / W, 45 / H]); panel(fig, W, H, x0 - 4, H - 1, 'abcd'[j], t)
        for i, (peer, full, _) in enumerate(rows):
            for nb, dy, mk in ((16, -.2, 'o'), (64, .2, 's')):
                r = P.loc[(ds, nb, 'eb_shrink_oc', peer)]
                ax.plot([r.lo, r.hi], [i + dy] * 2, color=BLUE if nb == 16 else ORANGE, lw=1, zorder=2)
                ax.scatter(r['mean'], i + dy, marker=mk, s=14, color=BLUE if nb == 16 else ORANGE, lw=0, zorder=3)
                if full:
                    ax.scatter(P.loc[(ds, nb, 'eb_shrink_oc', full)]['mean'], i + dy, marker=mk, s=14, fc='white', ec=BLUE if nb == 16 else ORANGE, lw=.7, zorder=4)
        ax.axvline(0, color='k', lw=.5); ax.set_xlim(-15, 15); ax.set_ylim(3.6, -.6); ax.set_xticks([-10, 0, 10])
        ax.set_yticks(range(4)); ax.set_yticklabels([r[2] for r in rows] if j == 0 else [], fontsize=6.5); ax.tick_params(axis='y', length=0); clean(ax)
        print(ds, [(k, round(P.loc[(ds, nb, 'eb_shrink_oc', k)][['lo', 'hi']].abs().max(), 1)) for k in ('local_lda', 'glda_loo', 'dppl_loo', 'dpgh_loo') for nb in (16, 64)])
    fig.text(.57, 9.3 / H, 'BACC of EB-Shrink+OC minus BACC of the method on the left (points)', ha='center', fontsize=7)
    L = plt.Line2D
    fig.legend([L([], [], color=BLUE, marker='o', ms=3.5, lw=1), L([], [], color=ORANGE, marker='s', ms=3.5, lw=1), L([], [], color='k', marker='o', ms=3.5, mfc='white', mew=.7, lw=0)],
               ['$n_b$ = 16', '$n_b$ = 64', "Global model also uses the target's own packet"], loc='lower center', bbox_to_anchor=(.57, 0), ncol=3, fontsize=6.5, columnspacing=2)
    save(fig, 'r1_fig4')


def fig5():
    W, H = 174, 52
    fig = plt.figure(figsize=(W * MM, H * MM)); M = [('local', 'Local', '#0097C0', 'o'), ('global_dp', 'Global-DP', '#EF932B', 's'), ('privfuse', 'Shift-aware fusion (PrivFuse)', '#CE518D', 'D')]   # colours as in Figures 2 and 3
    for j, (k, t) in enumerate((('fi', 'Fed-ISIC2019'), ('ca', 'Camelyon17'), ('tc', 'TCGA-CRC-DX'))):
        d = pd.read_csv(RES / f'kbs/mcc/protoerr_{k}.csv')
        s = d.pivot_table(index=['rep', 'center', 'budget', 'cls'], columns='method', values='err').dropna().groupby(['rep', 'budget']).mean()
        x0 = 12 + j * 55; ax = fig.add_axes([x0 / W, 14 / H, 48 / W, 31 / H]); panel(fig, W, H, x0 - 8, H - 1, 'abc'[j], t)
        for i, (m, _, c, mk) in enumerate(M):
            mu, sd = s[m].groupby('budget').mean().values, s[m].groupby('budget').std().values; x = np.arange(2) + (i - 1) * .3
            ax.errorbar(x, mu, yerr=sd, fmt=mk, color=c, ms=4, elinewidth=.8, capsize=0)
            for a, b in zip(x, mu):
                ax.text(a + .05, b, f'{b:.2f}', fontsize=6, va='center')
        ax.set_xticks([0, 1]); ax.set_xticklabels(['$n_b$ = 16', '$n_b$ = 64'], fontsize=6.5); ax.set_xlim(-.5, 1.5); ax.set_ylim(.1, .28); clean(ax)
        if j == 0:
            ax.set_ylabel('Prototype error')
    fig.legend([plt.Line2D([], [], ls='', marker=m[3], color=m[2], ms=4) for m in M], [m[1] for m in M], loc='lower center', ncol=3, fontsize=6.5)
    save(fig, 'r1_fig5')


def fig6():
    import json
    d = pd.concat([pd.read_csv(f) for f in sorted((RES / 'v7/sim').glob('sim_shard*.csv'))])
    tab = d[d['shift'] > 0].groupby(['method', 'struct']).rel_risk.mean().unstack()
    W, H = 174, 62; fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([31 / W, 17 / H, 34 / W, 38 / H]); panel(fig, W, H, 0, H - 1, 'a', 'Simulation: known and estimated weights')
    R = [('oracle_spectral', 'Direction-wise, oracle'), ('spectral_trueSigma_shared', 'Direction-wise,\nshift direction known'), ('oracle_scalar', 'Scalar, oracle'),
         ('spectral_lw', 'Direction-wise,\nestimated (PrivFuse)'), ('scalar_dp', 'Scalar, estimated')]
    for i, (m, _) in enumerate(R):
        ax.scatter(tab.loc[m, 'shared'], i - .13, s=16, color=BLUE, lw=0); ax.scatter(tab.loc[m, 'random'], i + .13, s=16, marker='s', color=ORANGE, lw=0)
    ax.set_yticks(range(5)); ax.set_yticklabels([r[1] for r in R], fontsize=6); ax.set_ylim(4.5, -.5); ax.set_xlim(0, 1); ax.set_xlabel('Risk relative to local mean'); clean(ax)
    ax.legend([plt.Line2D([], [], ls='', marker='o', color=BLUE, ms=4), plt.Line2D([], [], ls='', marker='s', color=ORANGE, ms=4)], ['Shift shared by classes', 'Class-specific shift'], loc='upper center', bbox_to_anchor=(.2, -.24), ncol=2, columnspacing=1, handletextpad=.1)
    ax = fig.add_axes([81 / W, 17 / H, 36 / W, 38 / H]); panel(fig, W, H, 71, H - 1, 'b', 'Effect of covariance shape')
    q = d[(d.struct == 'shared') & (d.theta == 0) & (d['shift'] == .1) & (d.n == 16) & (d.N == 2000) & (d.eps == 1.0) & (d.phi == 0)]
    for m, l, c, ls, mk in (('scalar_dp', 'Scalar, estimated', ORANGE, '-', 's'), ('spectral_lw', 'PrivFuse', BLUE, '-', 'D'), ('oracle_scalar', 'Scalar, oracle', ORANGE, (0, (3, 2)), 's'), ('oracle_spectral', 'Direction-wise, oracle', BLUE, (0, (3, 2)), 'D')):
        r = q[q.method == m].groupby('kappa').rel_risk.mean(); ax.plot(r.index, r.values, marker=mk, ms=3, lw=1, ls=ls, color=c, mfc=c if ls == '-' else 'white', label=l)
    ax.set_xscale('log'); ax.set_ylim(0, 1); ax.set_xlabel('Covariance anisotropy $\\kappa$'); ax.set_ylabel('Relative risk'); ax.legend(loc='upper left', ncol=1, borderpad=0, labelspacing=.2); clean(ax)
    A = json.loads((RES / 'v7/analysis/v8_attribution.json').read_text())
    ax = fig.add_axes([134 / W, 17 / H, 38 / W, 38 / H]); panel(fig, W, H, 123, H - 1, 'c', 'Sharing and covariance effects')
    D = [('FI_64', 'Fed-\nISIC2019'), ('CA_64', 'Camelyon17'), ('TC_64', 'TCGA-\nCRC-DX')]
    for o, k, l, c, mk in ((-.13, 'ShapFus', 'Sharing', BLUE, 'o'), (.13, 'ShapCov', 'Isotropic covariance', ORANGE, 's')):
        v = np.array([A[a]['effects'][k] for a, _ in D]) * 100
        ax.errorbar(np.arange(3) + o, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=mk, color=c, ms=4, elinewidth=.9, label=l)
    ax.axhline(0, color='k', lw=.5); ax.set_xticks(range(3)); ax.set_xticklabels([x[1] for x in D], fontsize=6); ax.set_ylim(-5, 10); ax.set_ylabel('Change in BACC (points)'); ax.legend(loc='upper right', borderpad=0); clean(ax)
    save(fig, 'r1_fig6')


def fig7():
    import importlib.util
    s = importlib.util.spec_from_file_location('t', 'scripts/kbs_tables_mcc.py'); K = importlib.util.module_from_spec(s); s.loader.exec_module(K)
    two = K.two_class_sites('features/tcga_biomedclip.npz'); O = ['16', '32', '64', '128', '256', 'all']; Ep = [.25, .5, 1., 2., 4., 8., float('inf')]
    W, H = 174, 104; fig = plt.figure(figsize=(W * MM, H * MM)); mac = []
    for j, (key, fn, t) in enumerate((('FI', 'fedisic_biomedclip.csv', 'Fed-ISIC2019'), ('CA', 'camelyon.csv', 'Camelyon17'), ('TC', 'tcga.csv', 'TCGA-CRC-DX'))):
        d = pd.read_csv(RES / 'v7/test' / fn); d['budget_label'] = d.budget_label.astype(str)
        if key == 'TC':
            d = d[d.center.isin(two)]
        cm = d.groupby(['eps', 'budget_label', 'center', 'method']).bacc.mean().unstack()
        for i, (arm, an, tag) in enumerate((('pf_lw_prop', 'Shift-aware fusion', 'PF'), ('dp_global_lda', 'Global-DP', 'GD'))):
            g = ((cm[arm] - cm['local_lda_lw']).groupby(['eps', 'budget_label']).mean() * 100).unstack()[O].reindex(Ep)
            x0, y0 = 17 + j * 47, 56 - i * 47
            ax = fig.add_axes([x0 / W, y0 / H, 44 / W, 40 / H]); im = ax.imshow(np.clip(g.values, -15, 15), cmap='PuOr_r', vmin=-15, vmax=15, aspect='auto', origin='lower')
            fig.text((x0 - 5 if j else 0) / W, (y0 + 44.5) / H, 'abcdef'[i * 3 + j], fontsize=8, fontweight='bold', va='top')
            for (r, c), v in np.ndenumerate(g.values):
                ax.text(c, r, f'{v:+.1f}'.replace('-', '\u2212') if abs(v) < 9.95 else f'{v:+.0f}'.replace('-', '\u2212'), ha='center', va='center', fontsize=5.5, color='white' if abs(v) > 10 else 'k')
            ax.set_xticks(range(6)); ax.set_xticklabels(O if i else []); ax.set_yticks(range(7)); ax.set_yticklabels(['0.25', '0.5', '1', '2', '4', '8', '\u221e'] if j == 0 else []); ax.tick_params(length=0)
            if i == 0:
                ax.set_title(t, fontsize=7, pad=3)
            else:
                ax.set_xlabel('Local samples $n_b$')
            if j == 0:
                ax.set_ylabel(an + '\nPrivacy budget $\\varepsilon$')
            f = g.drop(index=float('inf')).values
            for n, v in (('Pos', int((f > 0).sum())), ('Neg', int((f < 0).sum())), ('Cells', f.size), ('Min', f'{f.min():.1f}'), ('Max', f'{f.max():.1f}'), ('SixteenOne', f'{g.loc[1., "16"]:.1f}'), ('SixtyFourOne', f'{g.loc[1., "64"]:.1f}'), ('AllOne', f'{g.loc[1., "all"]:.1f}')):
                mac.append('\\newcommand{\\rReg%s%s%s}{\\ensuremath{%s}}' % (key, tag, n, v))
    cb = fig.colorbar(im, cax=fig.add_axes([160 / W, 22 / H, 3 / W, 60 / H])); cb.set_label('Gain in BACC over Local LDA (points)'); cb.outline.set_linewidth(.4); cb.ax.tick_params(length=2)
    Path('../04_Outputs/tables/numbers_r1regime.tex').write_text('\n'.join(mac) + '\n', encoding='utf-8'); print('\n'.join(mac))
    save(fig, 'r1_fig7')


def fig8():
    """TCGA-STAD per institution against Local LR (H1, H2) and Local LDA; results/v11 and results/r1/main_st.csv."""
    d = pd.read_csv(RES / 'r1/main_st.csv'); d = d[d.eps == 1.0]
    import json
    inv = json.loads(Path('features/tcga_stad_biomedclip.npz.inventory.json').read_text()); two = [i for i, s in enumerate(inv) if inv[s]['test_msimut_patients'] > 0 and inv[s]['test_mss_patients'] > 0]
    w = d[d.center.isin(two)].pivot_table(index=['budget_label', 'center', 'rep'], columns='method', values='bacc') * 100
    W, H = 84, 62; fig = plt.figure(figsize=(W * MM, H * MM))
    for j, nb in enumerate((16, 64)):
        ax = fig.add_axes([(11 + j * 37) / W, 17 / H, 34 / W, 38 / H]); panel(fig, W, H, 7 + j * 37, H - 1, 'ab'[j], f'$n_b$ = {nb}')
        for off, ref, c, mk in ((-.15, 'local_lr', BLUE, 'o'), (.15, 'local_lda', ORANGE, 's')):
            g = (w.loc[nb]['eb_shrink_oc'] - w.loc[nb][ref]).groupby('center'); mu, se = g.mean().loc[two].values, (g.std() / np.sqrt(g.size())).loc[two].values
            ax.errorbar(mu, np.arange(5) + off, xerr=2 * se, fmt=mk, color=c, ms=3.5, elinewidth=.9); ax.scatter(mu.mean(), 5 + off, marker=mk, s=16, fc='white', ec=c, lw=.9)
            print('stad', nb, ref, mu.round(2), round(mu.mean(), 2))
        ax.axvline(0, color='k', lw=.5); ax.axhline(4.5, color='#BBBBBB', lw=.5); ax.set_ylim(5.5, -.5); ax.set_xlim(-14, 16); ax.set_yticks(range(6)); ax.set_yticklabels([f'Site {i + 1}' for i in range(5)] + ['Mean'] if j == 0 else []); ax.tick_params(axis='y', length=0); clean(ax)
    fig.text(.56, 9 / H, 'Gain in BACC of EB-Shrink+OC (points)', ha='center', fontsize=7)
    fig.legend([plt.Line2D([], [], ls='', marker='o', color=BLUE, ms=4), plt.Line2D([], [], ls='', marker='s', color=ORANGE, ms=4)], ['over Local LR', 'over Local LDA'], loc='lower center', bbox_to_anchor=(.56, 0), ncol=2, fontsize=6.5)
    save(fig, 'r1_fig8')


for k in sys.argv[1:] or '12345678':
    globals()[f'fig{k}']()
