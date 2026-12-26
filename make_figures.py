"""Draw every figure of the paper and supplement from the saved result tables in results/.

Usage (from the repository folder):   python make_figures.py
Reads results/outputs_nbXX/*.csv and writes figures/*.png (300 dpi; S3 and S4 at 200 dpi, as drawn by nb31 and nb32). Needs pandas, numpy and matplotlib only;
no survey data and no model are needed.

  Figure 1   fig1_shapley_bill.png              results/outputs_nb16/shapley_bill.csv
  Figure 2   fig2_owen_bill.png                 results/outputs_nb18/team_bill.csv
  Figure S1  figS1_standalone_cost_split.png    results/outputs_nb16/why_decomposition.csv
  Figure S2  figS2_cost_vs_worst_group.png      results/outputs_nb13/cost_curve.csv
  Figure S3  figS3_reference_vs_dat.png         results/outputs_nb31/R_reference_vs_dat.csv
  Figure S4  figS4_sensitivity_vs_invitation.png results/outputs_nb32/S_partA_targets.csv
"""
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results'); FIG = os.path.join(HERE, 'figures'); os.makedirs(FIG, exist_ok=True)
def res(nb, f): return os.path.join(RES, f'outputs_{nb}', f)
def save(fig, name, dpi=300): fig.savefig(os.path.join(FIG, name), dpi=dpi); plt.close(fig); print('saved', os.path.join('figures', name))
def fresh(): matplotlib.rc_file_defaults()          # every figure starts from the default style, as when drawn on its own

BLUE, ORANGE, AQUA, GRAY = '#2a78d6', '#eb6834', '#1baf7a', '#b7b6b0'
NAME = {'g_age=65+': 'Age 65+', 'g_age=50-64': 'Age 50–64', 'g_age=35-49': 'Age 35–49', 'g_sex=Male': 'Men', 'g_race=Asian': 'Asian',
        'g_race=Hispanic': 'Hispanic', 'g_race=Black': 'Black', 'g_pov=>2x poverty': 'Income >2× poverty', 'g_pov=>=$50k': 'Income ≥$50k'}
DS = [('nsduh', 'NSDUH'), ('nhis', 'NHIS'), ('brfss', 'BRFSS')]
TESTS = [('nsduh', 'test_2021_2024', 'NSDUH random'), ('nsduh', 'test_2024', 'NSDUH 2024'), ('nsduh', 'test_2025', 'NSDUH 2025'),
         ('nhis', 'test_2019_2022', 'NHIS random'), ('nhis', 'test_2025', 'NHIS 2025'), ('brfss', 'test_2024', 'BRFSS random'), ('brfss', 'test_2025', 'BRFSS 2025')]


def figure_1():
    """Shapley bill: SAFS mean ± s.d. over seeds (bars) and XGB (w) mean (dots), five most expensive floors."""
    fresh()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': '#8a8984', 'axes.linewidth': 0.6,
                         'xtick.color': '#52514e', 'ytick.color': '#0b0b0b', 'axes.labelcolor': '#52514e', 'axes.spines.top': False, 'axes.spines.right': False})
    b = pd.read_csv(res('nb16', 'shapley_bill.csv')); b = b[b.set != 'validation']
    x = b.groupby(['dataset', 'base', 'group']).agg(fa=('shapley', 'mean'), sd=('sd_seeds', 'mean')).reset_index()
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.3), sharex=False)
    for ax, (d, lab) in zip(axs, DS):
        s = x[(x.dataset == d) & (x.base == 'SAFS (ours)')].sort_values('fa', ascending=False).head(5)
        g = x[(x.dataset == d) & (x.base == 'XGB (w)')].set_index('group').fa.reindex(s.group)
        yy = np.arange(len(s))[::-1]
        ax.barh(yy, s.fa, height=0.55, color=BLUE, label='SAFS, mean ± s.d. over 5 seeds')
        ax.errorbar(s.fa, yy, xerr=s.sd, fmt='none', ecolor='#52514e', elinewidth=0.7, capsize=1.5)
        ax.scatter(g.values, yy, s=22, color=ORANGE, edgecolor='white', linewidth=1, zorder=3, label='XGB (w), mean')
        ax.set_yticks(yy); ax.set_yticklabels([NAME.get(v, v) for v in s.group])
        ax.set_title(lab, fontsize=9, loc='left', color='#0b0b0b', fontweight='bold')
        ax.grid(axis='x', color='#e6e5e0', linewidth=0.5); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
        ax.set_xlim(left=0)
    axs[1].set_xlabel("Extra false alarms allocated to this group's floor (per 10,000 adults)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.2); save(fig, 'fig1_shapley_bill.png')


def figure_s1():
    """Standalone cost of one floor, split into base rate, model ranking and remainder (four largest floors)."""
    fresh()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': '#8a8984', 'axes.linewidth': 0.6,
                         'xtick.color': '#52514e', 'ytick.color': '#0b0b0b', 'axes.labelcolor': '#52514e', 'axes.spines.top': False, 'axes.spines.right': False})
    w = pd.read_csv(res('nb16', 'why_decomposition.csv')); w = w[w.base == 'SAFS (ours)']
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.1))
    for ax, (d, lab) in zip(axs, DS):
        s = w[w.dataset == d].sort_values('cost alone', ascending=False).head(4); yy = np.arange(len(s))[::-1]
        pos = np.zeros(len(s)); neg = np.zeros(len(s))
        for col, c, l in [('due to base rate', BLUE, 'Base rate'), ('due to ranking', ORANGE, 'Model ranking'), ('remaining', GRAY, 'Remainder (size, overlap)')]:
            v = s[col].values; left = np.where(v >= 0, pos, neg)
            ax.barh(yy, v, left=left, height=0.55, color=c, edgecolor='white', linewidth=1, label=l)
            pos = np.where(v >= 0, pos + v, pos); neg = np.where(v < 0, neg + v, neg)
        ax.scatter(s['cost alone'], yy, marker='|', s=60, color='#0b0b0b', zorder=3)
        ax.axvline(0, color='#8a8984', linewidth=0.6)
        ax.set_yticks(yy); ax.set_yticklabels([NAME.get(v, v) for v in s.group]); ax.tick_params(axis='y', length=0)
        ax.set_title(lab, fontsize=9, loc='left', color='#0b0b0b', fontweight='bold'); ax.grid(axis='x', color='#e6e5e0', linewidth=0.5); ax.set_axisbelow(True)
    axs[1].set_xlabel("Extra false alarms when only this group's floor is added (per 10,000 adults)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.2); save(fig, 'figS1_standalone_cost_split.png')


def figure_2():
    """Owen bill: share of the extra false alarms per family of floors, seven test sets."""
    fresh()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.edgecolor': '#8a8984', 'axes.linewidth': 0.6, 'xtick.color': '#52514e',
                         'ytick.color': '#0b0b0b', 'axes.spines.top': False, 'axes.spines.right': False})
    t = pd.read_csv(res('nb18', 'team_bill.csv')).set_index(['dataset', 'test'])
    cs = ['g_age', 'g_agexsex', 'g_pov', 'g_race', 'g_racexsex', 'g_sex']; t = 100 * t[cs].div(t[cs].sum(axis=1), axis=0)
    cols = [('g_age', 'Age', '#2a78d6'), ('g_race', 'Race', '#eb6834'), ('g_sex', 'Sex', '#1baf7a'), ('g_pov', 'Income', '#eda100'),
            ('g_agexsex', 'Age×sex', '#6250d6'), ('g_racexsex', 'Race×sex', '#e87ba4')]
    fig, ax = plt.subplots(figsize=(3.45, 2.6)); y = np.arange(len(TESTS))[::-1]; left = np.zeros(len(TESTS))
    for c, l, col in cols:
        v = np.array([t.loc[(d, te), c] for d, te, _ in TESTS]); v = np.clip(v, 0, None)
        ax.barh(y, v, left=left, color=col, edgecolor='white', linewidth=1, height=0.62, label=l); left += v
    ax.set_yticks(y); ax.set_yticklabels([o[2] for o in TESTS]); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Share of the extra false alarms (%)', color='#52514e'); ax.set_xlim(0, 100)
    ax.legend(ncol=3, frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.42, 1.22))
    plt.tight_layout(); save(fig, 'fig2_owen_bill.png')


def figure_s2():
    """False alarms per 10,000 against the achieved worst-group sensitivity, DAT, six models."""
    fresh()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.edgecolor': '#8a8984', 'axes.linewidth': 0.6,
                         'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.labelcolor': '#52514e', 'axes.spines.top': False, 'axes.spines.right': False})
    c = pd.read_csv(res('nb13', 'cost_curve.csv')); c = c[c.policy == 'group promise (DAT)']
    COL = {'SAFS (ours)': ('#0b0b0b', '-', 'o'), 'LR (w)': ('#2a78d6', '--', 's'), 'MLP (w)': ('#eb6834', '--', '^'), 'Voting (w)': ('#1baf7a', '-.', 'D'),
           'XGB (w)': ('#eda100', ':', 'v'), 'XGB no weights': ('#e87ba4', ':', 'P')}
    fig, axs = plt.subplots(1, 7, figsize=(7.16, 2.1))
    for ax, (ds, t, lab) in zip(axs, TESTS):
        x = c[(c.dataset == ds) & (c.test == t)]
        for b, (col, ls, mk) in COL.items():
            y = x[x.base == b].sort_values('worst')
            ax.plot(y['worst'], y.fa, color=col, linestyle=ls, linewidth=1.3 if b == 'SAFS (ours)' else 1.0, marker=mk, markersize=2, label=b.replace(' (ours)', ''))
        ax.set_title(lab, fontsize=7.5, loc='left', color='#0b0b0b')
        ax.grid(color='#e6e5e0', linewidth=0.5); ax.set_axisbelow(True); ax.tick_params(labelsize=6)
    axs[0].set_ylabel('False alarms / 10k')
    axs[3].set_xlabel('Achieved worst-group sensitivity (lower-right is better)', fontsize=7)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=6, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.01))
    plt.tight_layout(rect=(0, 0, 1, 0.88), w_pad=0.3); save(fig, 'figS2_cost_vs_worst_group.png')


def figure_s3():
    """Share of the extra false alarms with 95% percentile intervals: exact reference bill vs DAT bill (nb31)."""
    fresh()
    CMP = pd.read_csv(res('nb31', 'R_reference_vs_dat.csv')); DATASETS = [d for d, _ in DS]
    TITLE = {'nsduh': 'NSDUH', 'nhis': 'NHIS', 'brfss': 'BRFSS'}
    LEVEL = {'Male': 'Men', 'Female': 'Women', '>2x poverty': 'Income >2× poverty', '>=$50k': 'Income ≥$50k'}
    def nice(g): lev = g.split('=', 1)[1]; return LEVEL.get(lev, lev.replace('-', '–'))
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(4.4 * len(DATASETS), 3.9), squeeze=False)
    for ax, ds in zip(axes[0], DATASETS):
        c = CMP[CMP.dataset == ds].sort_values('V3 share % (sample)', ascending=False).head(5).iloc[::-1]; yy = np.arange(len(c))
        ax.hlines(yy + 0.13, c['V3 lo'], c['V3 hi'], color='#1f4e79', lw=2.2)
        ax.plot(c['V3 share % (sample)'], yy + 0.13, 'o', color='#1f4e79', ms=7, label='Exact reference bill (V3)')
        ax.hlines(yy - 0.13, c['DAT lo'], c['DAT hi'], color='#c55a11', lw=2.2)
        ax.plot(c['DAT share % (sample)'], yy - 0.13, 's', color='#c55a11', ms=7, label='DAT bill')
        ax.set_yticks(yy)
        ax.set_yticklabels([f"{nice(g)}\n(first {100 * a:.0f}% / {100 * b:.0f}%)" for g, a, b in zip(c.group, c['V3 P(first)'], c['DAT P(first)'])])
        ax.axvline(0, color='grey', lw=0.8); ax.grid(axis='x', alpha=0.3)
        ax.set_title(TITLE.get(ds, ds)); ax.set_xlabel('Share of the extra false alarms (%)')
    h, l = axes[0][0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, 'figS3_reference_vs_dat.png', dpi=200)


def figure_s4():
    """Overall and worst-group sensitivity against the share of adults invited, 2025 test sets (nb32)."""
    fresh()
    PA = pd.read_csv(res('nb32', 'S_partA_targets.csv')); DATASETS = [d for d, _ in DS]
    RULES, CAPS = ['overall-only', 'V3', 'DAT'], [0.20, 0.30, 0.40]
    NAME_ = {'nsduh': 'NSDUH', 'nhis': 'NHIS', 'brfss': 'BRFSS'}
    COL = {'overall-only': '#7f7f7f', 'V3': '#1f4e79', 'DAT': '#c55a11'}
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(4.5 * len(DATASETS), 4.2), squeeze=False, sharey=True)
    for ax, ds in zip(axes[0], DATASETS):
        for rule in RULES:
            t = PA[(PA.dataset == ds) & (PA.rule == rule)].sort_values('tau')
            ax.plot(100 * t['invitation rate (mean)'], t['overall sensitivity (mean)'], '-o', ms=3.5, color=COL[rule], label=f'{rule}: overall')
            ax.plot(100 * t['invitation rate (mean)'], t['worst-group sensitivity (mean)'], '--s', ms=3.5, color=COL[rule], label=f'{rule}: worst group')
        for c in CAPS: ax.axvline(100 * c, color='k', lw=0.6, ls=':', alpha=0.7)
        ax.set_xlim(5, 100); ax.set_ylim(0.2, 1.0); ax.grid(alpha=0.3)
        ax.set_xlabel('Adults invited, % (test set)'); ax.set_title(f'{NAME_.get(ds, ds)} 2025')
    axes[0][0].set_ylabel('Sensitivity (test set)')
    h, l = axes[0][0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, 'figS4_sensitivity_vs_invitation.png', dpi=200)


if __name__ == '__main__':
    for f in (figure_1, figure_2, figure_s1, figure_s2, figure_s3, figure_s4):
        f()
