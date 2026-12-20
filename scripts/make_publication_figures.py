"""Shareable charts of aggregate evaluation metrics, not raw market data."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13})


def chart(report, keys, title, subtitle, output):
    groups = report[keys]
    names = list(groups)
    labels = ['Frozen ML challenger', 'Buy-and-hold']
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), facecolor='#fafafa')
    colors = ['#4278aa', '#d09034']
    for ax, metric, heading in [(axes[0], 'cumulative_return', 'Cumulative net return'),
                                (axes[1], 'maximum_drawdown', 'Maximum drawdown')]:
        values = [groups[name][metric] * 100 for name in names]
        bars = ax.bar(labels, values, color=colors, width=.6)
        ax.axhline(0, color='#333333', linewidth=.8)
        ax.bar_label(bars, labels=[f'{v:.2f}%' for v in values], padding=5, fontsize=15)
        ax.set_title(heading, pad=20)
        ax.set_ylim(min(0, min(values) * 1.35), max(1, max(values) * 1.25))
        ax.set_ylabel('Percent')
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(title, fontsize=20, fontweight='bold', y=.98)
    fig.text(.5, .88, subtitle, ha='center', fontsize=12)
    fig.text(.5, .025, 'Historical simulation · 5 bps per side · Delayed execution · Research only, not investment advice', ha='center', fontsize=10)
    fig.subplots_adjust(top=.72, bottom=.16, wspace=.28)
    fig.savefig(ROOT / output, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    chart(json.loads((ROOT / 'reports/broad_evaluation_report.json').read_text()), 'portfolio',
          'Did the ML strategy beat buy-and-hold?',
          '11 new ETFs · 745 shared sessions · Jan 2024–Dec 2026 · Equal initial capital', 'docs/assets/broad_results.png')
    chart(json.loads((ROOT / 'reports/fresh_evaluation_report.json').read_text()), 'strategies',
          'A small SPY lead did not generalize to the broader test',
          'SPY · Jan 2–Dec 18, 2026 · Lead: just 0.0634 percentage points', 'docs/assets/spy_holdout.png')


if __name__ == '__main__':
    main()
