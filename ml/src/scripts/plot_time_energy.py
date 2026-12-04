"""Energy per inference against time per inference, both boards (log-log).

Each point is one model on one board, from the energy run (Tables 8 and 11):
    x: time per inference in the burst (t_sync), in ms
    y: energy per inference above idle (E_inc), in uJ
Since E_inc = dP * t, a model sits on the line of its power above idle; the
dashed lines mark 100 mW and 300 mW, so the vertical gap between the boards
is the power difference and the horizontal spread is the inference time.

    python ml/src/plot_time_energy.py
    python ml/src/plot_time_energy.py --output ml/figures/time_energy

Saves <output>.png and <output>.pdf (default ml/figures/time_energy).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

# Means of the 10 bursts (Tables 8 and 11): t_sync in us, E_inc in uJ.
MODELS = ['ResNet-1D', 'MobileNetV2-1D', 'MobileNetV3-1D', 'MLP', 'Random Forest', 'SVM']
BOARDS = {
    'ESP32-S3': {
        'color': '#2F6FD6', 'marker': 'o',
        't_us': [54368, 23345, 52097, 359.29, 121.164, 4743.5],
        'e_uj': [6342, 2751, 5849, 42.80, 12.066, 494],
    },
    'STM32 NUCLEO-F767ZI': {
        'color': '#E8562A', 'marker': 's',
        't_us': [93290, 39266, 66290, 533.42, 173.16, 3667.3],
        'e_uj': [29440, 11719, 19164, 152.64, 44.89, 785.4],
    },
}
# Where each model name goes: next to which board's point, and the offset in
# points. The CNNs are labeled at the STM32 point, where they don't overlap.
LABEL_OFFSETS = {
    'ResNet-1D': ('STM32 NUCLEO-F767ZI', 10, 0, 'left'),
    'MobileNetV2-1D': ('STM32 NUCLEO-F767ZI', -10, 0, 'right'),
    'MobileNetV3-1D': ('STM32 NUCLEO-F767ZI', -10, 2, 'right'),
    'MLP': ('ESP32-S3', 10, -4, 'left'),
    'Random Forest': ('ESP32-S3', 10, -4, 'left'),
    'SVM': ('ESP32-S3', 10, -4, 'left'),
}
ISO_POWER_MW = (100, 300)
INK, MUTED, GRID = '#1f1f1f', '#6b6a66', '#e6e4df'


def number_pt(value, _position=None):
    """Brazilian format: comma decimal, thin-space thousands."""
    if value >= 1:
        return f'{value:,.0f}'.replace(',', ' ')
    return f'{value:g}'.replace('.', ',')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    default_output = Path(__file__).resolve().parents[2] / 'figures' / 'time_energy'
    parser.add_argument('--output', type=Path, default=default_output)
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                         'xtick.color': MUTED, 'ytick.color': MUTED})
    figure, axes = plt.subplots(figsize=(7.2, 4.8), layout='constrained')
    axes.set_xscale('log')
    axes.set_yscale('log')
    x_limits, y_limits = (0.06, 250), (5, 80000)
    axes.set_xlim(x_limits)
    axes.set_ylim(y_limits)
    axes.set_xlabel('Tempo por inferência (ms) · escala log')
    axes.set_ylabel('Energia por inferência acima do repouso (µJ) · escala log')
    for axis in (axes.xaxis, axes.yaxis):
        axis.set_major_locator(LogLocator(base=10))
        axis.set_major_formatter(FuncFormatter(number_pt))
        axis.set_minor_formatter(NullFormatter())
    axes.grid(True, which='major', color=GRID, lw=0.8)
    axes.set_axisbelow(True)
    for side in ('top', 'right'):
        axes.spines[side].set_visible(False)

    # Lines of constant power above idle: E (uJ) = dP (mW) * t (ms). Slope 1 in
    # log-log; its on-screen angle depends on the axes' aspect, so draw first.
    figure.canvas.draw()
    for power in ISO_POWER_MW:
        axes.plot(x_limits, [power * x for x in x_limits], ls=(0, (4, 3)), lw=1, color=MUTED,
                  zorder=1)
        start, end = axes.transData.transform([[1, power], [10, 10 * power]])
        angle = np.degrees(np.arctan2(end[1] - start[1], end[0] - start[0]))
        axes.annotate(f'ΔP = {power} mW', (1.2, power * 1.2), xytext=(0, 5),
                      textcoords='offset points', color=MUTED, fontsize=8.5,
                      rotation=angle, rotation_mode='anchor')

    # Same model on both boards, joined by a thin line.
    esp, stm = BOARDS['ESP32-S3'], BOARDS['STM32 NUCLEO-F767ZI']
    for index in range(len(MODELS)):
        axes.plot([esp['t_us'][index] / 1000, stm['t_us'][index] / 1000],
                  [esp['e_uj'][index], stm['e_uj'][index]], color='#b9b7b0', lw=1.2, zorder=2)

    for board, data in BOARDS.items():
        axes.scatter([t / 1000 for t in data['t_us']], data['e_uj'], s=56, marker=data['marker'],
                     color=data['color'], edgecolor='white', linewidth=1.5, zorder=3, label=board)

    for index, model in enumerate(MODELS):
        board, dx, dy, align = LABEL_OFFSETS[model]
        point = (BOARDS[board]['t_us'][index] / 1000, BOARDS[board]['e_uj'][index])
        axes.annotate(model, point, xytext=(dx, dy), textcoords='offset points', ha=align,
                      va='center', color=INK, fontsize=9)

    axes.legend(loc='upper left', frameon=False, handletextpad=0.3)
    for extension in ('png', 'pdf'):
        figure.savefig(output.with_suffix(f'.{extension}'), dpi=200)
    print(f'[DONE] Saved {output}.png and {output}.pdf')


if __name__ == '__main__':
    main()
