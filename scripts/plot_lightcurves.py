#!/usr/bin/env python3
"""
Světelné křivky ze všech CSV souborů v chronos_out/.

Použití:
  python3 plot_lightcurves.py [/cesta/ke/slozce]

Výstup:
  <slozka>/chronos_out/lightcurves.png        — všechny záznamy, suma_pixelu
  <slozka>/chronos_out/lightcurves_detail.png — jeden subplot na záznam, všechny sloupce
"""

import sys
import csv
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime


# Barvy pro jednotlivé metriky (konzistentní v obou grafech)
COL_COLORS = {
    'suma_pixelu': '#aaaaaa',
    'max_pixel':   '#ffdd44',
    'std_pixel':   '#44ddff',
    'n_changed':   '#88ff44',
    'delta_mean':  '#ff44cc',
}
COL_LABELS = {
    'suma_pixelu': 'suma',
    'max_pixel':   'max',
    'std_pixel':   'std',
    'n_changed':   'n_změn',
    'delta_mean':  'Δjas',
}


def load_csv(path: Path) -> dict[str, np.ndarray]:
    """Načte všechny numerické sloupce z CSV (přeskočí sloupec 'snimek')."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        cols = {name: [] for name in header[1:]}
        for row in reader:
            for i, name in enumerate(header[1:], 1):
                try:
                    cols[name].append(float(row[i]))
                except (IndexError, ValueError):
                    cols[name].append(0.0)
    return {k: np.array(v) for k, v in cols.items()}


def parse_time_from_name(stem: str) -> datetime | None:
    m = re.match(r'(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})', stem)
    if m:
        return datetime(int(m[1]), int(m[2]), int(m[3]),
                        int(m[4]), int(m[5]), int(m[6]))
    return None


def normalize(arr: np.ndarray) -> np.ndarray:
    """Min-max normalizace na [0, 1]."""
    lo, hi = arr.min(), arr.max()
    if hi == lo:
        return np.zeros_like(arr, dtype=float)
    return (arr - lo) / (hi - lo)


def style_ax(ax):
    ax.set_facecolor('#111111')
    ax.tick_params(labelsize=5, colors='#888888')
    for spine in ax.spines.values():
        spine.set_edgecolor('#333333')


def main():
    input_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/media/kakl/5F31-E88A")
    out_dir = input_dir.resolve() / "chronos_out"

    csvs = sorted(out_dir.glob("*.csv"))
    if not csvs:
        print(f"Žádné CSV soubory v: {out_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Načítám {len(csvs)} souborů...")

    records = []
    for p in csvs:
        dt = parse_time_from_name(p.stem)
        cols = load_csv(p)
        if not cols or len(next(iter(cols.values()))) == 0:
            continue
        records.append((dt, p.stem, cols))

    records.sort(key=lambda r: r[0] or datetime.min)
    n = len(records)
    date_str = records[0][0].strftime("%Y-%m-%d") if records[0][0] else ""

    # ── Detail: jeden subplot na soubor, všechny metriky normalizované ────────
    cols_count = 6
    rows_count = (n + cols_count - 1) // cols_count
    fig2, axes = plt.subplots(rows_count, cols_count,
                              figsize=(cols_count * 3.5, rows_count * 2.4),
                              facecolor='#1a1a1a')
    axes_flat = axes.flatten() if n > 1 else [axes]

    for i, (dt, stem, cols) in enumerate(records):
        ax2 = axes_flat[i]
        SKIP = 9
        frames = np.arange(SKIP + 1, len(next(iter(cols.values()))) + 1)

        for col_name, data in cols.items():
            if col_name not in COL_COLORS:
                continue
            ax2.plot(frames, normalize(data[SKIP:]), color=COL_COLORS[col_name],
                     linewidth=0.6, alpha=0.85, label=COL_LABELS[col_name])

        label = dt.strftime("%H:%M:%S") if dt else stem[:19]
        ax2.set_title(label, fontsize=7, color='#dddddd', pad=2)
        ax2.set_ylim(-0.05, 1.05)
        ax2.set_yticks([0, 0.5, 1])
        style_ax(ax2)

        # Legenda jen do prvního subplotu
        if i == 0:
            ax2.legend(fontsize=5, loc='upper right',
                       facecolor='#222222', edgecolor='#444444',
                       labelcolor='white', handlelength=1)

    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig2.suptitle(f"Detail — světelné křivky {date_str}  (normalizováno 0–1)",
                  fontsize=12, color='#eeeeee', y=1.01)
    plt.tight_layout()
    out_detail = out_dir / "lightcurves_detail.png"
    plt.savefig(out_detail, dpi=130, facecolor=fig2.get_facecolor(),
                bbox_inches='tight')
    plt.close()
    print(f"Uloženo: {out_detail}")


if __name__ == "__main__":
    main()
