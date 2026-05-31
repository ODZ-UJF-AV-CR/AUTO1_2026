#!/usr/bin/env python3
"""
Světelné křivky ze všech CSV souborů v chronos_out/.

Každá křivka = jeden Chronos záznam, normalizovaná na procentuální odchylku
od vlastního průměru, aby byly blesky viditelné i přes různé expozice.

Použití:
  python3 plot_lightcurves.py [/cesta/ke/slozce]

Výstup: <slozka>/chronos_out/lightcurves.png
"""

import os
import sys
import csv
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from datetime import datetime


def load_csv(path: Path) -> np.ndarray:
    vals = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # přeskočit hlavičku
        for row in reader:
            vals.append(float(row[1]))
    return np.array(vals)


def parse_time_from_name(stem: str) -> datetime | None:
    m = re.match(r'(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})', stem)
    if m:
        return datetime(int(m[1]), int(m[2]), int(m[3]),
                        int(m[4]), int(m[5]), int(m[6]))
    return None


def main():
    input_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/media/kakl/5F31-E88A")
    out_dir = input_dir.resolve() / "chronos_out"

    csvs = sorted(out_dir.glob("*.csv"))
    if not csvs:
        print(f"Žádné CSV soubory v: {out_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Načítám {len(csvs)} souborů...")

    # Načíst data a seřadit podle času v názvu
    records = []
    for p in csvs:
        dt = parse_time_from_name(p.stem)
        data = load_csv(p)
        if len(data) == 0:
            continue
        records.append((dt, p.stem, data))

    records.sort(key=lambda r: r[0] or datetime.min)
    n = len(records)

    # Barevná mapa: čas záznamu → barva
    cmap = cm.plasma
    colors = [cmap(i / max(n - 1, 1)) for i in range(n)]

    # ── Hlavní graf: všechny křivky ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(16, 7))

    for i, (dt, stem, data) in enumerate(records):
        mean = data.mean()
        if mean == 0:
            continue
        rel = (data - mean) / mean * 100  # procentuální odchylka

        frames = np.arange(1, len(data) + 1)
        label = dt.strftime("%H:%M:%S") if dt else stem
        ax.plot(frames, rel, color=colors[i], linewidth=0.5, alpha=0.7, label=label)

    ax.axhline(0, color='white', linewidth=0.4, linestyle='--', alpha=0.4)
    ax.set_yscale('symlog', linthresh=1)
    ax.set_xlabel("Snímek", fontsize=11)
    ax.set_ylabel("Odchylka od průměru (%) — symlog", fontsize=11)

    date_str = records[0][0].strftime("%Y-%m-%d") if records[0][0] else ""
    ax.set_title(f"Světelné křivky Chronos — {date_str}  ({n} záznamů)", fontsize=13)
    ax.set_facecolor('#111111')
    fig.patch.set_facecolor('#1a1a1a')
    ax.tick_params(colors='#cccccc')
    ax.xaxis.label.set_color('#cccccc')
    ax.yaxis.label.set_color('#cccccc')
    ax.title.set_color('#eeeeee')
    for spine in ax.spines.values():
        spine.set_edgecolor('#444444')

    # Barevná legenda (colorbar místo položkové legendy — 47 položek by bylo moc)
    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=plt.Normalize(vmin=0, vmax=n - 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.01)
    tick_indices = np.linspace(0, n - 1, min(n, 10), dtype=int)
    cbar.set_ticks(tick_indices)
    cbar.set_ticklabels([records[i][0].strftime("%H:%M") if records[i][0] else str(i)
                         for i in tick_indices])
    cbar.set_label("Čas záznamu (UTC)", color='#cccccc', fontsize=9)
    cbar.ax.yaxis.set_tick_params(color='#cccccc')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#cccccc')

    plt.tight_layout()
    out_path = out_dir / "lightcurves.png"
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"Uloženo: {out_path}")

    # ── Detail: každá křivka zvlášť (mřížka náhledů) ─────────────────────
    cols = 6
    rows = (n + cols - 1) // cols
    fig2, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 2.2),
                              facecolor='#1a1a1a')
    axes_flat = axes.flatten() if n > 1 else [axes]

    for i, (dt, stem, data) in enumerate(records):
        ax2 = axes_flat[i]
        mean = data.mean()
        rel = (data - mean) / mean * 100 if mean else data
        ax2.plot(np.arange(1, len(data) + 1), rel,
                 color=colors[i], linewidth=0.6)
        ax2.axhline(0, color='#555555', linewidth=0.4)
        ax2.set_yscale('symlog', linthresh=1)
        label = dt.strftime("%H:%M:%S") if dt else stem[:19]
        ax2.set_title(label, fontsize=7, color='#dddddd', pad=2)
        ax2.set_facecolor('#111111')
        ax2.tick_params(labelsize=5, colors='#888888')
        for spine in ax2.spines.values():
            spine.set_edgecolor('#333333')

    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig2.suptitle(f"Detail — světelné křivky {date_str}", fontsize=12,
                  color='#eeeeee', y=1.01)
    plt.tight_layout()
    out_detail = out_dir / "lightcurves_detail.png"
    plt.savefig(out_detail, dpi=130, facecolor=fig2.get_facecolor(),
                bbox_inches='tight')
    plt.close()
    print(f"Uloženo: {out_detail}")


if __name__ == "__main__":
    main()
