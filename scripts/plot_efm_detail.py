#!/usr/bin/env python3
"""
plot_efm_detail.py — vykreslí pouze detail EFM waveformu z logu mezi časy
zadanými přes --start/--end. Bez jasové křivky, RAW soubor se vůbec nečte.

Příkazová řádka je kompatibilní s plot_lc_efm.py (lze jen přepsat název
skriptu); přepínače související s kamerou/RAW (-w, -l, -p, --frame-us,
--ref-time, --ref-frame, --time-offset) se přijmou, ale ignorují.
Fázové referenční body EFM (--n-phases/--first-idx) se vykreslí červeně.

Použití:
  python3 plot_efm_detail.py --start T --end T [-p ...] RAW_SOUBOR EFM_LOG [přepínače]

Příklad:
  python3 plot_efm_detail.py --start "2026-07-19 10:21:00.9" --end "2026-07-19 10:21:01.1" \\
      --n-phases 1 --first-idx 10 \\
      2026-07-19_10-21-00_763555-lightning.raw 20260719_093434_sobeslav.log
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
from pathlib import Path
from datetime import datetime, timezone

import add_efm_strip as aes


def _fmt_time(x, pos=None):
    dt = mdates.num2date(x)
    return dt.strftime('%H:%M:%S') + f'.{dt.microsecond // 1000:03d}'


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('raw_file', help='(ignorováno, kompatibilita s plot_lc_efm.py)')
    parser.add_argument('efm_log')
    parser.add_argument('--start', required=True, help='Začátek okna (Unix ts nebo ISO)')
    parser.add_argument('--end', required=True, help='Konec okna (Unix ts nebo ISO)')
    parser.add_argument('--n-phases', type=int, default=3,
                        help='Počet period na řádek EFM logu (OLD: 1, NEW: 3, výchozí: 3)')
    parser.add_argument('--first-idx', type=int, default=16,
                        help='Index prvního vzorku v periodě (OLD: 10, NEW: 16, výchozí: 16)')
    parser.add_argument('--show-fast', action='store_true',
                        help='Přidá na třetí osu "fast" složku EFM waveformu')
    parser.add_argument('--efm-offset', type=float, default=0.0,
                        help='Posun dat z mlýnku v ms (výchozí: 0)')
    # přijato kvůli kompatibilitě, nepoužito
    parser.add_argument('-w', '--width', type=int)
    parser.add_argument('-l', '--length', type=int)
    parser.add_argument('-p', '--packed', action='store_true')
    parser.add_argument('--frame-us', type=float)
    parser.add_argument('--ref-time')
    parser.add_argument('--ref-frame', type=int)
    parser.add_argument('--time-offset', type=float, default=0.0)
    args = parser.parse_args()

    efm_path = Path(args.efm_log)
    t_start = aes.parse_time_arg(args.start).timestamp()
    t_end = aes.parse_time_arg(args.end).timestamp()
    if t_end <= t_start:
        parser.error('--end musí být později než --start')

    print(f'EFM log: {efm_path.name}' +
          (f' (posun {args.efm_offset:+.3f} ms)' if args.efm_offset else ''))
    wave_ts, wave, highlight_idx, fast = aes.load_efm_window(
        efm_path, t_start, t_end, args.n_phases, args.first_idx, compute_fast=args.show_fast,
        efm_offset=args.efm_offset / 1000.0)
    print(f'  {len(wave)} vzorků v okně')
    if len(wave) == 0:
        parser.exit(1, 'chyba: v zadaném okně nejsou žádná EFM data — zkontroluj '
                       '--start/--end/--efm-offset.\n')
    wave_dt = np.array([datetime.fromtimestamp(t, timezone.utc) for t in wave_ts])

    fig, ax1 = plt.subplots(figsize=(8, 8))
    ax1.plot(wave_dt, wave, color='tab:blue', linewidth=0.8, label='EFM waveform')
    if len(highlight_idx) > 0:
        ax1.plot(wave_dt[highlight_idx], wave[highlight_idx], '-', color='red', linewidth=1,
                 label='EFM phase')
    ax1.set_xlabel('UTC time')
    ax1.set_ylabel('EFM [ADU]', color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(FuncFormatter(_fmt_time))
    ax1.set_xlim(aes.parse_time_arg(args.start), aes.parse_time_arg(args.end))

    handles, labels = ax1.get_legend_handles_labels()
    if args.show_fast and fast is not None:
        ax3 = ax1.twinx()
        ax3.plot(wave_dt, fast, color='tab:green', linewidth=0.6, alpha=0.7,
                 label='EFM fast (rozdíl proti předchozí periodě)')
        ax3.set_ylabel('EFM fast [ADU]', color='tab:green')
        ax3.tick_params(axis='y', labelcolor='tab:green')
        h3, l3 = ax3.get_legend_handles_labels()
        handles, labels = handles + h3, labels + l3
    ax1.legend(handles, labels, loc='upper right')

    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
