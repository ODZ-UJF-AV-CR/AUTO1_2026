#!/usr/bin/env python3
"""
plot_lc_efm_OLD.py — vykreslí do jednoho grafu jasovou křivku z Chronos RAW
souboru spolu s odpovídajícím úsekem dat z EFM logu ze staršího typu
mlýnku (OLD). Sdílená časová osa, jasová křivka na levé ose Y, EFM na
pravé. Fázový referenční bod EFM (viz EFM_csv_OLD.py) se vykreslí jinou
barvou navrch.

OLD mlýnek má 1 periodu na řádek (40 vzorků/řádek) — na rozdíl od
novějšího typu, viz plot_lc_efm.py (3 periody/řádek).

Reálný čas snímků RAW souboru se odvodí z časové značky v názvu (jako
u raw2mp4_luma.py / add_efm_strip.py — název odpovídá prostřednímu snímku),
nebo přes --ref-time/--ref-frame. Z EFM logu se vykousne odpovídající
časové okno (stejná rekonstrukce vzorkování jako v add_efm_strip.py).

Šířka grafu (rozsah osy X) je vždy daná celou jasovou křivkou; --start/--end
jen omezí zobrazené okno (přiblížení), nic nepřepočítávají.

Použití:
  python3 plot_lc_efm_OLD.py -w SIRKA -l VYSKA [-p] RAW_SOUBOR EFM_LOG [přepínače]

Přepínače:
  -p / --packed        12-bit packed vstup (výchozí: 16-bit)
  -w / --width         Šířka snímku (povinné)
  -l / --length        Výška snímku (povinné)
  --frame-us N         µs/snímek (výchozí: 620.090946672179 — Chronos 1.4 @928×928)
  --ref-time T         Absolutní čas (ISO nebo unix timestamp) snímku --ref-frame;
                        od něj se dopočítají časy ostatních snímků. Když není
                        zadáno, použije se čas z názvu souboru (prostřední snímek).
  --ref-frame N        Index snímku, ke kterému se vztahuje --ref-time (výchozí: 0).
  --time-offset MS     Ruční posun EFM křivky v milisekundách (desetinné číslo,
                        výchozí: 0) — použij, pokud hodiny kamery a EFM logeru
                        nejsou synchronizované.
  --start T            Začátek zobrazeného okna (Unix ts nebo ISO) — jen přiblížení,
                        nemění se tím, co se načte/spočítá.
  --end T              Konec zobrazeného okna (Unix ts nebo ISO).

Příklad:
  python3 plot_lc_efm_OLD.py -w 928 -l 928 -p \\
      "/media/kakl/Seagate Basic/AUTO1/0701_bourka_sobeslav/chronos/2026-07-01_10-33-12_287996-lightning.raw" \\
      "/media/kakl/Seagate Basic/AUTO1/0719_bourka_D3/efm/20260719_090456_sobeslav.log"
"""

import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from datetime import datetime, timezone, timedelta

import raw2mp4_luma as r2m
import add_efm_strip as aes

# OLD mlýnek: 1 perioda/řádek (viz EFM_csv_OLD.py)
PHASE_INDICES = [10]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('raw_file')
    parser.add_argument('efm_log')
    parser.add_argument('-w', '--width', type=int, required=True, help='Šířka snímku')
    parser.add_argument('-l', '--length', type=int, required=True, help='Výška snímku')
    parser.add_argument('-p', '--packed', action='store_true', help='12-bit packed vstup')
    parser.add_argument('--frame-us', type=float, default=620.090946672179,
                        help='µs/snímek (výchozí: 620.090946672179)')
    parser.add_argument('--ref-time', default=None,
                        help='Absolutní čas (ISO nebo unix timestamp) snímku --ref-frame.')
    parser.add_argument('--ref-frame', type=int, default=0,
                        help='Index snímku, ke kterému se vztahuje --ref-time (výchozí: 0).')
    parser.add_argument('--time-offset', type=float, default=0.0,
                        help='Ruční posun EFM křivky v milisekundách (může být desetinné '
                             'číslo, výchozí: 0) — použij, pokud hodiny kamery a EFM logeru '
                             'nejsou synchronizované.')
    parser.add_argument('--start', default=None,
                        help='Začátek zobrazeného okna (Unix ts nebo ISO) — jen přiblížení.')
    parser.add_argument('--end', default=None,
                        help='Konec zobrazeného okna (Unix ts nebo ISO) — jen přiblížení.')
    args = parser.parse_args()

    raw_path = Path(args.raw_file)
    efm_path = Path(args.efm_log)
    width, height, packed = args.width, args.length, args.packed
    frame_us = args.frame_us

    frame_bytes = width * height * 3 // 2 if packed else width * height * 2
    n_frames_est = raw_path.stat().st_size // frame_bytes

    if args.ref_time is not None:
        ref_dt = aes.parse_time_arg(args.ref_time)
        frame0_dt = ref_dt - timedelta(seconds=args.ref_frame * frame_us * 1e-6)
        base_dt = frame0_dt + timedelta(seconds=(n_frames_est / 2) * frame_us * 1e-6)
        print(f'Referenční čas: snímek {args.ref_frame} = {ref_dt.isoformat()}')
    else:
        base_dt = aes.parse_filename_time(raw_path.stem)
        if base_dt is None:
            print(f'Chyba: z názvu souboru "{raw_path.name}" se nepodařilo rozparsovat čas '
                  f'a --ref-time nebylo zadáno.', file=sys.stderr)
            sys.exit(1)

    print(f'RAW: {raw_path.name}')
    brightnesses, _, n_frames = r2m.first_pass(raw_path, width, height, packed, need_background=False)
    print(f'  {n_frames} snímků')

    offsets = (np.arange(n_frames) - n_frames / 2) * frame_us * 1e-6
    frame_times = np.array([(base_dt + timedelta(seconds=float(o))).timestamp() for o in offsets])
    lc_dt = np.array([datetime.fromtimestamp(t, timezone.utc) for t in frame_times])
    lc_log = np.log1p(brightnesses / 65535.0)

    time_offset_s = args.time_offset / 1000.0  # ms → s

    t_start = frame_times[0] + time_offset_s
    t_end = frame_times[-1] + time_offset_s
    print(f'  časové okno EFM (posun {args.time_offset:+.3f} ms): '
          f'{datetime.fromtimestamp(t_start, timezone.utc)} – '
          f'{datetime.fromtimestamp(t_end, timezone.utc)} UTC')

    print(f'EFM log: {efm_path.name}')
    wave_ts, wave, highlight_idx = aes.load_efm_window(efm_path, t_start, t_end, PHASE_INDICES)
    print(f'  {len(wave)} vzorků v okně')
    if len(wave) == 0:
        print('  varování: v tomto okně nejsou žádná EFM data — zkontroluj '
              '--time-offset (hodiny kamery a EFM logeru nemusí být synchronní).',
              file=sys.stderr)
    # vykreslí se posunuté zpět o time_offset, aby se zarovnalo na (nezměněnou) osu jasové křivky
    wave_dt = np.array([datetime.fromtimestamp(t - time_offset_s, timezone.utc) for t in wave_ts])

    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax2 = ax1.twinx()
    ax1.set_zorder(ax2.get_zorder() - 1)  # EFM (ax2) v popředí, jasová křivka (ax1) v pozadí
    ax1.patch.set_visible(False)

    ax1.plot(lc_dt, lc_log, color='gray', alpha=0.5, linewidth=1.2, label='Light intensity (log)')
    ax1.set_xlabel('UTC time')
    ax1.set_ylabel('log1pix(Brightness / 65535)', color='gray')
    ax1.tick_params(axis='y', labelcolor='gray')
    ax1.grid(True, alpha=0.3)

    ax2.plot(wave_dt, wave, color='tab:red', linewidth=0.7, label='EFM waveform')
    ax2.set_ylabel('EFM [ADU]', color='tab:red')
    ax2.tick_params(axis='y', labelcolor='tab:red')
    if len(highlight_idx) > 0:
        ax2.plot(wave_dt[highlight_idx], wave[highlight_idx],
                 '-', color='black', linewidth=1,
                 label=f'EFM phase (idx={PHASE_INDICES})')

    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S.%f'))
    fig.autofmt_xdate()

    # šířka grafu = celá jasová křivka; --start/--end jen přiblíží zobrazení
    ax1.set_xlim(lc_dt[0], lc_dt[-1])
    if args.start is not None or args.end is not None:
        xmin, xmax = ax1.get_xlim()
        if args.start is not None:
            xmin = mdates.date2num(aes.parse_time_arg(args.start))
        if args.end is not None:
            xmax = mdates.date2num(aes.parse_time_arg(args.end))
        ax1.set_xlim(xmin, xmax)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    plt.title(f'{raw_path.name}  +  {efm_path.name}')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
