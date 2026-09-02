#!/usr/bin/env python3
"""
plot_lc_efm.py — vykreslí do jednoho grafu jasovou křivku z Chronos RAW
souboru spolu s odpovídajícím úsekem dat z EFM logu. Sdílená časová osa,
jasová křivka na levé ose Y, EFM na pravé. Fázové referenční body EFM
(viz --n-phases/--first-idx) se vykreslí jinou barvou navrch.

Funguje pro oba typy mlýnku — liší se jen počtem period na řádek a pozicí
prvního vzorku v periodě (odkud se odečítá amplituda a polarita), viz
--n-phases/--first-idx:
  OLD mlýnek:            1 perioda/řádek (40 vzorků/řádek), --first-idx 10
  NEW (THUNDERMILL) mlýnek: 3 periody/řádek (~111 vzorků/řádek), --first-idx 16
Perioda (délka jedné fáze) se dopočítá z reálné délky řádku (délka řádku /
--n-phases), ne natvrdo — viz EFM_csv.py / EFM_csv_OLD.py.

Reálný čas snímků RAW souboru se odvodí z časové značky v názvu (jako
u raw2mp4_luma.py / add_efm_strip.py — název odpovídá prostřednímu snímku),
nebo přes --ref-time/--ref-frame. Z EFM logu se vykousne odpovídající
časové okno (stejná rekonstrukce vzorkování jako v add_efm_strip.py).

Šířka grafu (rozsah osy X) je vždy daná celou jasovou křivkou; --start/--end
jen omezí zobrazené okno (přiblížení), nic nepřepočítávají.

Použití:
  python3 plot_lc_efm.py -w SIRKA -l VYSKA [-p] RAW_SOUBOR EFM_LOG [přepínače]

Přepínače:
  -p / --packed        12-bit packed vstup (výchozí: 16-bit)
  -w / --width         Šířka snímku (povinné)
  -l / --length        Výška snímku (povinné)
  --n-phases N         Počet period (fází) na řádek EFM logu (OLD mlýnek: 1,
                        NEW/THUNDERMILL: 3, výchozí: 3)
  --first-idx N        Pořadí (index) prvního vzorku v periodě, od kterého se
                        odečítá amplituda a polarita — fázový referenční bod
                        (OLD: 10, NEW: 16, výchozí: 16)
  --show-fast          Přidá na třetí osu Y "fast" složku EFM waveformu (rozdíl
                        proti předchozí periodě) — zvýrazní rychlé lokální
                        odchylky (výboje), viz EFM_csv_preview_OLD.py
  --frame-us N         µs/snímek (výchozí: 620.090946672179 — Chronos 1.4 @928×928)
  --ref-time T         Absolutní čas (ISO nebo unix timestamp) snímku --ref-frame;
                        od něj se dopočítají časy ostatních snímků. Když není
                        zadáno, použije se čas z názvu souboru (prostřední snímek).
  --ref-frame N        Index snímku, ke kterému se vztahuje --ref-time (výchozí: 0).
  --efm-offset MS      Ruční posun samotných dat z mlýnku (EFM logu) v milisekundách
                        (výchozí: 0) — opraví systematickou chybu hodin mlýnku. EFM
                        log (po téhle opravě) je brán jako důvěryhodný absolutní čas.
  --time-offset MS     Ruční posun kamery/jasové křivky k (opravenému) EFM času
                        v milisekundách (desetinné číslo, výchozí: 0) — použij,
                        pokud hodiny kamery a EFM logeru nejsou synchronizované.
                        Počítá se až od --efm-offset a posouvá jen jasovou křivku,
                        EFM zůstává na svém (opraveném) čase beze změny.
  --start T            Začátek zobrazeného okna (Unix ts nebo ISO) — jen přiblížení,
                        nemění se tím, co se načte/spočítá.
  --end T              Konec zobrazeného okna (Unix ts nebo ISO).

Příklady:
  # NEW (THUNDERMILL) mlýnek — výchozí --n-phases 3 --first-idx 16
  python3 plot_lc_efm.py -w 928 -l 928 -p \\
      "/media/kakl/Seagate Basic/AUTO1/0701_bourka_sobeslav/chronos/2026-07-01_10-33-12_287996-lightning.raw" \\
      "/media/kakl/Seagate Basic/AUTO1/0701_bourka_sobeslav/efm/0701_sobeslav.log"

  # OLD mlýnek
  python3 plot_lc_efm.py -w 928 -l 928 -p --n-phases 1 --first-idx 10 \\
      "/media/kakl/Seagate Basic/AUTO1/0701_bourka_sobeslav/chronos/2026-07-01_10-33-12_287996-lightning.raw" \\
      "/media/kakl/Seagate Basic/AUTO1/0719_bourka_D3/efm/20260719_090456_sobeslav.log"
"""

import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
from pathlib import Path
from datetime import datetime, timezone, timedelta

import raw2mp4_luma as r2m
import add_efm_strip as aes


def _fmt_time_1dp(x, pos=None):
    """HH:MM:SS.d — jen jedna platná cifra za desetinnou tečkou, ať se popisky
    na ose X vejdou mezi ticky a nemusí se naklánět."""
    dt = mdates.num2date(x)
    return dt.strftime('%H:%M:%S') + f'.{dt.microsecond // 100000}'


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('raw_file')
    parser.add_argument('efm_log')
    parser.add_argument('-w', '--width', type=int, required=True, help='Šířka snímku')
    parser.add_argument('-l', '--length', type=int, required=True, help='Výška snímku')
    parser.add_argument('-p', '--packed', action='store_true', help='12-bit packed vstup')
    parser.add_argument('--n-phases', type=int, default=3,
                        help='Počet period (fází) na řádek EFM logu '
                             '(OLD mlýnek: 1, NEW/THUNDERMILL: 3, výchozí: 3).')
    parser.add_argument('--first-idx', type=int, default=16,
                        help='Pořadí (index) prvního vzorku v periodě, od kterého se '
                             'odečítá amplituda a polarita — fázový referenční bod '
                             '(OLD: 10, NEW: 16, výchozí: 16).')
    parser.add_argument('--show-fast', action='store_true',
                        help='Přidá na třetí osu Y "fast" složku EFM waveformu — rozdíl '
                             'proti předchozí periodě (fázově zarovnané), zvýrazní rychlé '
                             'lokální odchylky (výboje) nezávisle na tvaru periody a '
                             'odolně vůči kolísání její délky (viz EFM_csv_preview_OLD.py).')
    parser.add_argument('--frame-us', type=float, default=620.090946672179,
                        help='µs/snímek (výchozí: 620.090946672179)')
    parser.add_argument('--ref-time', default=None,
                        help='Absolutní čas (ISO nebo unix timestamp) snímku --ref-frame.')
    parser.add_argument('--ref-frame', type=int, default=0,
                        help='Index snímku, ke kterému se vztahuje --ref-time (výchozí: 0).')
    parser.add_argument('--efm-offset', type=float, default=0.0,
                        help='Ruční posun samotných dat z mlýnku (EFM logu) v milisekundách '
                             '(výchozí: 0) — opraví systematickou chybu hodin mlýnku. EFM log '
                             '(po téhle opravě) je brán jako důvěryhodný absolutní čas.')
    parser.add_argument('--time-offset', type=float, default=0.0,
                        help='Ruční posun kamery/jasové křivky k (opravenému) EFM času '
                             'v milisekundách (může být desetinné číslo, výchozí: 0) — '
                             'použij, pokud hodiny kamery a EFM logeru nejsou synchronizované. '
                             'Počítá se až od --efm-offset a posouvá jen jasovou křivku.')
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
    lc_log = np.log1p(brightnesses / 65535.0)

    # EFM log (po --efm-offset) je důvěryhodný absolutní čas — --time-offset se
    # počítá od něj a posouvá jen jasovou křivku (kameru), ne EFM
    time_offset_s = args.time_offset / 1000.0  # ms → s
    frame_times = frame_times + time_offset_s
    lc_dt = np.array([datetime.fromtimestamp(t, timezone.utc) for t in frame_times])
    print(f'  čas kamery posunut o {args.time_offset:+.3f} ms k EFM')

    t_start, t_end = frame_times[0], frame_times[-1]

    print(f'EFM log: {efm_path.name}' +
          (f' (posun {args.efm_offset:+.3f} ms)' if args.efm_offset else ''))
    wave_ts, wave, highlight_idx, fast = aes.load_efm_window(
        efm_path, t_start, t_end, args.n_phases, args.first_idx, compute_fast=args.show_fast,
        efm_offset=args.efm_offset / 1000.0)
    print(f'  {len(wave)} vzorků v okně')
    if len(wave) == 0:
        print('  varování: v tomto okně nejsou žádná EFM data — zkontroluj '
              '--time-offset/--efm-offset (hodiny kamery a EFM logeru nemusí být synchronní).',
              file=sys.stderr)
    wave_dt = np.array([datetime.fromtimestamp(t, timezone.utc) for t in wave_ts])

    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax2 = ax1.twinx()
    ax1.set_zorder(ax2.get_zorder() - 1)  # EFM (ax2) v popředí, jasová křivka (ax1) v pozadí
    ax1.patch.set_visible(False)

    ax3 = None
    if args.show_fast and fast is not None:
        ax3 = ax1.twinx()
        ax3.spines['right'].set_position(('outward', 60))

    ax1.plot(lc_dt, lc_log, color='black', alpha=0.5, linewidth=1.2, label='Light intensity (log)')
    ax1.set_xlabel('UTC time')
    ax1.set_ylabel('log1pix(Brightness / 65535)', color='black')
    ax1.tick_params(axis='y', labelcolor='black')
    ax1.grid(True, alpha=0.3)

    ax2.plot(wave_dt, wave, color='tab:blue', linewidth=0.7, label='EFM waveform')
    ax2.set_ylabel('EFM [ADU]', color='tab:blue')
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    if len(highlight_idx) > 0:
        ax2.plot(wave_dt[highlight_idx], wave[highlight_idx],
                 '-', color='red', linewidth=1,
                 label=f'EFM phase (n_phases={args.n_phases}, first_idx={args.first_idx})')

    if ax3 is not None:
        ax3.plot(wave_dt, fast, color='tab:green', linewidth=0.6, alpha=0.7,
                 label='EFM fast (rozdíl proti předchozí periodě)')
        ax3.set_ylabel('EFM fast [ADU]', color='tab:blue')
        ax3.tick_params(axis='y', labelcolor='tab:blue')

    ax1.xaxis.set_major_formatter(FuncFormatter(_fmt_time_1dp))

    #ax1.set_yscale('symlog')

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
    lines3, labels3 = ax3.get_legend_handles_labels() if ax3 is not None else ([], [])
    ax1.legend(lines1 + lines2 + lines3, labels1 + labels2 + labels3, loc='upper right')

    plt.title(f'{raw_path.name}  +  {efm_path.name}')
    fig.tight_layout()
    if ax3 is not None:
        fig.subplots_adjust(right=0.85)  # místo pro odsazenou třetí osu
    plt.show()


if __name__ == '__main__':
    main()
