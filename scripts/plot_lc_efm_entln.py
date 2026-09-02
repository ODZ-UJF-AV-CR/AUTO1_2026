#!/usr/bin/env python3
"""
plot_lc_efm_entln.py — jako plot_lc_efm.py (jasová křivka z Chronos RAW +
EFM waveform na sdílené časové ose), navíc s blesky z ENTLN v časovém
rozsahu grafu. Každý blesk se vykreslí jako svislá čárkovaná čára v čase
úderu plus značka nahoře nad grafem (IC = fialové kolečko, CG- = modrý
blesk, CG+ = červený blesk) s popiskem vzdálenosti od pozice auta
(--car-lat/--car-lon).

ENTLN data se čtou z --entln-dir (výchozí /home/kakl/Downloads/ENTLN),
soubory ve formátu lightning_YYYYMMDD.csv (sloupce type, timestamp,
latitude, longitude, peakcurrent, ...). Načte se den (dny) pokrývající
časové okno grafu, vyfiltruje se na toto okno a na --entln-dist km od
auta.

Funguje pro oba typy EFM mlýnku — liší se jen počtem period na řádek a
pozicí prvního vzorku v periodě (odkud se odečítá amplituda a polarita),
viz --n-phases/--first-idx:
  OLD mlýnek:            1 perioda/řádek (40 vzorků/řádek), --first-idx 10
  NEW (THUNDERMILL) mlýnek: 3 periody/řádek (~111 vzorků/řádek), --first-idx 16

Reálný čas snímků RAW souboru se odvodí z časové značky v názvu (jako
u raw2mp4_luma.py / add_efm_strip.py — název odpovídá prostřednímu snímku),
nebo přes --ref-time/--ref-frame. Z EFM logu se vykousne odpovídající
časové okno (stejná rekonstrukce vzorkování jako v add_efm_strip.py).

Šířka grafu (rozsah osy X) je vždy daná celou jasovou křivkou; --start/--end
jen omezí zobrazené okno (přiblížení), nic nepřepočítávají.

Použití:
  python3 plot_lc_efm_entln.py -w SIRKA -l VYSKA [-p] --car-lat LAT --car-lon LON \\
      RAW_SOUBOR EFM_LOG [přepínače]

Přepínače:
  -p / --packed        12-bit packed vstup (výchozí: 16-bit)
  -w / --width         Šířka snímku (povinné)
  -l / --length        Výška snímku (povinné)
  --car-lat LAT        Zeměpisná šířka pozice auta (povinné) — pro výpočet
                        vzdálenosti bleskù
  --car-lon LON        Zeměpisná délka pozice auta (povinné)
  --entln-dir DIR       Adresář s ENTLN CSV soubory (lightning_YYYYMMDD.csv),
                        výchozí: /home/kakl/Downloads/ENTLN
  --entln-dist KM      Max. vzdálenost blesku od auta pro zobrazení [km]
                        (výchozí: 20)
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
                        (výchozí: 0) — opraví systematickou chybu hodin mlýnku. Časy
                        z ENTLN se tímhle nikdy neposouvají — ty jsou brané jako správné.
  --time-offset MS     Ruční posun kamery/jasové křivky k (opravenému) EFM času
                        v milisekundách (desetinné číslo, výchozí: 0) — použij,
                        pokud hodiny kamery a EFM logeru nejsou synchronizované.
                        Počítá se až od --efm-offset a posouvá jen jasovou křivku
                        (a tedy i zobrazené okno/ENTLN dotaz, viz --start/--end).
  --start T            Začátek zobrazeného okna (Unix ts nebo ISO) — jen přiblížení,
                        nemění se tím, co se načte/spočítá.
  --end T              Konec zobrazeného okna (Unix ts nebo ISO).

Příklad:
  python3 plot_lc_efm_entln.py -w 928 -l 928 -p \\
      --car-lat 50.5273111 --car-lon 13.9951886 \\
      "/media/kakl/Seagate Basic/AUTO1/0701_bourka_sobeslav/chronos/2026-07-01_10-33-12_287996-lightning.raw" \\
      "/media/kakl/Seagate Basic/AUTO1/0701_bourka_sobeslav/efm/0701_sobeslav.log"
"""

import os
import sys
import csv
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.transforms as mtransforms
from matplotlib.lines import Line2D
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


def haversine_km(lat1, lon1, lat2, lon2):
    """Vzdálenost mezi (lat1,lon1) a poli (lat2,lon2) po povrchu Země [km]."""
    R = 6371.0
    lat1r, lon1r = np.radians(lat1), np.radians(lon1)
    lat2r, lon2r = np.radians(lat2), np.radians(lon2)
    dlat = lat2r - lat1r
    dlon = lon2r - lon1r
    a = np.sin(dlat / 2)**2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def load_entln_window(entln_dir, t_start_dt, t_end_dt, car_lat, car_lon, max_dist_km):
    """
    Načte ENTLN blesky (lightning_YYYYMMDD.csv v entln_dir) pro den(dny)
    pokrývající [t_start_dt, t_end_dt] (UTC datetime), vyfiltruje na toto
    okno a na max_dist_km od (car_lat, car_lon). Vrátí seznam dictů
    {'dt', 'type', 'peakcurrent', 'dist_km'} seřazený podle času.
    """
    dates = set()
    d = t_start_dt.date()
    while d <= t_end_dt.date():
        dates.add(d)
        d += timedelta(days=1)

    events = []
    for date in sorted(dates):
        pattern = os.path.join(entln_dir, f'lightning_{date.strftime("%Y%m%d")}*.csv')
        matches = sorted(glob.glob(pattern))
        if not matches:
            print(f'  varování: ENTLN soubor pro {date} nenalezen ({pattern})', file=sys.stderr)
            continue
        fname = matches[0]
        print(f'ENTLN: {fname}')
        with open(fname, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    ev_dt = datetime.fromisoformat(row['timestamp'].strip()).replace(tzinfo=timezone.utc)
                except (ValueError, KeyError):
                    continue
                if ev_dt < t_start_dt or ev_dt > t_end_dt:
                    continue
                try:
                    lat = float(row['latitude'])
                    lon = float(row['longitude'])
                    ev_type = int(row['type'])
                    peakcurrent = float(row['peakcurrent'])
                except (ValueError, KeyError):
                    continue
                dist_km = haversine_km(car_lat, car_lon, lat, lon)
                if dist_km > max_dist_km:
                    continue
                events.append({'dt': ev_dt, 'type': ev_type,
                               'peakcurrent': peakcurrent, 'dist_km': dist_km})

    events.sort(key=lambda e: e['dt'])
    return events


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('raw_file')
    parser.add_argument('efm_log')
    parser.add_argument('-w', '--width', type=int, required=True, help='Šířka snímku')
    parser.add_argument('-l', '--length', type=int, required=True, help='Výška snímku')
    parser.add_argument('-p', '--packed', action='store_true', help='12-bit packed vstup')
    parser.add_argument('--car-lat', type=float, required=True,
                        help='Zeměpisná šířka pozice auta (pro vzdálenost bleskù).')
    parser.add_argument('--car-lon', type=float, required=True,
                        help='Zeměpisná délka pozice auta.')
    parser.add_argument('--entln-dir', default='/home/kakl/Downloads/ENTLN',
                        help='Adresář s ENTLN CSV soubory (lightning_YYYYMMDD.csv), '
                             'výchozí: /home/kakl/Downloads/ENTLN.')
    parser.add_argument('--entln-dist', type=float, default=20.0,
                        help='Max. vzdálenost blesku od auta pro zobrazení [km] (výchozí: 20).')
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
                             '(výchozí: 0) — opraví systematickou chybu hodin mlýnku. Časy '
                             'z ENTLN se tímhle nikdy neposouvají — ty jsou brané jako správné.')
    parser.add_argument('--time-offset', type=float, default=0.0,
                        help='Ruční posun kamery/jasové křivky v milisekundách (může být '
                             'desetinné číslo, výchozí: 0) — použij, pokud hodiny kamery '
                             'a EFM logeru nejsou synchronizované. Počítá se až od '
                             '(--efm-offset opraveného) EFM času a posouvá jen jasovou '
                             'křivku — EFM ani ENTLN se tímhle neposouvají.')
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

    print(f'Auto: {args.car_lat:.6f}, {args.car_lon:.6f}')

    print(f'RAW: {raw_path.name}')
    brightnesses, _, n_frames = r2m.first_pass(raw_path, width, height, packed, need_background=False)
    print(f'  {n_frames} snímků')

    offsets = (np.arange(n_frames) - n_frames / 2) * frame_us * 1e-6
    frame_times = np.array([(base_dt + timedelta(seconds=float(o))).timestamp() for o in offsets])
    lc_log = np.log1p(brightnesses / 65535.0)

    # EFM log (po --efm-offset) je důvěryhodný absolutní čas — --time-offset se
    # počítá od něj a posouvá jen jasovou křivku (kameru), ne EFM ani ENTLN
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

    # zobrazené okno grafu — respektuje --start/--end (jinak celá jasová křivka);
    # skutečný, neposunutý čas, stejná osa jako lc_dt
    disp_start_dt = aes.parse_time_arg(args.start) if args.start is not None else lc_dt[0]
    disp_end_dt = aes.parse_time_arg(args.end) if args.end is not None else lc_dt[-1]

    # ENTLN blesky — jen v zobrazeném okně (jinak by se vykreslily mimo graf)
    entln_events = load_entln_window(
        args.entln_dir, disp_start_dt, disp_end_dt, args.car_lat, args.car_lon, args.entln_dist)
    print(f'  {len(entln_events)} bleskù do {args.entln_dist:.0f} km od auta v zobrazeném okně')

    plt.rcParams.update({'font.size': plt.rcParams['font.size'] * 1.2})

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

    # střední hodnota průběhů v zobrazeném okně — vodorovná čárkovaná čára
    lc_mask = (lc_dt >= disp_start_dt) & (lc_dt <= disp_end_dt)
    if lc_mask.any():
        ax1.axhline(lc_log[lc_mask].mean(), color='black', alpha=0.4, linewidth=1,
                    linestyle='--', zorder=30)
    wave_mask = (wave_dt >= disp_start_dt) & (wave_dt <= disp_end_dt)
    if wave_mask.any():
        ax2.axhline(wave[wave_mask].mean(), color='tab:blue', alpha=0.5, linewidth=1,
                    linestyle='--', zorder=30)
    if ax3 is not None and wave_mask.any():
        ax3.axhline(fast[wave_mask].mean(), color='tab:green', alpha=0.5, linewidth=1,
                    linestyle='--', zorder=30)

    # ENTLN blesky — svislá čára v čase úderu + značka nad grafem s popiskem
    # vzdálenosti od auta (IC = fialové kolečko, CG- = modrý blesk, CG+ = červený blesk)
    ic_n = cgn_n = cgp_n = 0
    if entln_events:
        blend = mtransforms.blended_transform_factory(ax1.transData, ax1.transAxes)
        for ev in entln_events:
            if ev['type'] == 1:
                color, marker, ms = 'purple', 'o', 8
                ic_n += 1
            else:
                if ev['peakcurrent'] < 0:
                    color = 'blue'
                    cgn_n += 1
                else:
                    color = 'red'
                    cgp_n += 1
                marker, ms = '$⚡$', 14
            ax1.axvline(ev['dt'], color=color, alpha=0.35, linewidth=1, linestyle='--', zorder=40)
            ax1.plot(ev['dt'], 1.0, marker=marker, color=color, markersize=ms,
                     markerfacecolor='none' if marker == 'o' else color,
                     transform=blend, clip_on=False, zorder=97)
            ax1.text(ev['dt'], 1.03, f'{ev["dist_km"]:.1f} km', transform=blend,
                     #fontsize=15, 
                     color=color, ha='center', va='bottom',
                     rotation=90, zorder=98)

    ax1.xaxis.set_major_formatter(FuncFormatter(_fmt_time_1dp))

    #ax1.set_yscale('symlog')

    # šířka grafu = celá jasová křivka; --start/--end jen přiblíží zobrazení
    # (stejné disp_start_dt/disp_end_dt jako u ENTLN výše)
    ax1.set_xlim(disp_start_dt, disp_end_dt)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    lines3, labels3 = ax3.get_legend_handles_labels() if ax3 is not None else ([], [])
    entln_legend = []
    if ic_n:
        entln_legend.append(Line2D([0], [0], marker='o', color='purple', lw=0,
                                   markerfacecolor='none', markeredgewidth=1.5,
                                   markersize=8, label=f'ENTLN IC ({ic_n})'))
    if cgn_n:
        entln_legend.append(Line2D([0], [0], marker='$⚡$', color='blue', lw=0,
                                   markersize=12, label=f'ENTLN CG- ({cgn_n})'))
    if cgp_n:
        entln_legend.append(Line2D([0], [0], marker='$⚡$', color='red', lw=0,
                                   markersize=12, label=f'ENTLN CG+ ({cgp_n})'))
    ax1.legend(lines1 + lines2 + lines3 + entln_legend,
              labels1 + labels2 + labels3 + [h.get_label() for h in entln_legend],
              loc='upper left', framealpha=0.5)

    #plt.title(f'{raw_path.name}  +  {efm_path.name}')
    print(f'{raw_path.name}  +  {efm_path.name}')
    fig.tight_layout()
    if ax3 is not None:
        fig.subplots_adjust(right=0.85)  # místo pro odsazenou třetí osu
    plt.show()


if __name__ == '__main__':
    main()
