#!/usr/bin/env python3
"""
plot_efm_envelope_entln.py — přehledový graf delšího časového úseku: obálka
EFM (fázové referenční body waveformu, "EFM phase") a blesky z ENTLN jako
body, jejichž svislá poloha (pravá osa) je vzdálenost od auta.

Nepotřebuje RAW soubor z kamery. Časová osa EFM se rekonstruuje stejně jako
v add_efm_strip.load_efm_window (lineární fit počtu přijatých vzorků proti
časové značce řádku), fázový bod je vzorek --first-idx v každé z --n-phases
period na řádek.

Použití:
  python3 plot_efm_envelope_entln.py EFM_LOG --start T --end T \\
      --car-lat LAT --car-lon LON [přepínače]

Příklad:
  python3 plot_efm_envelope_entln.py \\
      AUTO1/0521_velemin/EFM_THUNDERMILL01log_20250521_102432_UTC.csv \\
      --start "2025-05-21 10:25" --end "2025-05-21 11:00" \\
      --car-lat 50.5273111 --car-lon 13.9951886 \\
      --n-phases 3 --first-idx 15 --efm-offset -45
"""

import os
import sys
import csv
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from datetime import datetime, timezone, timedelta


def parse_time(s):
    """Unix timestamp nebo ISO čas (bez zóny = UTC) → aware datetime v UTC."""
    try:
        return datetime.fromtimestamp(float(s), timezone.utc)
    except ValueError:
        dt = datetime.fromisoformat(s.strip())
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(a))


def load_efm(log_path, t_start, t_end, n_phases, first_idx, efm_offset, fit_margin=30.0):
    """
    Vrátí (wave_ts, wave, phase_idx) — časy [unix s] a hodnoty všech vzorků
    v [t_start, t_end] a indexy fázových referenčních bodů do wave.

    Vzorky se umístí na ekvidistantní osu z lineárního fitu počtu přijatých
    vzorků proti časové značce řádku (jitter značek se zprůměruje). Fit běží
    přes okno rozšířené o fit_margin [s] na obě strany, aby byl přesný i
    pro krátká okna.
    """
    ts, row_samples = [], []
    with open(log_path, newline='') as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            try:
                t = float(row[0]) + efm_offset
            except ValueError:
                continue
            if not (t_start - fit_margin <= t <= t_end + fit_margin):
                continue
            try:
                samples = [float(x) for x in row[1:]]
            except ValueError:
                continue
            ts.append(t)
            row_samples.append(samples)
    if not ts:
        return np.array([]), np.array([]), np.array([], dtype=int)

    ts = np.array(ts)
    row_lens = np.array([len(s) for s in row_samples])
    row_offset = np.concatenate([[0], np.cumsum(row_lens)])[:-1]
    cum_end = row_offset + row_lens
    if len(ts) > 1:
        dt, t0 = np.polyfit(cum_end, ts, 1)
    else:
        dt, t0 = 1e-3, ts[0]

    wave = np.concatenate(row_samples)
    wave_ts = t0 + dt * np.arange(1, len(wave) + 1)
    phase_idx = np.array([row_offset[i] + first_idx + k * (row_lens[i] // n_phases)
                          for i in range(len(ts)) for k in range(n_phases)
                          if first_idx + k * (row_lens[i] // n_phases) < row_lens[i]], dtype=int)

    keep = (wave_ts >= t_start) & (wave_ts <= t_end)
    new_index = np.cumsum(keep) - 1
    phase_idx = new_index[phase_idx[keep[phase_idx]]]
    return wave_ts[keep], wave[keep], phase_idx


def load_efm_phase(log_path, t_start, t_end, n_phases, first_idx, efm_offset, fit_margin=30.0):
    """Vrátí (časy [unix s], hodnoty) fázových referenčních bodů v [t_start, t_end]."""
    wave_ts, wave, idx = load_efm(log_path, t_start, t_end, n_phases, first_idx,
                                  efm_offset, fit_margin)
    return wave_ts[idx], wave[idx]


def load_entln(entln_dir, t_start_dt, t_end_dt, car_lat, car_lon, max_dist_km):
    events = []
    d = t_start_dt.date()
    while d <= t_end_dt.date():
        pattern = os.path.join(entln_dir, f'lightning_{d.strftime("%Y%m%d")}*.csv')
        matches = sorted(glob.glob(pattern))
        d += timedelta(days=1)
        if not matches:
            print(f'  varování: ENTLN soubor nenalezen ({pattern})', file=sys.stderr)
            continue
        print(f'ENTLN: {matches[0]}')
        with open(matches[0], newline='') as f:
            for row in csv.DictReader(f):
                try:
                    ev_dt = datetime.fromisoformat(row['timestamp'].strip()).replace(tzinfo=timezone.utc)
                    if not (t_start_dt <= ev_dt <= t_end_dt):
                        continue
                    lat, lon = float(row['latitude']), float(row['longitude'])
                    ev_type, peak = int(row['type']), float(row['peakcurrent'])
                except (ValueError, KeyError):
                    continue
                dist = haversine_km(car_lat, car_lon, lat, lon)
                if dist <= max_dist_km:
                    events.append((ev_dt, ev_type, peak, dist))
    events.sort()
    return events


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('efm_log')
    p.add_argument('--start', required=True, help='Začátek okna (Unix ts nebo ISO, UTC).')
    p.add_argument('--end', required=True, help='Konec okna (Unix ts nebo ISO, UTC).')
    p.add_argument('--car-lat', type=float, required=True)
    p.add_argument('--car-lon', type=float, required=True)
    p.add_argument('--entln-dir', default='/home/kakl/Downloads/ENTLN')
    p.add_argument('--entln-dist', type=float, default=20.0,
                   help='Max. vzdálenost blesku od auta [km] (výchozí: 20).')
    p.add_argument('--n-phases', type=int, default=3,
                   help='Period na řádek EFM logu (OLD: 1, THUNDERMILL: 3).')
    p.add_argument('--first-idx', type=int, default=16,
                   help='Index fázového referenčního vzorku v periodě.')
    p.add_argument('--efm-offset', type=float, default=0.0,
                   help='Posun času EFM logu [ms].')
    p.add_argument('-o', '--output', default=None,
                   help='Uložit graf do souboru místo zobrazení okna.')
    args = p.parse_args()

    start_dt, end_dt = parse_time(args.start), parse_time(args.end)

    print(f'EFM log: {args.efm_log}')
    phase_ts, phase = load_efm_phase(args.efm_log, start_dt.timestamp(), end_dt.timestamp(),
                                     args.n_phases, args.first_idx, args.efm_offset / 1000.0)
    print(f'  {len(phase)} fázových bodů v okně')
    phase_dt = [datetime.fromtimestamp(t, timezone.utc) for t in phase_ts]

    events = load_entln(args.entln_dir, start_dt, end_dt,
                        args.car_lat, args.car_lon, args.entln_dist)
    print(f'  {len(events)} blesků do {args.entln_dist:g} km')

    plt.rcParams.update({'font.size': plt.rcParams['font.size'] * 1.2})
    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax2 = ax1.twinx()

    ax1.plot(phase_dt, phase, color='red', linewidth=1,
             label=f'EFM phase (n_phases={args.n_phases}, first_idx={args.first_idx})')
    ax1.set_ylabel('EFM [ADU]')
    ax1.set_xlabel('UTC time')
    ax1.grid(True, alpha=0.3)

    styles = {'IC':  dict(marker='o', color='purple', mfc='none'),
              'CG-': dict(marker='$⚡$', color='blue', mfc='blue'),
              'CG+': dict(marker='$⚡$', color='red', mfc='red')}
    counts = dict.fromkeys(styles, 0)
    for ev_dt, ev_type, peak, dist in events:
        key = 'IC' if ev_type == 1 else ('CG-' if peak < 0 else 'CG+')
        counts[key] += 1
        st = styles[key]
        ax2.plot(ev_dt, dist, marker=st['marker'], color=st['color'],
                 markerfacecolor=st['mfc'], markersize=8 if key == 'IC' else 14,
                 linestyle='none')
    ax2.set_ylabel('ENTLN distance from car [km]')
    ax2.set_ylim(0, args.entln_dist)

    ax1.set_xlim(start_dt, end_dt)
    if (end_dt - start_dt).total_seconds() > 120:
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M', tz=timezone.utc))
    else:
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S', tz=timezone.utc))

    handles, labels = ax1.get_legend_handles_labels()
    for key, st in styles.items():
        if counts[key]:
            handles.append(Line2D([0], [0], marker=st['marker'], color=st['color'],
                                  markerfacecolor=st['mfc'], lw=0,
                                  markersize=8 if key == 'IC' else 12))
            labels.append(f'ENTLN {key} ({counts[key]})')
    ax1.legend(handles, labels, loc='upper left', framealpha=0.5)

    fig.tight_layout()
    if args.output:
        fig.savefig(args.output, dpi=150)
        print(f'Uloženo: {args.output}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
