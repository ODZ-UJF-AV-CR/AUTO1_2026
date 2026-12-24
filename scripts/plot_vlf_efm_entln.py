#!/usr/bin/env python3
"""
plot_vlf_efm_entln.py — VLF záznam z parallella-vlf (soubory rec_YYMMDD-HHMMSS.ss)
na společné časové ose s obálkou EFM (THUNDERMILL, "EFM phase") a blesky z ENTLN.

Formát rec_ souboru (podle snapvizu.py v MLAB-project/station-supervisor,
větev lightning_VLF):
  hlavička 5× int64: startOffset, descSpan, preTrigger, postTrigger, fractBase
  vzorky: (preTrigger+postTrigger)*descSpan bajtů, 8 kanálů int16 prokládaně
          (AFE5801, 12 bitů zarovnaných doleva → >>4), 10 MS/s
  synclog: záznamy (int64 pozice vzorku, uint8 zlomek/fractBase) — hrany
          sekundových pulzů (PPS)

Absolutní čas: pozice spouštěcího vzorku ≈ (preTrigger-0.5)*descSpan/16 odpovídá
času v názvu souboru; nejbližší PPS hrana se tím přiřadí k celé sekundě a od ní
se počítá čas. Skutečná vzorkovací frekvence se odhadne z rozestupu PPS hran
(pokud jsou v synclogu aspoň dvě), jinak 10 MHz.

VLF kanály se vykreslují jako obálka max |x| v binech (--vlf-bin µs).

Použití:
  python3 plot_vlf_efm_entln.py REC_SOUBOR [--efm EFM_LOG] [--start T --end T] \\
      [--car-lat LAT --car-lon LON] [přepínače]

Příklad:
  python3 plot_vlf_efm_entln.py AUTO1/0521_velemin/rec_250521-104603.60 \\
      --efm AUTO1/0521_velemin/EFM_THUNDERMILL01log_20250521_102432_UTC.csv \\
      --n-phases 3 --first-idx 15 --efm-offset -45 \\
      --car-lat 50.5273111 --car-lon 13.9951886
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_efm_envelope_entln import parse_time, load_efm_phase, load_entln

HEADER_DT = np.dtype([('startOffset', '<i8'), ('descSpan', '<i8'), ('preTrigger', '<i8'),
                      ('postTrigger', '<i8'), ('fractBase', '<i8')])
SYNC_DT = np.dtype([('w', '<i8'), ('f', 'u1')])
NOMINAL_SPS = 10e6


def load_rec(path):
    """Vrátí (header, samples memmap (N, 8) int16 — ještě neposunuté >>4, synclog)."""
    with open(path, 'rb') as f:
        head = np.frombuffer(f.read(HEADER_DT.itemsize), dtype=HEADER_DT)[0]
    nbytes = int((head['preTrigger'] + head['postTrigger']) * head['descSpan'])
    samples = np.memmap(path, dtype='<i2', mode='r', offset=HEADER_DT.itemsize,
                        shape=(nbytes // 16, 8))
    with open(path, 'rb') as f:
        f.seek(HEADER_DT.itemsize + nbytes)
        synclog = np.frombuffer(f.read(), dtype=SYNC_DT)
    return head, samples, synclog


def rec_time_axis(path, head, synclog):
    """Vrátí (t0 [unix s] vzorku 0, sps)."""
    name = os.path.basename(path)            # rec_YYMMDD-HHMMSS.ss
    trig_dt = datetime.strptime(name[4:], '%y%m%d-%H%M%S.%f').replace(tzinfo=timezone.utc)
    trig_pos = (head['preTrigger'] - 0.5) * head['descSpan'] // 16

    pps = np.array([s['w'] - head['startOffset'] + s['f'] / head['fractBase'] for s in synclog])
    sps = NOMINAL_SPS
    if len(pps) >= 2:
        d = np.diff(pps)
        good = np.abs(d / NOMINAL_SPS - np.round(d / NOMINAL_SPS)) < 1e-4
        good &= np.round(d / NOMINAL_SPS) >= 1
        if good.any():
            sps = np.sum(d[good]) / np.sum(np.round(d[good] / NOMINAL_SPS))

    if len(pps) == 0:
        print('  varování: synclog prázdný — čas jen z názvu souboru', file=sys.stderr)
        return trig_dt.timestamp() - trig_pos / sps, sps

    k = np.argmin(np.abs(pps))               # PPS nejblíž začátku záznamu (jako snapvizu)
    approx = trig_dt.timestamp() + (pps[k] - trig_pos) / sps
    tick = round(approx)
    if abs(approx - tick) > 0.3:
        print(f'  varování: čas z názvu a PPS se liší o {approx - tick:+.3f} s', file=sys.stderr)
    return tick - pps[k] / sps, sps


def envelope(x, t0, sps, i0, i1, nbin):
    """max |x| v binech po nbin vzorcích, x už po >>4 a odečtení mediánu."""
    seg = (x[i0:i1] >> 4).astype(np.float32)
    seg -= np.median(seg[:min(len(seg), 1_000_000)])
    n = len(seg) // nbin * nbin
    env = np.abs(seg[:n]).reshape(-1, nbin).max(axis=1)
    t = t0 + (i0 + np.arange(len(env)) * nbin + nbin / 2) / sps
    return t, env


def to_dt(ts):
    return [datetime.fromtimestamp(t, timezone.utc) for t in ts]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('rec_file')
    p.add_argument('--channels', default='0,1,3',
                   help='VLF kanály k vykreslení (0–7, výchozí 0,1,3 — v datech z 21. 5. aktivní).')
    p.add_argument('--vlf-bin', type=float, default=100.0, help='Šířka binu obálky VLF [µs].')
    p.add_argument('--start', default=None, help='Začátek okna (výchozí: začátek VLF záznamu).')
    p.add_argument('--end', default=None, help='Konec okna (výchozí: konec VLF záznamu).')
    p.add_argument('--efm', default=None, help='EFM log (THUNDERMILL CSV).')
    p.add_argument('--n-phases', type=int, default=3)
    p.add_argument('--first-idx', type=int, default=15)
    p.add_argument('--efm-offset', type=float, default=0.0, help='Posun EFM [ms].')
    p.add_argument('--car-lat', type=float, default=None)
    p.add_argument('--car-lon', type=float, default=None)
    p.add_argument('--entln-dir', default='/home/kakl/Downloads/ENTLN')
    p.add_argument('--entln-dist', type=float, default=20.0)
    p.add_argument('-o', '--output', default=None, help='Uložit do souboru místo okna.')
    args = p.parse_args()

    head, samples, synclog = load_rec(args.rec_file)
    t0, sps = rec_time_axis(args.rec_file, head, synclog)
    n = len(samples)
    print(f'VLF: {os.path.basename(args.rec_file)}: {n} vzorků × 8 kanálů, {sps:.0f} S/s, '
          f'{len(synclog)} PPS záznamů')
    print(f'  {datetime.fromtimestamp(t0, timezone.utc):%H:%M:%S.%f} – '
          f'{datetime.fromtimestamp(t0 + n / sps, timezone.utc):%H:%M:%S.%f} UTC')

    start = parse_time(args.start).timestamp() if args.start else t0
    end = parse_time(args.end).timestamp() if args.end else t0 + n / sps
    i0 = int(np.clip((start - t0) * sps, 0, n))
    i1 = int(np.clip((end - t0) * sps, 0, n))
    nbin = max(1, int(args.vlf_bin * 1e-6 * sps))
    chans = [int(c) for c in args.channels.split(',')]

    have_efm = args.efm is not None
    have_entln = args.car_lat is not None and args.car_lon is not None
    nrows = len(chans) + (1 if have_efm else 0)
    fig, axes = plt.subplots(nrows, 1, figsize=(14, 2.2 * nrows + 1.5), sharex=True, squeeze=False)
    axes = axes[:, 0]

    events = []
    if have_entln:
        sdt = datetime.fromtimestamp(start, timezone.utc)
        edt = datetime.fromtimestamp(end, timezone.utc)
        events = load_entln(args.entln_dir, sdt, edt, args.car_lat, args.car_lon, args.entln_dist)
        print(f'  {len(events)} blesků ENTLN do {args.entln_dist:g} km')
    ev_style = lambda ty, pk: ('purple' if ty == 1 else ('blue' if pk < 0 else 'red'))

    for ax, ch in zip(axes, chans):
        if i1 > i0:
            t, env = envelope(samples[:, ch], t0, sps, i0, i1, nbin)
            ax.plot(to_dt(t), env, color='black', linewidth=0.6)
        ax.set_ylabel(f'VLF ch{ch}\nmax|x| [ADU]')
        ax.set_yscale('symlog', linthresh=100)
        ax.set_ylim(0, 2100)
        ax.grid(True, alpha=0.3)

    if have_efm:
        ax = axes[-1]
        pt, pv = load_efm_phase(args.efm, start, end, args.n_phases, args.first_idx,
                                args.efm_offset / 1000.0)
        ax.plot(to_dt(pt), pv, color='red', linewidth=1, marker='.', markersize=3)
        ax.set_ylabel('EFM phase [ADU]')
        ax.grid(True, alpha=0.3)

    for ev_dt, ty, pk, dist in events:
        for ax in axes:
            ax.axvline(ev_dt, color=ev_style(ty, pk), alpha=0.5, linewidth=1, linestyle='--')
        k = 'IC' if ty == 1 else ('CG-' if pk < 0 else 'CG+')
        axes[0].annotate(f'{k} {dist:.1f} km', (ev_dt, 1), xycoords=('data', 'axes fraction'),
                         xytext=(0, 3), textcoords='offset points', rotation=90, fontsize=8,
                         ha='center', va='bottom', color=ev_style(ty, pk))

    axes[-1].set_xlim(datetime.fromtimestamp(start, timezone.utc),
                      datetime.fromtimestamp(end, timezone.utc))
    axes[-1].xaxis.set_major_formatter(plt.FuncFormatter(
        lambda x, _: mdates.num2date(x, tz=timezone.utc).strftime('%H:%M:%S.%f')[:-3]))
    axes[-1].set_xlabel('UTC time')
    fig.tight_layout()
    if args.output:
        fig.savefig(args.output, dpi=150)
        print(f'Uloženo: {args.output}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
