#!/usr/bin/env python3
"""
plot_vlf_efm_entln.py — VLF záznam z parallella-vlf (soubory rec_YYMMDD-HHMMSS.ss)
na společné časové ose s EFM (THUNDERMILL — surový průběh i "EFM phase"),
světelnou křivkou z kamery (Chronos RAW, volitelně) a blesky z ENTLN.

Světelná křivka: --lc-raw RAW_SOUBOR (+ -w/-l/-p, --frame-us, --time-offset);
čas snímků se odvodí z názvu souboru (prostřední snímek) stejně jako
v plot_lc_efm_entln.py, --time-offset [ms] posouvá jen kameru. Čtení RAW
používá raw2mp4_luma.py (musí být ve stejném adresáři) a prochází celý
soubor, takže trvá desítky sekund.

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

VLF kanály se vykreslují se znaménkem jako pás min–max v binech (--vlf-bin µs,
při krátkém okně / malém binu přímo jednotlivé vzorky). --vlf-band LO,HI [Hz]
signál před vykreslením pásmově vyfiltruje (Butterworth 4. řádu, nulová fáze),
např. --vlf-band 1000,30000 pro VLF pásmo — potlačí rušivé čáry z auta
(~46, 62, 99 kHz a násobky) a širokopásmový šum.

--vlf-mode určuje, co se z (vyfiltrovaného) signálu vykreslí:
  raw       průběh se znaménkem (pás min–max v binech)
  integral  "děravý" integrál signálu s časovou konstantou --vlf-tau [ms] —
            u antény měřící derivaci pole (dB/dt, dE/dt) vrací tvar pole;
            [ADU·s]
  energy    energie v binu, součet x²/sps [ADU²·s], logaritmická osa

--vlf-polarity vyhledá skupiny pulzů (|x| > --vlf-thr × robustní šum, skupiny
oddělené mezerou > 1 ms) a vyznačí polaritu náběhu nejsilnějšího pulzu skupiny
(první vzorek, který dosáhne poloviny maxima) (▲ kladný,
▼ záporný; prázdná značka = pulz saturoval ADC). Tabulka se vypíše na výstup.
Polarita se vždy určuje z nefiltrovaného signálu (filtr s nulovou fází by před
pulzem vytvořil předzákmit opačného znaménka).
Polarita u smyčkové antény závisí i na směru k výboji, ne jen na polaritě
výboje. U saturovaných pulzů je integrál zkreslený.

Použití:
  python3 plot_vlf_efm_entln.py REC_SOUBOR [--efm EFM_LOG] [--start T --end T] \\
      [--car-lat LAT --car-lon LON] [přepínače]

Příklad:
  python3 plot_vlf_efm_entln.py AUTO1/0521_velemin/rec_250521-104603.60 \\
      --efm AUTO1/0521_velemin/EFM_THUNDERMILL01log_20250521_102432_UTC.csv \\
      --n-phases 3 --first-idx 15 --efm-offset -45 \\
      --car-lat 50.5273111 --car-lon 13.9951886 \\
      --lc-raw AUTO1/0521_velemin/2025-05-21_10-46-03_608501-lightning.raw \\
      -w 928 -l 928 -p --time-offset 549
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.transforms as mtransforms
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_efm_envelope_entln import parse_time, load_efm, load_entln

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


def vlf_segment(x, i0, i1, sps, band=None):
    """Úsek kanálu v ADU (>>4, bez mediánu), volitelně pásmově vyfiltrovaný."""
    pad = 0
    if band is not None:
        pad = int(min(i0, len(x) - i1, 20 * sps / max(band[0], 1.0), 0.05 * sps))
    seg = (x[i0 - pad:i1 + pad] >> 4).astype(np.float64)
    seg -= np.median(seg[:min(len(seg), 1_000_000)])
    if band is not None:
        from scipy.signal import butter, sosfiltfilt
        lo, hi = band
        if lo > 0:
            sos = butter(4, [lo, hi], btype='bandpass', fs=sps, output='sos')
        else:
            sos = butter(4, hi, btype='lowpass', fs=sps, output='sos')
        seg = sosfiltfilt(sos, seg)
    return seg[pad:len(seg) - pad] if pad else seg


def leaky_integral(seg, sps, tau_ms):
    """y[n] = a*y[n-1] + x[n]/sps, a = exp(-1/(sps*tau)) — integrál bez driftu."""
    from scipy.signal import lfilter
    a = np.exp(-1.0 / (sps * tau_ms * 1e-3))
    return lfilter([1.0 / sps], [1.0, -a], seg)


def energy_bins(seg, t_first, sps, nbin):
    """Vrátí (t, energie v binu = sum x²/sps)."""
    n = len(seg) // nbin * nbin
    e = (seg[:n].reshape(-1, nbin) ** 2).sum(axis=1) / sps
    t = t_first + (np.arange(len(e)) * nbin + nbin / 2) / sps
    return t, e


def find_pulses(seg, raw_adu, thr_factor, sps, gap_s=1e-3):
    """
    Pulzy v seg: vzorky s |x| > thr_factor × robustní šum (1.4826·MAD),
    sloučené, pokud je mezera < gap_s. Polarita se bere z náběhu nejsilnějšího
    pulzu skupiny: znaménko prvního vzorku, který dosáhne poloviny maxima
    skupiny (u saturovaných pulzů funguje, protože náběh saturaci předchází).
    Vrátí seznam (index začátku skupiny, index náběhu hlavního pulzu,
    znaménko, max |x|, saturace) — saturace podle raw_adu (±2047/−2048).
    """
    sigma = 1.4826 * np.median(np.abs(seg - np.median(seg)))
    thr = thr_factor * max(sigma, 1e-9)
    hits = np.flatnonzero(np.abs(seg) > thr)
    if len(hits) == 0:
        return [], thr
    splits = np.flatnonzero(np.diff(hits) > gap_s * sps) + 1
    pulses = []
    for grp in np.split(hits, splits):
        sl = slice(grp[0], grp[-1] + 1)
        a = np.abs(seg[sl])
        peak = float(a.max())
        j = grp[0] + int(np.argmax(a >= 0.5 * peak))
        sat = bool(np.any((raw_adu[sl] >= 2047) | (raw_adu[sl] <= -2048)))
        pulses.append((grp[0], j, int(np.sign(seg[j])), peak, sat))
    return pulses, thr


def minmax_bins(seg, t_first, sps, nbin):
    """Vrátí (t, min, max) v binech po nbin vzorcích."""
    n = len(seg) // nbin * nbin
    r = seg[:n].reshape(-1, nbin)
    t = t_first + (np.arange(len(r)) * nbin + nbin / 2) / sps
    return t, r.min(axis=1), r.max(axis=1)


def load_light_curve(raw_path, width, height, packed, frame_us, time_offset_ms):
    """Vrátí (časy snímků [unix s], log1p(jas/65535)) z Chronos RAW souboru."""
    import raw2mp4_luma as r2m
    import re
    m = re.match(r'(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})_(\d+)',
                 os.path.basename(raw_path))
    if not m:
        sys.exit(f'Chyba: z názvu "{raw_path}" nejde přečíst čas (YYYY-MM-DD_HH-MM-SS_US).')
    base = datetime(*map(int, m.groups()[:6]), min(int(m[7]), 999999),
                    tzinfo=timezone.utc).timestamp()
    print(f'RAW: {os.path.basename(raw_path)} (čtu celý soubor…)')
    bright, _, n = r2m.first_pass(raw_path, width, height, packed, need_background=False)
    print(f'  {n} snímků')
    t = base + (np.arange(n) - n / 2) * frame_us * 1e-6 + time_offset_ms / 1000.0
    return t, np.log1p(bright / 65535.0)


def to_dt(ts):
    return [datetime.fromtimestamp(t, timezone.utc) for t in ts]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('rec_file')
    p.add_argument('--channels', default='0,1,3',
                   help='VLF kanály k vykreslení (0–7, výchozí 0,1,3 — v datech z 21. 5. aktivní).')
    p.add_argument('--vlf-bin', type=float, default=100.0,
                   help='Šířka binu pásu min–max VLF [µs] (výchozí 100).')
    p.add_argument('--vlf-mode', choices=('raw', 'integral', 'energy'), default='raw',
                   help='Co z VLF vykreslit: raw / integral / energy (výchozí raw).')
    p.add_argument('--vlf-tau', type=float, default=1.0,
                   help='Časová konstanta děravého integrátoru [ms] (výchozí 1).')
    p.add_argument('--vlf-polarity', action='store_true',
                   help='Vyznačit pulzy a polaritu jejich prvního překmitu.')
    p.add_argument('--vlf-thr', type=float, default=10.0,
                   help='Práh detekce pulzů v násobcích robustního šumu (výchozí 10).')
    p.add_argument('--vlf-band', default=None,
                   help='Pásmový filtr VLF "LO,HI" v Hz (LO=0 → dolní propust), např. 1000,30000.')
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
    p.add_argument('--no-efm-raw', action='store_true',
                   help='Nevykreslovat surový průběh EFM, jen "EFM phase".')
    p.add_argument('--lc-raw', default=None, help='Chronos RAW soubor pro světelnou křivku.')
    p.add_argument('-w', '--width', type=int, default=928, help='Šířka snímku (výchozí 928).')
    p.add_argument('-l', '--length', type=int, default=928, help='Výška snímku (výchozí 928).')
    p.add_argument('-p', '--packed', action='store_true', help='12-bit packed RAW.')
    p.add_argument('--frame-us', type=float, default=620.090946672179, help='µs/snímek.')
    p.add_argument('--time-offset', type=float, default=0.0,
                   help='Posun kamery/světelné křivky [ms] (jako v plot_lc_efm_entln.py).')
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
    have_lc = args.lc_raw is not None
    have_entln = args.car_lat is not None and args.car_lon is not None
    nrows = int(have_lc) + len(chans) + int(have_efm)
    fig, axes = plt.subplots(nrows, 1, figsize=(14, 2.2 * nrows + 1.5), sharex=True, squeeze=False)
    axes = axes[:, 0]
    vlf_axes = axes[int(have_lc):int(have_lc) + len(chans)]

    if have_lc:
        lt, lc = load_light_curve(args.lc_raw, args.width, args.length, args.packed,
                                  args.frame_us, args.time_offset)
        sel = (lt >= start) & (lt <= end)
        ax = axes[0]
        ax.plot(to_dt(lt[sel]), lc[sel], color='black', alpha=0.7, linewidth=0.8)
        ax.set_ylabel('light\nlog1p(B/65535)')
        ax.grid(True, alpha=0.3)

    events = []
    if have_entln:
        sdt = datetime.fromtimestamp(start, timezone.utc)
        edt = datetime.fromtimestamp(end, timezone.utc)
        events = load_entln(args.entln_dir, sdt, edt, args.car_lat, args.car_lon, args.entln_dist)
        print(f'  {len(events)} blesků ENTLN do {args.entln_dist:g} km')
    ev_style = lambda ty, pk: ('purple' if ty == 1 else ('blue' if pk < 0 else 'red'))

    band = None
    if args.vlf_band:
        band = tuple(float(v) for v in args.vlf_band.split(','))
        print(f'  VLF filtr: {band[0]:g}–{band[1]:g} Hz')
    units = {'raw': '[ADU]', 'integral': '∫ [ADU·s]', 'energy': 'E [ADU²·s]'}
    for ax, ch in zip(vlf_axes, chans):
        if i1 > i0:
            seg = vlf_segment(samples[:, ch], i0, i1, sps, band)
            t_first = t0 + i0 / sps
            if args.vlf_mode == 'energy':
                t, e = energy_bins(seg, t_first, sps, nbin)
                ax.plot(to_dt(t), e, color='black', linewidth=0.6)
                ax.set_yscale('log')
            else:
                y = leaky_integral(seg, sps, args.vlf_tau) if args.vlf_mode == 'integral' else seg
                if nbin > 1:
                    t, lo, hi = minmax_bins(y, t_first, sps, nbin)
                    ax.fill_between(to_dt(t), lo, hi, color='black', linewidth=0, step='mid')
                else:
                    ax.plot(to_dt(t_first + np.arange(len(y)) / sps), y, color='black',
                            linewidth=0.6)
                if band is None and args.vlf_mode == 'raw':
                    ax.set_ylim(-2100, 2100)
                ax.axhline(0, color='gray', linewidth=0.5)

            if args.vlf_polarity:
                # polarita z nefiltrovaného signálu — filtr s nulovou fází
                # (filtfilt) vyrábí před ostrým pulzem předzákmit opačného znaménka
                raw_adu = samples[i0:i1, ch] >> 4
                raw_seg = seg if band is None else vlf_segment(samples[:, ch], i0, i1, sps, None)
                pulses, thr = find_pulses(raw_seg, raw_adu, args.vlf_thr, sps)
                print(f'  ch{ch}: {len(pulses)} pulzů (práh {thr:.0f} ADU)')
                blend = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
                for i, j, sign, peak, sat in pulses:
                    tp = datetime.fromtimestamp(t_first + j / sps, timezone.utc)
                    ts = datetime.fromtimestamp(t_first + i / sps, timezone.utc)
                    color = 'tab:red' if sign > 0 else 'tab:blue'
                    ax.plot(tp, 0.93 if sign > 0 else 0.07, marker='^' if sign > 0 else 'v',
                            color=color, markersize=7, transform=blend, linestyle='none',
                            markerfacecolor='none' if sat else color, clip_on=False)
                    print(f'    {tp:%H:%M:%S.%f}  {"+" if sign > 0 else "-"}  '
                          f'max {peak:7.0f}{"  SAT" if sat else "     "}'
                          f'  (skupina od {ts:%S.%f}, {(tp - ts).total_seconds() * 1e3:.1f} ms)')
        ax.set_ylabel(f'VLF ch{ch}\n{units[args.vlf_mode]}' + ('\n(filtr)' if band else ''))
        ax.grid(True, alpha=0.3)

    if have_efm:
        ax = axes[-1]
        wt, wv, idx = load_efm(args.efm, start, end, args.n_phases, args.first_idx,
                               args.efm_offset / 1000.0)
        if not args.no_efm_raw:
            ax.plot(to_dt(wt), wv, color='tab:blue', linewidth=0.6, label='EFM waveform')
        ax.plot(to_dt(wt[idx]), wv[idx], color='red', linewidth=1, marker='.', markersize=3,
                label=f'EFM phase (first_idx={args.first_idx})')
        ax.set_ylabel('EFM [ADU]')
        ax.legend(loc='upper right', fontsize=8, framealpha=0.5)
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
    ndig = 6 if end - start < 0.02 else 3      # v detailu µs, jinak ms
    axes[-1].xaxis.set_major_formatter(plt.FuncFormatter(
        lambda x, _: mdates.num2date(x, tz=timezone.utc).strftime('%H:%M:%S.%f')[:9 + ndig]))
    axes[-1].set_xlabel('UTC time')
    fig.tight_layout()
    if args.output:
        fig.savefig(args.output, dpi=150)
        print(f'Uloženo: {args.output}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
