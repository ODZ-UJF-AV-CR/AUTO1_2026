#!/usr/bin/env python3
"""
plot_lc_efm_entln_video.py — vygeneruje MP4 z Chronos RAW souboru (nepravé
barvy, log-škálovaný jas, stejný princip jako raw2mp4_luma.py) s pásem POD
videem, do kterého se vykreslí CELÝ graf z plot_lc_efm_entln.py — jasová
křivka, EFM waveform s fázovým referenčním bodem, volitelně "fast" složka,
a blesky z ENTLN — s pohyblivým žlutým kurzorem podle aktuálního snímku.

Na rozdíl od add_efm_strip.py (který bere už hotové video a jen do něj
přidá jednoduchý EFM pás) tenhle skript renderuje video přímo z RAW
souboru a hlavně: výstupní video obsahuje JEN časový rozsah grafu
(--start/--end), ne celý RAW klip — pokud --start/--end nejsou zadané,
je to celý klip jako doteď.

Časové posuvy (--efm-offset, --time-offset) a všechny ostatní přepínače
mají stejný význam a stejné výchozí hodnoty jako v plot_lc_efm_entln.py —
graf i výběr snímků videa vychází ze stejného přepočtu.

Použití:
  python3 plot_lc_efm_entln_video.py -w SIRKA -l VYSKA -p \\
      --car-lat LAT --car-lon LON RAW_SOUBOR EFM_LOG [přepínače]

Přepínače (shodné s plot_lc_efm_entln.py):
  --car-lat/--car-lon, --entln-dir/--entln-dist, --n-phases/--first-idx,
  --show-fast, --frame-us, --ref-time/--ref-frame, --efm-offset,
  --time-offset, --start/--end — viz plot_lc_efm_entln.py --help.

Přepínače navíc (render/video, jako raw2mp4_luma.py / add_efm_strip.py):
  --cmap NÁZEV          Colormap videa (výchozí: inferno)
  -B / --bg-sub         Odečti průměrné pozadí (přes celý RAW soubor)
  --gamma G             Gamma korekce jasu před log-škálováním (výchozí: 0.5)
  -r / --fps N          FPS výstupu (výchozí: 30)
  -q / --crf N          CRF kvalita ffmpeg (výchozí: 18)
  --strip-height N      Výška grafového pásu v px (výchozí: 260)
  --out-dir DIR         Výstupní složka (výchozí: <adresář RAW>/mapped_videos)

Příklad:
  python3 plot_lc_efm_entln_video.py -w 928 -l 928 -p \\
      --car-lat 50.5273111 --car-lon 13.9951886 \\
      --time-offset 480 --start "2025-05-21 10:46:03.28" --end "2025-05-21 10:46:03.78" \\
      2025-05-21_10-46-03_608501-lightning.raw EFM_THUNDERMILL01log_20250521_102432_UTC.csv
"""

import sys
import argparse
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image
from pathlib import Path
from datetime import datetime, timezone, timedelta

import raw2mp4_luma as r2m
import add_efm_strip as aes
import plot_lc_efm_entln as ple


def render_graph_strip(lc_dt, lc_log, wave_dt, wave, highlight_idx, fast,
                        entln_events, disp_start_dt, disp_end_dt,
                        n_phases, first_idx, show_fast, width_px, height_px, dpi=100):
    """
    Vyrenderuje graf (data z plot_lc_efm_entln.py) do RGB pole přesně
    width_px × height_px pixelů, BEZ kurzoru (ten se kreslí zvlášť per-frame
    jako sloupec navrch) — a bez jakéhokoli "chrome": žádné popisky os,
    ticky, legenda ani title, osy vyplní celou plochu pásu (stejný
    minimalistický styl jako make_efm_strip v add_efm_strip.py).
    """
    bg = (20 / 255, 20 / 255, 20 / 255)
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor=bg)
    canvas = FigureCanvasAgg(fig)
    ax1 = fig.add_axes([0, 0, 1, 1], facecolor=bg)  # bez okrajů — graf zabere celý pás
    ax2 = ax1.twinx()
    ax2.patch.set_visible(False)  # průhledné, ať je vidět tmavé pozadí ax1 pod ním

    ax3 = None
    if show_fast and fast is not None:
        ax3 = ax1.twinx()
        ax3.patch.set_visible(False)

    ax1.plot(lc_dt, lc_log, color='white', alpha=0.5, linewidth=1.2)
    ax2.plot(wave_dt, wave, color='tab:blue', linewidth=0.7)
    if len(highlight_idx) > 0:
        ax2.plot(wave_dt[highlight_idx], wave[highlight_idx], '-', color='red', linewidth=1)
    if ax3 is not None:
        ax3.plot(wave_dt, fast, color='tab:green', linewidth=0.6, alpha=0.7)

    if entln_events:
        blend = mtransforms.blended_transform_factory(ax1.transData, ax1.transAxes)
        for ev in entln_events:
            if ev['type'] == 1:
                color, marker, ms = 'purple', 'o', 8
            else:
                color = 'blue' if ev['peakcurrent'] < 0 else 'red'
                marker, ms = '$⚡$', 14
            ax1.axvline(ev['dt'], color=color, alpha=0.4, linewidth=1, linestyle='--', zorder=40)
            ax1.plot(ev['dt'], 0.95, marker=marker, color=color, markersize=ms,
                     markerfacecolor='none' if marker == 'o' else color,
                     transform=blend, zorder=97)

    for ax in (ax1, ax2, ax3):
        if ax is None:
            continue
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    ax1.set_xlim(disp_start_dt, disp_end_dt)

    canvas.draw()
    rgb = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)

    if rgb.shape[0] != height_px or rgb.shape[1] != width_px:
        rgb = np.array(Image.fromarray(rgb).resize((width_px, height_px), Image.LANCZOS))

    return rgb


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
                        help='Přidá na třetí osu Y "fast" složku EFM waveformu (viz '
                             'plot_lc_efm_entln.py --help).')
    parser.add_argument('--frame-us', type=float, default=620.090946672179,
                        help='µs/snímek (výchozí: 620.090946672179)')
    parser.add_argument('--ref-time', default=None,
                        help='Absolutní čas (ISO nebo unix timestamp) snímku --ref-frame.')
    parser.add_argument('--ref-frame', type=int, default=0,
                        help='Index snímku, ke kterému se vztahuje --ref-time (výchozí: 0).')
    parser.add_argument('--efm-offset', type=float, default=0.0,
                        help='Ruční posun samotných dat z mlýnku (EFM logu) v milisekundách '
                             '(výchozí: 0) — opraví systematickou chybu hodin mlýnku.')
    parser.add_argument('--time-offset', type=float, default=0.0,
                        help='Ruční posun kamery/jasové křivky (a tedy i videa) v milisekundách '
                             'k (--efm-offset opravenému) EFM času (výchozí: 0).')
    parser.add_argument('--start', default=None,
                        help='Začátek časového rozsahu — VÝSTUPNÍ VIDEO bude obsahovat jen '
                             'snímky od tohoto času (Unix ts nebo ISO).')
    parser.add_argument('--end', default=None,
                        help='Konec časového rozsahu — viz --start.')
    parser.add_argument('--cmap', default='inferno',
                        help='Colormap videa (inferno, plasma, hot, viridis, …; výchozí: inferno)')
    parser.add_argument('-B', '--bg-sub', action='store_true',
                        help='Odečti průměrné pozadí (per-pixel temporální průměr přes celý RAW).')
    parser.add_argument('--gamma', type=float, default=0.5,
                        help='Gamma korekce jasu před log-škálováním (výchozí: 0.5).')
    parser.add_argument('-r', '--fps', type=int, default=30, help='FPS výstupu (výchozí: 30)')
    parser.add_argument('-q', '--crf', type=int, default=18, help='CRF kvalita ffmpeg (výchozí: 18)')
    parser.add_argument('--strip-height', type=int, default=260,
                        help='Výška grafového pásu pod videem v px (výchozí: 260).')
    parser.add_argument('--out-dir', default=None,
                        help='Výstupní složka (výchozí: <adresář RAW>/mapped_videos).')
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
    brightnesses, background, n_frames = r2m.first_pass(
        raw_path, width, height, packed, need_background=args.bg_sub)
    print(f'  {n_frames} snímků')
    bg_scale = float(background.mean()) if args.bg_sub else None

    offsets = (np.arange(n_frames) - n_frames / 2) * frame_us * 1e-6
    frame_times = np.array([(base_dt + timedelta(seconds=float(o))).timestamp() for o in offsets])
    lc_log = np.log1p(brightnesses / 65535.0)

    # EFM log (po --efm-offset) je důvěryhodný absolutní čas — --time-offset se
    # počítá od něj a posouvá jen jasovou křivku/video (ne EFM ani ENTLN)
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

    disp_start_dt = aes.parse_time_arg(args.start) if args.start is not None else lc_dt[0]
    disp_end_dt = aes.parse_time_arg(args.end) if args.end is not None else lc_dt[-1]

    entln_events = ple.load_entln_window(
        args.entln_dir, disp_start_dt, disp_end_dt, args.car_lat, args.car_lon, args.entln_dist)
    print(f'  {len(entln_events)} bleskù do {args.entln_dist:.0f} km od auta v zobrazeném okně')

    # výběr snímků videa — JEN v zobrazeném (--start/--end) okně
    in_window = np.where((lc_dt >= disp_start_dt) & (lc_dt <= disp_end_dt))[0]
    if len(in_window) == 0:
        print('Chyba: v zadaném --start/--end okně nejsou žádné snímky videa.', file=sys.stderr)
        sys.exit(1)
    idx_first, idx_last = int(in_window[0]), int(in_window[-1])
    print(f'Video: snímky {idx_first}–{idx_last} ({idx_last - idx_first + 1} z {n_frames}), '
          f'{lc_dt[idx_first].isoformat()} – {lc_dt[idx_last].isoformat()}')

    print('Renderuji graf...')
    strip_bg = render_graph_strip(
        lc_dt, lc_log, wave_dt, wave, highlight_idx, fast, entln_events,
        disp_start_dt, disp_end_dt, args.n_phases, args.first_idx, args.show_fast,
        width, args.strip_height)

    out_dir = Path(args.out_dir) if args.out_dir else raw_path.parent / 'mapped_videos'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_stem = r2m.format_output_name(raw_path.stem, disp_start_dt.replace(tzinfo=None))
    output_file = out_dir / f'{out_stem}-efm_entln.mp4'
    print(f'Výstup: {output_file}')

    lut_rgb = r2m.make_lut(args.cmap)
    cb_lut, cr_lut = r2m.make_cbcr_luts(lut_rgb)
    read_fn = r2m.read_frame_12bit if packed else r2m.read_frame_16bit
    n_pixels = width * height

    out_height = height + args.strip_height
    span_s = (disp_end_dt - disp_start_dt).total_seconds()

    ffmpeg = subprocess.Popen([
        'ffmpeg', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'yuv444p',
        '-s', f'{width}x{out_height}',
        '-r', str(args.fps),
        '-i', 'pipe:0',
        '-pix_fmt', 'yuv444p',
        '-crf', str(args.crf),
        '-preset', 'slow',
        str(output_file),
    ], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    with open(raw_path, 'rb') as f:
        f.seek(idx_first * frame_bytes)
        for i in range(idx_first, idx_last + 1):
            frame = read_fn(f, n_pixels)
            if frame is None:
                break
            frame_2d = frame.reshape(height, width)
            y, cb, cr = r2m.render_yuv_planes(frame_2d, cb_lut, cr_lut, background, bg_scale, args.gamma)
            y, cb, cr = r2m.draw_overlay_yuv(y, cb, cr, i, n_frames, base_dt + timedelta(seconds=time_offset_s), frame_us)

            x_frac = (lc_dt[i] - disp_start_dt).total_seconds() / max(span_s, 1e-9)
            x_cur = int(round(np.clip(x_frac, 0, 1) * (width - 1)))
            strip = strip_bg.copy()
            strip[:, max(0, x_cur - 1):x_cur + 2] = [255, 220, 0]
            y_s, cb_s, cr_s = r2m.rgb_to_yuv_planes(strip)

            y_out = np.vstack([y, y_s])
            cb_out = np.vstack([cb, cb_s])
            cr_out = np.vstack([cr, cr_s])
            ffmpeg.stdin.write(r2m.pack_yuv444p(y_out, cb_out, cr_out))

            n_done = i - idx_first + 1
            if n_done % 50 == 0:
                print(f'\r  {n_done}/{idx_last - idx_first + 1} snímků...', end='', flush=True)

    ffmpeg.stdin.close()
    ret = ffmpeg.wait()
    if ret == 0:
        size_mb = output_file.stat().st_size / 1024 / 1024
        print(f'\r  {idx_last - idx_first + 1} snímků → {size_mb:.1f} MB')
    else:
        print(f'\r  chyba ffmpeg (kód {ret})', file=sys.stderr)
    sys.exit(0 if ret == 0 else 1)


if __name__ == '__main__':
    main()
