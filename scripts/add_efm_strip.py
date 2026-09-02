#!/usr/bin/env python3
"""
add_efm_strip.py — přidá pod už vygenerované MP4 (raw2mp4_luma.py -L) ještě
jeden pás se signálem z EFM (electric field mill) pro odpovídající časový
úsek — stejným principem, jakým je pod video vkládaná jasová křivka
(spojnice přes všechny body, žádné resamplingové díry). Fázové referenční
body (viz EFM_csv.py) se vykreslí jinou barvou navrch.

Tato verze je pro NEW (THUNDERMILL) mlýnek — 3 periody/řádek. Pro starší
typ mlýnku (1 perioda/řádek) použij add_efm_strip_OLD.py.

Reálný čas každého snímku videa se buď odvodí z časové značky v názvu
souboru (YYYY-MM-DD_HH-MM-SS_MICROSECONDS, jako doteď — čas odpovídá
prostřednímu snímku, stejně jako v raw2mp4_luma.py), nebo — pokud je zadáno
--ref-time — z absolutního času přiřazeného konkrétnímu snímku (--ref-frame).
Z EFM logu se pak vykousne odpovídající časové okno.

Výstupní soubor se vždy pojmenuje podle absolutního času prostředního snímku
(stejná konvence jako u vstupního souboru, ve stejném formátu).

Použití:
  python3 add_efm_strip.py VIDEO... EFM_LOG [přepínače]

  VIDEO... může být i hvězdičkový vzor ('*.mp4') — vygeneruje se výstup pro
  každé odpovídající video. EFM_LOG je vždy jeden pevně určený soubor.

Přepínače:
  --strip-height N     Výška nově přidaného EFM pásu v px (výchozí: 80)
  --frame-us N         µs/snímek (výchozí: 620.090946672179 — Chronos 1.4 @928×928)
  --ref-time T         Absolutní čas (ISO nebo unix timestamp) snímku --ref-frame;
                        od něj se dopočítají časy ostatních snímků. Když není
                        zadáno, použije se čas z názvu souboru (jako doteď).
  --ref-frame N        Index snímku, ke kterému se vztahuje --ref-time (výchozí: 0).
  --time-offset MS     Ruční posun EFM křivky v milisekundách (desetinné číslo,
                        výchozí: 0) — použij, pokud hodiny kamery a EFM logeru
                        nejsou synchronizované.
  --out-dir DIR        Výstupní složka (výchozí: <adresář videa>/mapped_videos)
  --crf N              CRF kvalita výstupního videa (výchozí: 18)

Příklady:
  python3 add_efm_strip.py \\
      "/media/kakl/Seagate Basic/AUTO1/0701_bourka_sobeslav/chronos/2026-07-01_10-33-12_287996-lightning.mp4" \\
      "/media/kakl/Seagate Basic/AUTO1/0701_bourka_sobeslav/efm/0701_sobeslav.log"

  python3 add_efm_strip.py \\
      "/media/kakl/Seagate Basic/AUTO1/0701_bourka_sobeslav/chronos/*.mp4" \\
      "/media/kakl/Seagate Basic/AUTO1/0701_bourka_sobeslav/efm/0701_sobeslav.log"

  # snímek 500 videa odpovídá reálnému času 10:33:12.500000 UTC
  python3 add_efm_strip.py --ref-time "2026-07-01T10:33:12.500000+00:00" --ref-frame 500 \\
      "/media/kakl/Seagate Basic/AUTO1/0701_bourka_sobeslav/chronos/2026-07-01_10-33-12_287996-lightning.mp4" \\
      "/media/kakl/Seagate Basic/AUTO1/0701_bourka_sobeslav/efm/0701_sobeslav.log"
"""

import sys
import re
import csv
import json
import glob
import argparse
import subprocess
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path
from datetime import datetime, timezone, timedelta


# NEW (THUNDERMILL) mlýnek: 3 periody/řádek, perioda ~37 vzorků (viz EFM_csv.py)
N_PHASES = 3
FIRST_IDX = 16

_FNAME_TIME_RE = re.compile(r'(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})_(\d+)')


def parse_filename_time(stem: str):
    """Parsuje čas z názvu souboru YYYY-MM-DD_HH-MM-SS_MICROSECONDS jako UTC."""
    m = _FNAME_TIME_RE.match(stem)
    if m:
        us = min(int(m[7]), 999999)
        return datetime(int(m[1]), int(m[2]), int(m[3]),
                        int(m[4]), int(m[5]), int(m[6]), us, tzinfo=timezone.utc)
    return None


def parse_time_arg(s: str) -> datetime:
    """ISO string nebo unix timestamp → tz-aware UTC datetime."""
    try:
        return datetime.fromtimestamp(float(s), tz=timezone.utc)
    except ValueError:
        dt = datetime.fromisoformat(s.replace('Z', '+00:00'))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)


def format_output_name(orig_stem: str, dt: datetime) -> str:
    """
    Sestaví jméno výstupu z absolutního času, ve stejném formátu
    YYYY-MM-DD_HH-MM-SS_MICROSECONDS jako vstupní soubory. Případný zbytek
    původního jména za časovou značkou (např. '-lightning') se zachová.
    """
    m = _FNAME_TIME_RE.match(orig_stem)
    suffix = orig_stem[m.end():] if m else ''
    stamp = (f'{dt.year:04d}-{dt.month:02d}-{dt.day:02d}_'
             f'{dt.hour:02d}-{dt.minute:02d}-{dt.second:02d}_'
             f'{dt.microsecond:06d}')
    return stamp + suffix


def probe_video(path: Path):
    """Vrátí (width, height, n_frames, fps) vstupního videa přes ffprobe."""
    cmd = [
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
        '-show_entries', 'stream=width,height,r_frame_rate,nb_read_frames',
        '-of', 'json', str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    info = json.loads(out)['streams'][0]
    num, den = info['r_frame_rate'].split('/')
    fps = float(num) / float(den)
    return int(info['width']), int(info['height']), int(info['nb_read_frames']), fps


def compute_fast_component(row_samples, row_offset, n_total):
    """
    Rozdíl mezi každou periodou (řádkem) a tou předchozí, obě přeškálované
    na společnou fázovou osu 0..1 (lineární interpolace) — zvýrazní rychlé
    lokální odchylky (výboje) nezávisle na tvaru periody (nemusí být
    sinusoida) a odolně vůči kolísání její délky (viz row_lens v
    load_efm_window). Skutečné rychlé události naruší podobnost mezi
    sousedními cykly a zůstanou jako špičky; opakující se tvar periody
    samotné se odečte pryč. Stejný princip jako v EFM_csv_preview_OLD.py.
    """
    fast = np.zeros(n_total, dtype=np.float64)
    prev_row = None
    for i, samples in enumerate(row_samples):
        cur = np.asarray(samples, dtype=np.float64)
        if prev_row is not None and len(prev_row) > 1 and len(cur) > 1:
            phase_prev = np.linspace(0, 1, len(prev_row))
            phase_cur = np.linspace(0, 1, len(cur))
            prev_resampled = np.interp(phase_cur, phase_prev, prev_row)
            fast[row_offset[i]:row_offset[i] + len(cur)] = cur - prev_resampled
        prev_row = cur
    return fast


def load_efm_window(log_path: Path, t_start: float, t_end: float, n_phases=1, first_idx=0,
                     compute_fast=False, efm_offset=0.0):
    """
    Načte EFM log a vrátí (wave_ts, wave, highlight_idx, fast) — unix
    timestampy a hodnoty vzorků v okně [t_start, t_end], indexy do
    wave/wave_ts odpovídající fázovým referenčním bodům, a volitelně (viz
    compute_fast) "fast" složku waveformu s odečtenou periodickou složkou
    mlýnku (viz compute_fast_component) — jinak None.

    efm_offset [s] opraví systematickou chybu hodin mlýnku ještě před
    filtrací na [t_start, t_end] a před lineárním fitem — je to oprava
    "na vstupu", na kterou se pak nabalují všechny další (kamerové)
    posuny; volající si ji musí sám převést z ms na s.

    Fázový referenční bod je vzorek first_idx v každé z n_phases period v
    daném řádku (perioda = délka řádku / n_phases, dopočítaná z reálné
    délky řádku, ne natvrdo) — stejný princip jako v EFM_csv.py /
    EFM_csv_OLD.py. Pro OLD mlýnek (1 perioda/řádek) je n_phases=1.

    Vzorkování je mechanicky prakticky konstantní, ale syrové Linuxové
    časové značky řádků mají vlastní jitter (chodí v dávkách po několika
    řádcích) — nejsou tedy samy o sobě spolehlivé pro umístění jednotlivých
    vzorků. Místo nich se spočítá vyrovnaný (lineárně fitovaný) vztah mezi
    tím, kolik vzorků už bylo v daném řádku celkem přijato, a jeho časovou
    značkou — tím se jitter jednotlivých řádků zprůměruje pryč. Všechny
    vzorky se pak umístí na takto získanou ekvidistantní časovou osu. Počet
    vzorků na řádek se čte z dat (ne natvrdo) — mechanicky se může lišit
    o jednotky.
    """
    timestamps = []
    row_samples = []
    with open(log_path, newline='') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            try:
                t = float(row[0]) + efm_offset
                samples = [float(x) for x in row[1:]]
            except ValueError:
                continue
            if t < t_start or t > t_end:
                continue
            timestamps.append(t)
            row_samples.append(samples)

    if not timestamps:
        return np.array([]), np.array([]), np.array([], dtype=int), None

    ts = np.array(timestamps, dtype=np.float64)
    row_lens = np.array([len(s) for s in row_samples])
    row_offset = np.concatenate([[0], np.cumsum(row_lens)])[:-1]
    cum_end = row_offset + row_lens  # kolik vzorků bylo přijato včetně tohoto řádku

    if len(ts) > 1:
        dt, t0 = np.polyfit(cum_end, ts, 1)
    else:
        dt, t0 = 1e-3, ts[0]

    wave = np.concatenate(row_samples)
    wave_ts = t0 + dt * np.arange(1, len(wave) + 1)

    highlight_idx = np.array([
        row_offset[i] + first_idx + k * (row_lens[i] // n_phases)
        for i in range(len(ts))
        for k in range(n_phases)
        if first_idx + k * (row_lens[i] // n_phases) < row_lens[i]
    ], dtype=int)

    fast = compute_fast_component(row_samples, row_offset, len(wave)) if compute_fast else None

    return wave_ts, wave, highlight_idx, fast


def make_efm_strip(wave_ts, wave, highlight_idx, t_start, t_end, width, strip_height):
    """
    Vykreslí EFM waveform jako spojnici přes všechny body (stejný princip
    jako make_lc_strip v raw2mp4_luma.py) — x podle reálného času, y
    min/max normalizované na výšku pásu. Žádné předchozí resamplování na
    šířku pásu, takže i krátký výboj mezi vzorky zůstane vidět. Fázové
    referenční body (highlight_idx) se navíc vykreslí jinou barvou navrch.
    """
    img = Image.new('RGB', (width, strip_height), (20, 20, 20))
    if len(wave) == 0:
        return np.array(img)

    v_min, v_max = wave.min(), wave.max()
    v_norm = (wave - v_min) / max(v_max - v_min, 1e-9)

    margin = 6
    span = max(t_end - t_start, 1e-9)
    x_coords = (wave_ts - t_start) / span * (width - 1)
    y_coords = (1 - v_norm) * (strip_height - 2 * margin) + margin

    draw = ImageDraw.Draw(img)
    points = list(zip(x_coords.tolist(), y_coords.tolist()))
    if len(points) > 1:
        draw.line(points, fill=(80, 170, 255), width=2)
    elif points:
        draw.point(points, fill=(80, 170, 255))

    if len(highlight_idx) > 0:
        hpoints = list(zip(x_coords[highlight_idx].tolist(), y_coords[highlight_idx].tolist()))
        if len(hpoints) > 1:
            draw.line(hpoints, fill=(255, 120, 40), width=2)
        for hx, hy in hpoints:
            draw.ellipse([hx - 2, hy - 2, hx + 2, hy + 2], fill=(255, 120, 40))

    return np.array(img)


def process_video(video_path: Path, efm_path: Path, args) -> int:
    strip_height = args.strip_height

    print(f'Video: {video_path.name}')
    width, height, n_frames, fps = probe_video(video_path)
    print(f'  {width}x{height}, {n_frames} snímků, {fps:.3f} fps')

    frame_us = args.frame_us

    if args.ref_time is not None:
        ref_dt = parse_time_arg(args.ref_time)
        frame0_dt = ref_dt - timedelta(seconds=args.ref_frame * frame_us * 1e-6)
        base_dt = frame0_dt + timedelta(seconds=(n_frames / 2) * frame_us * 1e-6)
        print(f'  referenční čas: snímek {args.ref_frame} = {ref_dt.isoformat()}')
    else:
        base_dt = parse_filename_time(video_path.stem)
        if base_dt is None:
            print(f'Chyba: z názvu souboru "{video_path.name}" se nepodařilo rozparsovat čas '
                  f'a --ref-time nebylo zadáno.', file=sys.stderr)
            return 1
        # čas v názvu odpovídá prostřednímu snímku
        frame0_dt = base_dt - timedelta(seconds=(n_frames / 2) * frame_us * 1e-6)

    offsets = np.arange(n_frames) * frame_us * 1e-6
    frame_times = np.array([(frame0_dt + timedelta(seconds=float(o))).timestamp()
                            for o in offsets])
    time_offset_s = args.time_offset / 1000.0  # ms → s
    t_start = frame_times[0] + time_offset_s
    t_end = frame_times[-1] + time_offset_s
    print(f'  prostřední snímek (název souboru): {base_dt.isoformat()}')
    print(f'  časové okno EFM (posun {args.time_offset:+.3f} ms): '
          f'{datetime.fromtimestamp(t_start, timezone.utc)} – '
          f'{datetime.fromtimestamp(t_end, timezone.utc)} UTC')

    print(f'EFM log: {efm_path.name}')
    wave_ts, wave, highlight_idx, _ = load_efm_window(efm_path, t_start, t_end, N_PHASES, FIRST_IDX)
    print(f'  {len(wave)} vzorků v okně')
    if len(wave) == 0:
        print('  varování: v tomto okně nejsou žádná EFM data — zkontroluj '
              '--time-offset (hodiny kamery a EFM logeru nemusí být synchronní).',
              file=sys.stderr)

    efm_strip = make_efm_strip(wave_ts, wave, highlight_idx, t_start, t_end, width, strip_height)

    out_dir = Path(args.out_dir) if args.out_dir else video_path.parent / 'mapped_videos'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = format_output_name(video_path.stem, base_dt) + video_path.suffix
    output_file = out_dir / out_name
    print(f'Výstup: {output_file}')

    out_height = height + strip_height

    decode = subprocess.Popen([
        'ffmpeg', '-v', 'error', '-i', str(video_path),
        '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1',
    ], stdout=subprocess.PIPE)

    encode = subprocess.Popen([
        'ffmpeg', '-y', '-v', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{width}x{out_height}', '-r', str(fps),
        '-i', 'pipe:0',
        '-pix_fmt', 'yuv420p', '-crf', str(args.crf), '-preset', 'slow',
        str(output_file),
    ], stdin=subprocess.PIPE)

    frame_bytes = width * height * 3
    frame_num = 0
    while True:
        data = decode.stdout.read(frame_bytes)
        if len(data) < frame_bytes:
            break
        frame = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)

        x_cur = int(frame_num * (width - 1) / max(n_frames - 1, 1)) if n_frames > 1 else 0
        strip = efm_strip.copy()
        strip[:, x_cur] = [255, 220, 0]

        out_frame = np.vstack([frame, strip])
        encode.stdin.write(out_frame.tobytes())

        frame_num += 1
        if frame_num % 50 == 0:
            print(f'\r  {frame_num}/{n_frames} snímků...', end='', flush=True)

    decode.stdout.close()
    decode.wait()
    encode.stdin.close()
    ret = encode.wait()

    if ret == 0:
        size_mb = output_file.stat().st_size / 1024 / 1024
        print(f'\r  {frame_num} snímků → {size_mb:.1f} MB')
    else:
        print(f'\r  chyba ffmpeg (kód {ret})', file=sys.stderr)
    return ret


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('videos', nargs='+', help='Vstupní video(a) — lze i hvězdičkový vzor (*.mp4)')
    parser.add_argument('efm_log', help='EFM log — vždy jeden pevně určený soubor')
    parser.add_argument('--strip-height', type=int, default=80,
                        help='Výška nově přidaného EFM pásu v px (výchozí: 80)')
    parser.add_argument('--frame-us', type=float, default=620.090946672179,
                        help='µs/snímek (výchozí: 620.090946672179 — Chronos 1.4 @928×928)')
    parser.add_argument('--ref-time', default=None,
                        help='Absolutní čas (ISO nebo unix timestamp) snímku --ref-frame. '
                             'Od něj se dopočítají časy ostatních snímků. Když není zadáno, '
                             'použije se čas z názvu souboru jako doteď (prostřední snímek).')
    parser.add_argument('--ref-frame', type=int, default=0,
                        help='Index snímku, ke kterému se vztahuje --ref-time (výchozí: 0 = první snímek).')
    parser.add_argument('--time-offset', type=float, default=0.0,
                        help='Ruční posun EFM křivky v milisekundách (desetinné číslo, výchozí: 0)')
    parser.add_argument('--out-dir', default=None,
                        help='Výstupní složka (výchozí: <adresář videa>/mapped_videos)')
    parser.add_argument('--crf', type=int, default=18,
                        help='CRF kvalita výstupního videa (výchozí: 18)')
    args = parser.parse_args()

    efm_path = Path(args.efm_log)

    video_paths = []
    for pattern in args.videos:
        matches = sorted(glob.glob(pattern))
        if matches:
            video_paths.extend(Path(m) for m in matches)
        else:
            video_paths.append(Path(pattern))

    if not video_paths:
        print('Žádné soubory neodpovídají zadanému vzoru.', file=sys.stderr)
        sys.exit(1)

    print(f'Nalezeno {len(video_paths)} video(í), EFM log: {efm_path.name}\n')

    errors = 0
    for i, video_path in enumerate(video_paths, 1):
        print(f'[{i}/{len(video_paths)}]', end=' ')
        ret = process_video(video_path, efm_path, args)
        if ret != 0:
            errors += 1

    print(f'\nDokončeno: {len(video_paths) - errors}/{len(video_paths)} úspěšně.')
    sys.exit(0 if errors == 0 else 1)


if __name__ == '__main__':
    main()
