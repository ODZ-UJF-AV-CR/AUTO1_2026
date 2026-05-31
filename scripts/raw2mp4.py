#!/usr/bin/env python3
"""
raw2mp4.py — převod Chronos RAW přímo na MP4 bez dočasných souborů.

Použití:
  python3 raw2mp4.py -w SIRKA -l VYSKA [přepínače] VZOR...

  VZOR může být hvězdičková notace nebo konkrétní soubory.
  Každý .raw soubor se převede na .mp4 se stejným jménem.

Přepínače:
  -p / --packed        12-bit packed vstup (výchozí: 16-bit)
  -w / --width         Šířka snímku
  -l / --length        Výška snímku
  -r / --fps           FPS výstupu (výchozí: 30)
  -q / --crf           CRF kvalita ffmpeg 0-51, 0=bezztrátové (výchozí: 18)
  -C / --false-color   Logaritmické škálování + false color (výchozí cmap: inferno)
  --cmap NÁZEV         Colormap (inferno, plasma, hot, viridis, …)
  -B / --bg-sub        Odečti průměrné pozadí (per-pixel temporální průměr),
                       zobraz jen odchylky v log škále + barvách
  -L / --lightcurve    Přidá jasovou křivku s kurzorem pod video

Příklady:
  python3 raw2mp4.py -w 928 -l 928 -p '*.raw'
  python3 raw2mp4.py -w 928 -l 928 -p -B -L '*.raw'
  python3 raw2mp4.py -w 928 -l 928 -p -B --cmap plasma -L vstup.raw
"""

import sys
import getopt
import glob
import subprocess
import numpy as np
import matplotlib.cm as cm
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path


# ── Colormap LUT ──────────────────────────────────────────────────────────────

def make_lut(cmap_name: str) -> np.ndarray:
    """
    256-položková LUT: index → (R, G, B).

    Index 0 je vždy černý (žádná odchylka = tma), zbytek plynule přechází
    do zvolené colormapy. Funguje pro libovolnou cmap, i ty co nezačínají černou.
    """
    base = cm.get_cmap(cmap_name)
    colors = np.vstack([
        [[0.0, 0.0, 0.0, 1.0]],          # černá pro nulu
        base(np.linspace(0, 1, 255)),     # plná colormap pro hodnoty 1-255
    ])
    custom = LinearSegmentedColormap.from_list(f'black_{cmap_name}', colors, N=256)
    return (custom(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


_LOG_NORM = 255.0 / np.log1p(1.0)  # = 255 / log(2)


def log_colorize(frame_u16: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """uint16 (0-65535) → (H, W, 3) RGB přes log škálování a LUT."""
    normalized = frame_u16.astype(np.float32) / 65535.0
    idx = (np.log1p(normalized) * _LOG_NORM).clip(0, 255).astype(np.uint8)
    return lut[idx]


def log_colorize_diff(diff_f32: np.ndarray, lut: np.ndarray, scale: float) -> np.ndarray:
    """
    Kladný float diff → (H, W, 3) RGB v log škále.

    scale = background.mean(): 1 % nárůstu nad pozadí bude viditelný,
    100 % nárůstu dosáhne ~160/255, záblesk 10× pozadí → plná barva.
    """
    normalized = np.clip(diff_f32, 0, None) / (scale + 1e-9)
    idx = (np.log1p(normalized) * _LOG_NORM).clip(0, 255).astype(np.uint8)
    return lut[idx]


# ── Čtení RAW snímků ──────────────────────────────────────────────────────────

def read_frame_16bit(f, n_pixels):
    data = f.read(n_pixels * 2)
    if len(data) < n_pixels * 2:
        return None
    return np.frombuffer(data, dtype='<u2')


def read_frame_12bit(f, n_pixels):
    """Odpovídá pyraw2dng.py bpp=12: 3 byty → 2 pixely, hodnota = 12bit << 4."""
    data = f.read(n_pixels * 3 // 2)
    if len(data) < n_pixels * 3 // 2:
        return None
    raw = np.frombuffer(data, dtype=np.uint8)
    p0 = raw[0::3].astype(np.uint16)
    p1 = raw[1::3].astype(np.uint16)
    p2 = raw[2::3].astype(np.uint16)
    a = (p0 << 4) | ((p1 & 0xF0) << 8)
    b = (p2 << 8) | ((p1 & 0x0F) << 4)
    pixels = np.empty(n_pixels, dtype=np.uint16)
    pixels[0::2] = a
    pixels[1::2] = b
    return pixels


# ── První průchod ─────────────────────────────────────────────────────────────

def first_pass(input_file, width, height, packed, need_background=False):
    """
    Přečte všechny snímky jednou.

    Vrátí:
      brightnesses  – float32 pole průměrných jasů (jeden prvek / snímek)
      background    – float32 (height × width) per-pixel průměr, nebo None
      n_frames      – počet snímků
    """
    n_pixels = width * height
    read_fn = read_frame_12bit if packed else read_frame_16bit
    brightnesses = []
    acc = np.zeros(n_pixels, dtype=np.float64) if need_background else None

    with open(input_file, 'rb') as f:
        while True:
            frame = read_fn(f, n_pixels)
            if frame is None:
                break
            brightnesses.append(float(frame.mean()))
            if need_background:
                acc += frame.astype(np.float64)

    n = len(brightnesses)
    background = (acc / max(n, 1)).astype(np.float32).reshape(height, width) \
                 if need_background else None
    return np.array(brightnesses, dtype=np.float32), background, n


# ── Jasová křivka ─────────────────────────────────────────────────────────────

def make_lc_strip(brightnesses, width, strip_height):
    """Předrenderuje pozadí jasové křivky jako (strip_height × width × 3) RGB."""
    bg = np.full((strip_height, width, 3), [20, 20, 20], dtype=np.uint8)

    n = len(brightnesses)
    b_log = np.log1p(brightnesses / 65535.0)
    b_min, b_max = b_log.min(), b_log.max()
    b_norm = (b_log - b_min) / max(b_max - b_min, 1e-9)

    margin = 6
    x_coords = np.arange(width)
    fi = x_coords * (n - 1) / max(width - 1, 1)
    fi0 = fi.astype(int).clip(0, n - 1)
    fi1 = (fi0 + 1).clip(0, n - 1)
    b_interp = b_norm[fi0] * (1 - (fi - fi0)) + b_norm[fi1] * (fi - fi0)

    y_coords = ((1 - b_interp) * (strip_height - 2 * margin) + margin).astype(int)
    y_coords = y_coords.clip(0, strip_height - 1)

    curve_color = np.array([0, 210, 90], dtype=np.uint8)
    for dy in (-1, 0, 1):
        bg[(y_coords + dy).clip(0, strip_height - 1), x_coords] = curve_color

    return bg


# ── Hlavní převod ─────────────────────────────────────────────────────────────

def convert(input_file, width, height, packed, fps, crf,
            lut=None, lc=False, strip_height=80, bg_sub=False):
    output_file = input_file.with_suffix('.mp4')
    n_pixels = width * height
    read_fn = read_frame_12bit if packed else read_frame_16bit
    color_mode = lut is not None

    print(f'\n[{input_file.name}] → {output_file.name}')

    # ── První průchod (pokud potřeba) ─────────────────────────────────────────
    lc_strip = None
    background = None
    bg_scale = None
    n_frames = None

    if lc or bg_sub:
        print('  [1/2] první průchod...', end='', flush=True)
        brightnesses, background, n_frames = first_pass(
            input_file, width, height, packed, need_background=bg_sub)
        if lc:
            lc_strip = make_lc_strip(brightnesses, width, strip_height)
        if bg_sub:
            bg_scale = float(background.mean())
        print(f' {n_frames} snímků, bg={bg_scale:.0f}' if bg_sub else f' {n_frames} snímků')

    needs_rgb = color_mode or bg_sub or lc
    out_height = height + strip_height if lc else height
    pix_fmt_in = 'rgb24' if needs_rgb else 'gray'
    pass_tag = '[2/2] ' if (lc or bg_sub) else ''

    ffmpeg = subprocess.Popen([
        'ffmpeg', '-y',
        '-f', 'rawvideo',
        '-pix_fmt', pix_fmt_in,
        '-s', f'{width}x{out_height}',
        '-r', str(fps),
        '-i', 'pipe:0',
        '-pix_fmt', 'yuv420p',
        '-crf', str(crf),
        '-preset', 'slow',
        str(output_file)
    ], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    # ── Druhý průchod ─────────────────────────────────────────────────────────
    frame_num = 0
    with open(input_file, 'rb') as f:
        while True:
            frame = read_fn(f, n_pixels)
            if frame is None:
                break

            frame_2d = frame.reshape(height, width)

            # Výpočet RGB části videa
            if bg_sub:
                diff = frame_2d.astype(np.float32) - background
                video_part = log_colorize_diff(diff, lut, bg_scale)
            elif color_mode:
                video_part = log_colorize(frame_2d, lut)
            elif lc:
                gray_8 = (frame_2d >> 8).astype(np.uint8)
                video_part = np.stack([gray_8, gray_8, gray_8], axis=-1)
            else:
                ffmpeg.stdin.write((frame_2d >> 8).astype(np.uint8).tobytes())
                frame_num += 1
                if frame_num % 50 == 0:
                    print(f'\r  {frame_num} snímků...', end='', flush=True)
                continue

            # Přidání jasové křivky s kurzorem
            if lc:
                x_cur = int(frame_num * (width - 1) / max((n_frames or 1) - 1, 1))
                saved_col = lc_strip[:, x_cur].copy()
                lc_strip[:, x_cur] = [255, 220, 0]
                out = np.vstack([video_part, lc_strip])
                lc_strip[:, x_cur] = saved_col
            else:
                out = video_part

            ffmpeg.stdin.write(out.tobytes())
            frame_num += 1
            if frame_num % 50 == 0:
                print(f'\r  {pass_tag}{frame_num} snímků...', end='', flush=True)

    ffmpeg.stdin.close()
    ret = ffmpeg.wait()
    if ret == 0:
        size_mb = output_file.stat().st_size / 1024 / 1024
        print(f'\r  {pass_tag}{frame_num} snímků → {size_mb:.1f} MB')
    else:
        print(f'\r  chyba ffmpeg (kód {ret})', file=sys.stderr)
    return ret


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    width = None
    height = None
    fps = 30
    crf = 18
    packed = False
    false_color = False
    cmap_name = 'inferno'
    lc = False
    bg_sub = False

    try:
        opts, args = getopt.getopt(sys.argv[1:], 'pw:l:h:r:q:CLB',
                                   ['packed', 'width=', 'length=', 'height=',
                                    'fps=', 'crf=', 'false-color', 'cmap=',
                                    'lightcurve', 'bg-sub'])
    except getopt.error as e:
        print(f'Chyba: {e}', file=sys.stderr)
        sys.exit(1)

    for o, a in opts:
        if o in ('-p', '--packed'):
            packed = True
        elif o in ('-w', '--width'):
            width = int(a)
        elif o in ('-l', '-h', '--length', '--height'):
            height = int(a)
        elif o in ('-r', '--fps'):
            fps = int(a)
        elif o in ('-q', '--crf'):
            crf = int(a)
        elif o in ('-C', '--false-color'):
            false_color = True
        elif o == '--cmap':
            cmap_name = a
            false_color = True
        elif o in ('-L', '--lightcurve'):
            lc = True
        elif o in ('-B', '--bg-sub'):
            bg_sub = True

    if not args or width is None or height is None:
        print(__doc__, file=sys.stderr)
        sys.exit(1)

    # bg-sub vždy potřebuje colormap — použij inferno jako default
    if bg_sub:
        false_color = True

    lut = make_lut(cmap_name) if false_color else None

    input_files = []
    for pattern in args:
        matches = sorted(glob.glob(pattern))
        if matches:
            input_files.extend(Path(m) for m in matches)
        else:
            input_files.append(Path(pattern))

    if not input_files:
        print('Žádné soubory neodpovídají zadanému vzoru.', file=sys.stderr)
        sys.exit(1)

    flags = []
    if bg_sub:
        flags.append('bg-subtraction')
    if false_color:
        flags.append(f'false color: {cmap_name} (log)')
    if lc:
        flags.append('jasová křivka')

    print(f'Nalezeno {len(input_files)} soubor(ů), {width}×{height}, '
          f'{"12-bit packed" if packed else "16-bit"}, {fps} fps, CRF {crf}'
          + (f', {", ".join(flags)}' if flags else ''))

    errors = 0
    for i, path in enumerate(input_files, 1):
        print(f'[{i}/{len(input_files)}]', end=' ')
        ret = convert(path, width, height, packed, fps, crf, lut, lc, bg_sub=bg_sub)
        if ret != 0:
            errors += 1

    print(f'\nDokončeno: {len(input_files) - errors}/{len(input_files)} úspěšně.')
    sys.exit(0 if errors == 0 else 1)


if __name__ == '__main__':
    main()
