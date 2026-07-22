#!/usr/bin/env python3
"""
raw2mp4_luma.py — převod Chronos RAW na MP4 s korektním jasem v nepravých barvách.

Klíčový rozdíl oproti raw2mp4.py:
  Y kanál (jas) = log-škálovaná naměřená data
  Cb/Cr kanály  = barva z colormapy
  → jas na monitoru odpovídá skutečnému signálu, barva přidává informaci navíc
  → výstup je yuv444p (bez chrominančního subsamplingu 4:2:0)

Použití:
  python3 raw2mp4_luma.py -w SIRKA -l VYSKA [přepínače] VZOR...

Přepínače:
  -p / --packed        12-bit packed vstup (výchozí: 16-bit)
  -w / --width         Šířka snímku
  -l / --length        Výška snímku
  -r / --fps           FPS výstupu (výchozí: 30)
  -q / --crf           CRF kvalita ffmpeg 0-51, 0=bezztrátové (výchozí: 18)
  --cmap NÁZEV         Colormap (inferno, plasma, hot, viridis, …; výchozí: inferno)
  -B / --bg-sub        Odečti průměrné pozadí (per-pixel temporální průměr)
  -L / --lightcurve    Přidá jasovou křivku s kurzorem pod video

Příklady:
  python3 raw2mp4_luma.py -w 928 -l 928 -p --cmap plasma -B -L vstup.raw
  python3 raw2mp4_luma.py -w 928 -l 928 -p -B -L '*.raw'
"""

import sys
import re
import getopt
import glob
import subprocess
import numpy as np
import matplotlib.cm as cm
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
from datetime import datetime, timedelta


# ── Textový overlay ───────────────────────────────────────────────────────────

_FONT_PATHS = [
    '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
    '/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf',
    '/usr/share/fonts/truetype/freefont/FreeMono.ttf',
]

def _load_font(size: int = 16) -> ImageFont.FreeTypeFont:
    for path in _FONT_PATHS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()

_OVERLAY_FONT = _load_font(16)


def parse_filename_time(stem: str) -> datetime | None:
    """Parsuje čas z názvu souboru ve formátu YYYY-MM-DD_HH-MM-SS_MICROSECONDS."""
    m = re.match(r'(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})_(\d+)', stem)
    if m:
        us = min(int(m[7]), 999999)
        return datetime(int(m[1]), int(m[2]), int(m[3]),
                        int(m[4]), int(m[5]), int(m[6]), us)
    return None


def _time_str(frame_num: int, n_frames: int,
              base_dt: datetime | None, frame_us: float) -> str:
    if base_dt is not None:
        offset_s = (frame_num - n_frames / 2) * frame_us * 1e-6
        t = base_dt + timedelta(seconds=offset_s)
        return t.strftime('%H:%M:%S.') + f'{t.microsecond:06d}'
    else:
        return f'{frame_num * frame_us * 1e-6:.5f} s'


def draw_overlay_yuv(y: np.ndarray, cb: np.ndarray, cr: np.ndarray,
                     frame_num: int, n_frames: int,
                     base_dt: datetime | None, frame_us: float):
    """
    Vlevo dole: číslo snímku. Vpravo dole: čas.
    Text do Y roviny, Cb=Cr=128 na místech textu — bez barevného přetečení.
    """
    h, w = y.shape
    left  = f'frame {frame_num}'
    right = _time_str(frame_num, n_frames, base_dt, frame_us)
    yp    = h - 22

    y_img = Image.fromarray(y, mode='L')
    draw  = ImageDraw.Draw(y_img)

    for dx, dy, col in ((1, 1, 0), (0, 0, 255)):
        draw.text((8 + dx, yp + dy), left, fill=col, font=_OVERLAY_FONT)

    tw = _OVERLAY_FONT.getlength(right)
    xr = int(w - tw - 8)
    for dx, dy, col in ((1, 1, 0), (0, 0, 255)):
        draw.text((xr + dx, yp + dy), right, fill=col, font=_OVERLAY_FONT)

    y_new = np.array(y_img)
    changed = y_new != y
    cb_new = cb.copy()
    cr_new = cr.copy()
    cb_new[changed] = 128
    cr_new[changed] = 128
    return y_new, cb_new, cr_new


# ── Colormap LUT ──────────────────────────────────────────────────────────────

def make_lut(cmap_name: str) -> np.ndarray:
    """256-položková RGB LUT. Index 0 = černá, zbytek = zvolená colormap."""
    base = cm.get_cmap(cmap_name)
    colors = np.vstack([
        [[0.0, 0.0, 0.0, 1.0]],
        base(np.linspace(0, 1, 255)),
    ])
    custom = LinearSegmentedColormap.from_list(f'black_{cmap_name}', colors, N=256)
    return (custom(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


def make_cbcr_luts(lut_rgb: np.ndarray):
    """
    Z RGB LUT předpočítá Cb a Cr LUT (BT.601 full-range).
    Umožňuje rychlé obarvení snímku bez per-frame float výpočtů.
    """
    r = lut_rgb[:, 0].astype(np.float32)
    g = lut_rgb[:, 1].astype(np.float32)
    b = lut_rgb[:, 2].astype(np.float32)
    cb = (-0.168736*r - 0.331264*g + 0.500000*b + 128).clip(0, 255).astype(np.uint8)
    cr = ( 0.500000*r - 0.418688*g - 0.081312*b + 128).clip(0, 255).astype(np.uint8)
    return cb, cr


_LOG_NORM = 255.0 / np.log1p(1.0)


def render_yuv_planes(frame_2d, cb_lut, cr_lut, bg=None, bg_scale=None):
    """
    Vrátí (Y, Cb, Cr) jako (H, W) uint8 pole.

    Y  = log-škálovaný naměřený signál — jas odpovídá datům.
    Cb/Cr = barva z colormapy přes předpočítané LUT.
    """
    if bg is not None:
        normalized = np.clip(frame_2d.astype(np.float32) - bg, 0, None) / (bg_scale + 1e-9)
    else:
        normalized = frame_2d.astype(np.float32) / 65535.0

    y = (np.log1p(normalized) * _LOG_NORM).clip(0, 255).astype(np.uint8)
    cb = cb_lut[y]
    cr = cr_lut[y]
    return y, cb, cr


def rgb_to_yuv_planes(rgb: np.ndarray):
    """(H, W, 3) uint8 RGB → (Y, Cb, Cr) jako (H, W) uint8 pole (BT.601)."""
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    y  = ( 0.299000*r + 0.587000*g + 0.114000*b       ).clip(0, 255).astype(np.uint8)
    cb = (-0.168736*r - 0.331264*g + 0.500000*b + 128 ).clip(0, 255).astype(np.uint8)
    cr = ( 0.500000*r - 0.418688*g - 0.081312*b + 128 ).clip(0, 255).astype(np.uint8)
    return y, cb, cr


def pack_yuv444p(y, cb, cr) -> bytes:
    """Zabalí tři (H, W) roviny do planárního yuv444p streamu pro ffmpeg."""
    return np.concatenate([y.ravel(), cb.ravel(), cr.ravel()]).tobytes()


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
    """Přečte všechny snímky, vrátí jasovou křivku a volitelně pozadí."""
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
            cb_lut, cr_lut, lc=False, strip_height=80, bg_sub=False, frame_us=None):
    output_file = input_file.with_suffix('.mp4')
    n_pixels = width * height
    read_fn = read_frame_12bit if packed else read_frame_16bit

    print(f'\n[{input_file.name}] → {output_file.name}')

    frame_bytes = width * height * 3 // 2 if packed else width * height * 2
    n_frames = input_file.stat().st_size // frame_bytes
    base_dt = parse_filename_time(input_file.stem)

    lc_strip = None
    background = None
    bg_scale = None

    if lc or bg_sub:
        print('  [1/2] první průchod...', end='', flush=True)
        brightnesses, background, n_frames = first_pass(
            input_file, width, height, packed, need_background=bg_sub)
        if lc:
            lc_strip = make_lc_strip(brightnesses, width, strip_height)
        if bg_sub:
            bg_scale = float(background.mean())
        print(f' {n_frames} snímků' + (f', bg={bg_scale:.0f}' if bg_sub else ''))

    out_height = height + strip_height if lc else height
    pass_tag = '[2/2] ' if (lc or bg_sub) else ''

    ffmpeg = subprocess.Popen([
        'ffmpeg', '-y',
        '-f', 'rawvideo',
        '-pix_fmt', 'yuv444p',
        '-s', f'{width}x{out_height}',
        '-r', str(fps),
        '-i', 'pipe:0',
        '-pix_fmt', 'yuv444p',
        '-crf', str(crf),
        '-preset', 'slow',
        str(output_file)
    ], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    frame_num = 0
    with open(input_file, 'rb') as f:
        while True:
            frame = read_fn(f, n_pixels)
            if frame is None:
                break

            frame_2d = frame.reshape(height, width)
            y, cb, cr = render_yuv_planes(frame_2d, cb_lut, cr_lut, background, bg_scale)

            y, cb, cr = draw_overlay_yuv(y, cb, cr, frame_num, n_frames, base_dt, frame_us)

            if lc:
                x_cur = int(frame_num * (width - 1) / max((n_frames or 1) - 1, 1))
                saved_col = lc_strip[:, x_cur].copy()
                lc_strip[:, x_cur] = [255, 220, 0]
                y_s, cb_s, cr_s = rgb_to_yuv_planes(lc_strip)
                lc_strip[:, x_cur] = saved_col
                y  = np.vstack([y,  y_s])
                cb = np.vstack([cb, cb_s])
                cr = np.vstack([cr, cr_s])

            ffmpeg.stdin.write(pack_yuv444p(y, cb, cr))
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
    cmap_name = 'inferno'
    lc = False
    bg_sub = False
    frame_us = 620.090946672179  # µs/frame — výchozí pro Chronos 1.4 @ 928×928

    try:
        opts, args = getopt.getopt(sys.argv[1:], 'pw:l:h:r:q:LB',
                                   ['packed', 'width=', 'length=', 'height=',
                                    'fps=', 'crf=', 'cmap=', 'lightcurve', 'bg-sub',
                                    'frame-us='])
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
        elif o == '--cmap':
            cmap_name = a
        elif o in ('-L', '--lightcurve'):
            lc = True
        elif o in ('-B', '--bg-sub'):
            bg_sub = True
        elif o == '--frame-us':
            frame_us = float(a)

    if not args or width is None or height is None:
        print(__doc__, file=sys.stderr)
        sys.exit(1)

    lut_rgb = make_lut(cmap_name)
    cb_lut, cr_lut = make_cbcr_luts(lut_rgb)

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

    flags = [f'cmap: {cmap_name}, Y=data / Cb+Cr=barva (yuv444p)']
    if bg_sub:
        flags.insert(0, 'bg-subtraction')
    if lc:
        flags.append('jasová křivka')

    print(f'Nalezeno {len(input_files)} soubor(ů), {width}×{height}, '
          f'{"12-bit packed" if packed else "16-bit"}, {fps} fps, CRF {crf}'
          f'\n  {", ".join(flags)}')

    errors = 0
    for i, path in enumerate(input_files, 1):
        print(f'[{i}/{len(input_files)}]', end=' ')
        ret = convert(path, width, height, packed, fps, crf,
                      cb_lut, cr_lut, lc, bg_sub=bg_sub, frame_us=frame_us)
        if ret != 0:
            errors += 1

    print(f'\nDokončeno: {len(input_files) - errors}/{len(input_files)} úspěšně.')
    sys.exit(0 if errors == 0 else 1)


if __name__ == '__main__':
    main()
