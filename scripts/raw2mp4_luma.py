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
  --lc-skip N          Počet úvodních (přepálených) snímků vyloučených
                        z výpočtu rozsahu osy Y jasové křivky (výchozí: 10)
  --ref-time T         Absolutní čas (ISO nebo unix timestamp) přiřazený
                        snímku --ref-frame (bez zadání --ref-frame = prostřední
                        snímek); časy ostatních snímků (i výstupní název podle
                        prostředního snímku — stejná konvence jako u vstupu)
                        se od něj dopočítají přes --frame-us. Bez zadání
                        --ref-time zůstává čas i název podle jména vstupního
                        souboru jako doteď.
  --ref-frame N        Index snímku, ke kterému se vztahuje --ref-time. Když
                        je zadán SAMOTNÝ (bez --ref-time), znamená to, že čas
                        z názvu souboru platí pro snímek N, ne pro prostřední
                        jako jinak — výstupní název se podle toho přepočítá.
  --gamma G            Gamma korekce jasu před log-škálováním, G < 1 zesvětlí
                        stíny (výchozí: 0.5). G = 1.0 = beze změny (původní
                        chování).

Příklady:
  python3 raw2mp4_luma.py -w 928 -l 928 -p --cmap plasma -B -L vstup.raw
  python3 raw2mp4_luma.py -w 928 -l 928 -p -B -L '*.raw'
  # snímek 500 videa odpovídá reálnému času 10:33:12.500000 UTC
  python3 raw2mp4_luma.py -w 928 -l 928 -p -B -L \\
      --ref-time "2026-07-01T10:33:12.500000+00:00" --ref-frame 500 vstup.raw
  # čas z názvu souboru ve skutečnosti platí pro snímek 500, ne pro prostřední
  python3 raw2mp4_luma.py -w 928 -l 928 -p -B -L --ref-frame 500 vstup.raw
"""

import sys
import re
import getopt
import glob
import subprocess
import numpy as np
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
from datetime import datetime, timezone, timedelta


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


_FNAME_TIME_RE = re.compile(r'(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})_(\d+)')


def parse_filename_time(stem: str) -> datetime | None:
    """Parsuje čas z názvu souboru ve formátu YYYY-MM-DD_HH-MM-SS_MICROSECONDS."""
    m = _FNAME_TIME_RE.match(stem)
    if m:
        us = min(int(m[7]), 999999)
        return datetime(int(m[1]), int(m[2]), int(m[3]),
                        int(m[4]), int(m[5]), int(m[6]), us)
    return None


def format_output_name(orig_stem: str, dt: datetime) -> str:
    """
    Sestaví jméno výstupu (bez přípony) z absolutního času, ve stejném
    formátu YYYY-MM-DD_HH-MM-SS_MICROSECONDS jako vstupní soubory. Případný
    zbytek původního jména za časovou značkou (např. '-lightning') se zachová.
    """
    m = _FNAME_TIME_RE.match(orig_stem)
    suffix = orig_stem[m.end():] if m else ''
    stamp = (f'{dt.year:04d}-{dt.month:02d}-{dt.day:02d}_'
             f'{dt.hour:02d}-{dt.minute:02d}-{dt.second:02d}_{dt.microsecond:06d}')
    return stamp + suffix


def parse_time_arg(s: str) -> datetime:
    """
    ISO string nebo unix timestamp → naive datetime (UTC bez tzinfo),
    konzistentně s parse_filename_time.
    """
    try:
        return datetime.fromtimestamp(float(s), tz=timezone.utc).replace(tzinfo=None)
    except ValueError:
        dt = datetime.fromisoformat(s.replace('Z', '+00:00'))
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt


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
    base = mpl.colormaps[cmap_name]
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


def render_yuv_planes(frame_2d, cb_lut, cr_lut, bg=None, bg_scale=None, gamma=1.0):
    """
    Vrátí (Y, Cb, Cr) jako (H, W) uint8 pole.

    Y  = log-škálovaný naměřený signál — jas odpovídá datům.
    Cb/Cr = barva z colormapy přes předpočítané LUT.

    gamma < 1 zesvětlí stíny (normalized ** gamma před log1p) — na tmavé
    noční scéně bez toho log1p samo o sobě natlačí většinu obrazu blízko
    k nule. gamma = 1.0 nemění nic (výchozí chování).
    """
    if bg is not None:
        normalized = np.clip(frame_2d.astype(np.float32) - bg, 0, None) / (bg_scale + 1e-9)
    else:
        normalized = frame_2d.astype(np.float32) / 65535.0

    if gamma != 1.0:
        normalized = np.power(normalized, gamma, dtype=np.float32)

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

def make_lc_strip(brightnesses, width, strip_height, skip_frames=10):
    """
    Předrenderuje pozadí jasové křivky jako (strip_height × width × 3) RGB.

    Čára se kreslí přes všechny snímky (ne po převzorkování na šířku pásu),
    takže i krátký záblesk mezi dvěma sousedními sloupci pixelů zůstane
    vidět jako součást spojnice, místo aby zanikl při resamplingu.

    Rozsah osy Y (b_min/b_max) se počítá bez prvních `skip_frames` snímků —
    ty bývají u Chronosu přepálené (auto-expozice se teprve ustaluje) a
    jinak by samy natáhly škálu tak, že zbytek křivky splácne k nule.
    Přepálené snímky se i tak vykreslí, jen se ořežou na horní okraj pásu.
    """
    n = len(brightnesses)
    b_log = np.log1p(brightnesses / 65535.0)
    ref = b_log[skip_frames:] if n > skip_frames else b_log
    b_min, b_max = ref.min(), ref.max()
    b_norm = ((b_log - b_min) / max(b_max - b_min, 1e-9)).clip(0, 1)

    margin = 6
    x_coords = np.arange(n) * (width - 1) / max(n - 1, 1)
    y_coords = (1 - b_norm) * (strip_height - 2 * margin) + margin

    img = Image.new('RGB', (width, strip_height), (20, 20, 20))
    draw = ImageDraw.Draw(img)
    points = list(zip(x_coords.tolist(), y_coords.tolist()))
    if len(points) > 1:
        draw.line(points, fill=(0, 210, 90), width=3)
    elif points:
        draw.point(points, fill=(0, 210, 90))

    return np.array(img)


# ── Hlavní převod ─────────────────────────────────────────────────────────────

def convert(input_file, width, height, packed, fps, crf,
            cb_lut, cr_lut, lc=False, strip_height=80, bg_sub=False, frame_us=None,
            lc_skip=10, ref_time=None, ref_frame=None, gamma=1.0):
    n_pixels = width * height
    read_fn = read_frame_12bit if packed else read_frame_16bit

    frame_bytes = width * height * 3 // 2 if packed else width * height * 2
    n_frames = input_file.stat().st_size // frame_bytes
    base_dt = parse_filename_time(input_file.stem)

    if ref_time is not None:
        # absolutní čas přiřazený snímku ref_frame (bez zadání = prostřední
        # snímek) → dopočítej čas prostředního snímku (base_dt), stejná
        # konvence jako u názvu bez korekce
        ref_dt = parse_time_arg(ref_time)
        rf = ref_frame if ref_frame is not None else n_frames / 2
        frame0_dt = ref_dt - timedelta(seconds=rf * frame_us * 1e-6)
        base_dt = frame0_dt + timedelta(seconds=(n_frames / 2) * frame_us * 1e-6)
        output_file = input_file.with_name(format_output_name(input_file.stem, base_dt) + '.mp4')
    elif ref_frame is not None:
        # --ref-time nezadáno: čas z názvu souboru platí pro snímek ref_frame
        # (ne pro prostřední, jako jinak) → dopočítej opravený prostřední snímek
        if base_dt is None:
            print(f'Chyba: z názvu souboru "{input_file.name}" se nepodařilo rozparsovat čas '
                  f'potřebný pro --ref-frame.', file=sys.stderr)
            return 1
        frame0_dt = base_dt - timedelta(seconds=ref_frame * frame_us * 1e-6)
        base_dt = frame0_dt + timedelta(seconds=(n_frames / 2) * frame_us * 1e-6)
        output_file = input_file.with_name(format_output_name(input_file.stem, base_dt) + '.mp4')
    else:
        output_file = input_file.with_suffix('.mp4')

    print(f'\n[{input_file.name}] → {output_file.name}')

    lc_strip = None
    background = None
    bg_scale = None

    if lc or bg_sub:
        print('  [1/2] první průchod...', end='', flush=True)
        brightnesses, background, n_frames = first_pass(
            input_file, width, height, packed, need_background=bg_sub)
        if lc:
            lc_strip = make_lc_strip(brightnesses, width, strip_height, skip_frames=lc_skip)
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
            y, cb, cr = render_yuv_planes(frame_2d, cb_lut, cr_lut, background, bg_scale, gamma)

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
    lc_skip = 10
    bg_sub = False
    frame_us = 620.090946672179  # µs/frame — výchozí pro Chronos 1.4 @ 928×928
    ref_time = None
    ref_frame = None
    gamma = 0.5

    try:
        opts, args = getopt.getopt(sys.argv[1:], 'pw:l:h:r:q:LB',
                                   ['packed', 'width=', 'length=', 'height=',
                                    'fps=', 'crf=', 'cmap=', 'lightcurve', 'bg-sub',
                                    'frame-us=', 'lc-skip=', 'ref-time=', 'ref-frame=',
                                    'gamma='])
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
        elif o == '--lc-skip':
            lc_skip = int(a)
        elif o == '--ref-time':
            ref_time = a
        elif o == '--ref-frame':
            ref_frame = int(a)
        elif o == '--gamma':
            gamma = float(a)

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
    if ref_time is not None:
        rf_desc = ref_frame if ref_frame is not None else 'prostřední'
        flags.append(f'referenční čas: snímek {rf_desc} = {ref_time} '
                     f'(výstup pojmenován podle prostředního snímku)')
    elif ref_frame is not None:
        flags.append(f'čas z názvu souboru platí pro snímek {ref_frame} '
                     f'(výstup pojmenován podle prostředního snímku)')
    if gamma != 1.0:
        flags.append(f'gamma {gamma}')

    print(f'Nalezeno {len(input_files)} soubor(ů), {width}×{height}, '
          f'{"12-bit packed" if packed else "16-bit"}, {fps} fps, CRF {crf}'
          f'\n  {", ".join(flags)}')

    errors = 0
    for i, path in enumerate(input_files, 1):
        print(f'[{i}/{len(input_files)}]', end=' ')
        ret = convert(path, width, height, packed, fps, crf,
                      cb_lut, cr_lut, lc, bg_sub=bg_sub, frame_us=frame_us, lc_skip=lc_skip,
                      ref_time=ref_time, ref_frame=ref_frame, gamma=gamma)
        if ret != 0:
            errors += 1

    print(f'\nDokončeno: {len(input_files) - errors}/{len(input_files)} úspěšně.')
    sys.exit(0 if errors == 0 else 1)


if __name__ == '__main__':
    main()
