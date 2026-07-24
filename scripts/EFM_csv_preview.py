# %%
"""
EFM_csv_preview.py — rychlý náhled waveformu z EFM CSV/log souboru.

Stejné zpracování jako EFM_csv.py, ale před vykreslením se waveform
zredukuje metodou min/max decimace na PREVIEW_POINTS bodů — vhodné
pro rychlý náhled velkých souborů, kde by vykreslení všech bodů
(a jejich markerů) trvalo dlouho.
"""
import csv
import argparse
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timezone
from pathlib import Path

# %%
def _parse_time(s: str) -> float:
    """ISO string nebo Unix timestamp → float sekund."""
    try:
        return float(s)
    except ValueError:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()

parser = argparse.ArgumentParser()
parser.add_argument("csv_file", nargs="?",
                    default="/media/kakl/Seagate Basic/AUTO1/0719_bourka_D3/efm/0717_praha.log")
parser.add_argument("--start", default=None, help="Začátek okna (Unix ts nebo ISO)")
parser.add_argument("--end",   default=None, help="Konec okna (Unix ts nebo ISO)")
parser.add_argument("--points", type=int, default=4000,
                    help="Cílový počet bodů waveformu v náhledu (výchozí: 4000)")
args, _ = parser.parse_known_args()

CSV_FILE = args.csv_file
T_START  = _parse_time(args.start) if args.start else None
T_END    = _parse_time(args.end)   if args.end   else None
PREVIEW_POINTS = args.points

n_cols     = 40
n_periods  = 1
PHASE_LEN  = n_cols // n_periods
phase_index = 10

print(f"Soubor: {CSV_FILE}")
print(f"Okno:   {T_START} – {T_END}  (None = celý soubor)")

# %%
timestamps = []
waveforms  = []

with open(CSV_FILE, newline="") as f:
    reader = csv.reader(f)
    for row in reader:
        if not row:
            continue
        try:
            t = float(row[0])
            samples = [float(x) for x in row[1:n_cols + 1]]
        except ValueError:
            continue
        if T_START is not None and t < T_START:
            continue
        if T_END is not None and t > T_END:
            continue
        timestamps.append(t)
        waveforms.append(samples)

if not timestamps:
    raise RuntimeError("Žádná data v zadaném okně")

ts_s = np.array(timestamps, dtype=np.float64)
wf   = np.array(waveforms,  dtype=np.float64)
print(f"Načteno {len(ts_s)} paketů, {wf.shape[1]} vzorků/paket")

# %%
t_start = ts_s[0]
t_end   = ts_s[-1]
dts = np.diff(ts_s)
dts = np.insert(dts, 0, np.median(dts))

win = 9
kernel = np.ones(win) / win
dts_smooth = np.convolve(dts, kernel, mode="same")

ts_corr = np.zeros_like(ts_s)
ts_corr[0] = t_start
for i in range(1, len(ts_s)):
    ts_corr[i] = ts_corr[i - 1] + dts_smooth[i]

scale = (t_end - t_start) / (ts_corr[-1] - ts_corr[0])
ts_corr = t_start + (ts_corr - ts_corr[0]) * scale

# %%
wave    = wf.ravel()
wave_ts = np.zeros(len(wave), dtype=np.float64)
for i in range(len(ts_corr)):
    base   = i * n_cols
    t0_pkt = ts_corr[i]
    if i < len(ts_corr) - 1:
        t1_pkt = ts_corr[i + 1]
    else:
        t1_pkt = ts_corr[i] + (ts_corr[i] - ts_corr[i - 1] if i > 0 else 1e-3)
    dt = (t1_pkt - t0_pkt) / n_cols
    wave_ts[base:base + n_cols] = t0_pkt + np.arange(n_cols) * dt

wave_dt = np.array([datetime.utcfromtimestamp(t) for t in wave_ts])

# %%
highlight_idx = []
for i in range(len(ts_corr)):
    for p in range(n_periods):
        local_idx  = int(p * PHASE_LEN + phase_index)
        global_idx = i * n_cols + local_idx
        if global_idx < len(wave):
            highlight_idx.append(global_idx)
highlight_idx = np.array(highlight_idx)

# %%
def minmax_decimate(x, y, n_out):
    """
    Zredukuje (x, y) na ~n_out bodů metodou min/max po binech.
    Z každého binu vezme min i max (v časovém pořadí), takže i úzký
    extrém (výboj) mezi vzorky zůstane v obálce vidět — na rozdíl od
    prostého probírání (y[::krok]), kde by mohl padnout mezi vzorky.
    """
    n = len(y)
    n_bins = max(n_out // 2, 1)
    if n <= 2 * n_bins:
        return x, y
    edges = np.linspace(0, n, n_bins + 1).astype(int)
    out_x = np.empty(2 * n_bins, dtype=x.dtype)
    out_y = np.empty(2 * n_bins, dtype=y.dtype)
    k = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        seg = y[lo:hi]
        i_min, i_max = lo + np.argmin(seg), lo + np.argmax(seg)
        if i_min <= i_max:
            out_x[k], out_y[k] = x[i_min], y[i_min]
            out_x[k + 1], out_y[k + 1] = x[i_max], y[i_max]
        else:
            out_x[k], out_y[k] = x[i_max], y[i_max]
            out_x[k + 1], out_y[k + 1] = x[i_min], y[i_min]
        k += 2
    return out_x[:k], out_y[:k]

wave_dt_ds, wave_ds = minmax_decimate(wave_dt, wave, PREVIEW_POINTS)
print(f"Náhled: {len(wave)} → {len(wave_ds)} bodů (min/max decimace)")

# %%
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(wave_dt_ds, wave_ds,
        linewidth=0.4,
        color="gray", label="Waveform (náhled)")
ax.plot(wave_dt[highlight_idx], wave[highlight_idx],
        '-', linewidth=1, markersize=2,
        label=f"Phase samples (idx={phase_index})")
ax.set_xlabel("UTC time")
ax.set_ylabel("Waveform [ADU]")
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S.%f'))
fig.autofmt_xdate()
ax.legend(loc="upper right")
plt.title(Path(CSV_FILE).name + " (náhled)")
plt.tight_layout()
plt.show()
