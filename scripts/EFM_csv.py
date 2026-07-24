# %%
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
args, _ = parser.parse_known_args()

CSV_FILE = args.csv_file
T_START  = _parse_time(args.start) if args.start else None
T_END    = _parse_time(args.end)   if args.end   else None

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

#boundary_first = np.array([i * n_cols           for i in range(len(ts_corr)) if i * n_cols < len(wave)])
#boundary_last  = np.array([i * n_cols + n_cols - 1 for i in range(len(ts_corr)) if i * n_cols + n_cols - 1 < len(wave)])

# %%
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(wave_dt, wave,
        linewidth=0.4, marker='.', markersize=1,
        color="gray", label="Waveform")
ax.plot(wave_dt[highlight_idx], wave[highlight_idx],
        '-o', linewidth=1, markersize=2,
        label=f"Phase samples (idx={phase_index})")
#ax.scatter(wave_dt[boundary_first], wave[boundary_first],
#           s=6, color="lime", zorder=3, label="první vzorek řádku")
#ax.scatter(wave_dt[boundary_last],  wave[boundary_last],
#           s=6, color="red",  zorder=3, label="poslední vzorek řádku")
ax.set_xlabel("UTC time")
ax.set_ylabel("Waveform [ADU]")
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S.%f'))
fig.autofmt_xdate()
ax.legend(loc="upper right")
plt.title(Path(CSV_FILE).name)
plt.tight_layout()
plt.show()
