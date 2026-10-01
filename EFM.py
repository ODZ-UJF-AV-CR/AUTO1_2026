import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timezone
from pathlib import Path

# =========================
# Configuration
# =========================
H5_FILE = "/storage/archive/stations/Musala/THUNDERMILL/waveform/2025/06/27/THUNDERMILL01_20250627_1440.h5"
T_START = "2025-06-27 14:40:11.0"
T_END   = "2025-06-27 14:40:13.0"

#H5_FILE = "/storage/archive/stations/Musala/THUNDERMILL/waveform/2025/06/27/THUNDERMILL01_20250627_1600.h5"
#T_START = "2025-06-27 16:06:37.0"
#T_END   = "2025-06-27 16:06:39.0"
#T_START = "2025-06-27 16:06:38.3"
#T_END   = "2025-06-27 16:06:38.9"
#T_START = "2025-06-27 16:06:20.0"
#T_END   = "2025-06-27 16:06:59.0"
#T_START = "2025-06-27 16:06:38.2"
#T_END   = "2025-06-27 16:06:38.35"

#H5_FILE = "/storage/archive/stations/Musala/THUNDERMILL/waveform/2025/06/27/THUNDERMILL01_20250627_1550.h5"
#T_START = "2025-06-27 15:54:55.3"
#T_END   = "2025-06-27 15:54:56.0"

n_cols = 111
PHASE_LEN = n_cols / 3
phase_index = 11

# =========================
# Time parser
# =========================
def utc_timestamp(timestr):
    timestr = timestr.replace("Z", "+00:00")
    dt = datetime.fromisoformat(timestr)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()

# =========================
# Load data
# =========================
t0 = utc_timestamp(T_START)
t1 = utc_timestamp(T_END)
with h5py.File(H5_FILE, "r") as f:
    wf = f["waveform"][:]
    ts = f["metadata"]["timestamp"][:]
ts = ts.astype(np.float64)
mask = (ts >= t0 * 1000) & (ts <= t1 * 1000)
wf = wf[mask]
ts = ts[mask]
print("Selected rows:", len(ts))
if len(ts) == 0:
    raise RuntimeError("No data in window")

# =========================
# Trim valid samples
# =========================
wf = wf[:, :n_cols]

# =========================
# Time reconstruction (smoothed packet clock + fixed boundaries)
# =========================
ts_s = ts / 1000.0
t_start = ts_s[0]
t_end = ts_s[-1]
dts = np.diff(ts_s)
dts = np.insert(dts, 0, np.median(np.diff(ts_s)))

win = 9
kernel = np.ones(win) / win
dts_smooth = np.convolve(dts, kernel, mode="same")

ts_corr = np.zeros_like(ts_s)
ts_corr[0] = t_start
for i in range(1, len(ts_s)):
    ts_corr[i] = ts_corr[i - 1] + dts_smooth[i]

scale = (t_end - t_start) / (ts_corr[-1] - ts_corr[0])
ts_corr = t_start + (ts_corr - ts_corr[0]) * scale

# =========================
# Build waveform time axis
# =========================
wave = wf.astype(np.float64).ravel()
wave_ts = np.zeros(len(wave), dtype=np.float64)
for i in range(len(ts_corr)):
    base = i * n_cols
    t0_pkt = ts_corr[i]
    if i < len(ts_corr) - 1:
        t1_pkt = ts_corr[i + 1]
    else:
        t1_pkt = ts_corr[i] + (ts_corr[i] - ts_corr[i - 1] if i > 0 else 1e-3)
    dt = (t1_pkt - t0_pkt) / n_cols
    wave_ts[base:base + n_cols] = t0_pkt + np.arange(n_cols) * dt

wave_dt = np.array([datetime.utcfromtimestamp(t) for t in wave_ts])

# =========================
# SELECT INDICES TO HIGHLIGHT
# =========================
highlight_idx = []
for i in range(len(ts_corr)):
    for p in range(3):
        local_idx = int(p * PHASE_LEN + phase_index)
        global_idx = i * n_cols + local_idx
        if global_idx < len(wave):
            highlight_idx.append(global_idx)
highlight_idx = np.array(highlight_idx)

# =========================
# Plot
# =========================
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(
    wave_dt,
    wave,
    linewidth=0.4,
    marker='.',
    markersize=1,
    color="gray",
    label="Waveform"
)
ax.plot(
    wave_dt[highlight_idx],
    wave[highlight_idx],
    '-o',
    linewidth=1,
    markersize=2,
    label=f"Phase samples (idx={phase_index})"
)
ax.set_xlabel("UTC time")
ax.set_ylabel("Waveform [ADU]")
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S.%f'))
fig.autofmt_xdate()
ax.legend(loc="upper right")
plt.title(Path(H5_FILE).name)
plt.tight_layout()
plt.show()