# %%
"""
EFM_csv.py — vykreslení waveformu z novějšího typu EFM mlýnku (NEW/THUNDERMILL).

NEW mlýnek má 3 periody na řádek (~111 vzorků/řádek, perioda ~37 vzorků) —
na rozdíl od staršího typu, viz EFM_csv_OLD.py (1 perioda/řádek, 40 vzorků).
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
args, _ = parser.parse_known_args()

CSV_FILE = args.csv_file
T_START  = _parse_time(args.start) if args.start else None
T_END    = _parse_time(args.end)   if args.end   else None

phase_indices = [16, 16 + 37, 16 + 2 * 37]  # indexy vzorků v rámci řádku (3 periody, 37 vzorků/perioda)

print(f"Soubor: {CSV_FILE}")
print(f"Okno:   {T_START} – {T_END}  (None = celý soubor)")

# %%
timestamps  = []
row_samples = []

with open(CSV_FILE, newline="") as f:
    reader = csv.reader(f)
    for row in reader:
        if len(row) < 2:
            continue
        try:
            t = float(row[0])
            samples = [float(x) for x in row[1:]]
        except ValueError:
            continue
        if T_START is not None and t < T_START:
            continue
        if T_END is not None and t > T_END:
            continue
        timestamps.append(t)
        row_samples.append(samples)

if not timestamps:
    raise RuntimeError("Žádná data v zadaném okně")

ts_s     = np.array(timestamps, dtype=np.float64)
row_lens = np.array([len(s) for s in row_samples])
print(f"Načteno {len(ts_s)} řádků, {row_lens.min()}–{row_lens.max()} vzorků/řádek")

# %%
# Vzorkování je mechanicky prakticky konstantní, ale syrové Linuxové časové
# značky řádků mají vlastní jitter (chodí v dávkách po několika řádcích) —
# nejsou tedy samy o sobě spolehlivé pro umístění jednotlivých vzorků.
# Místo nich se spočítá vyrovnaný (lineárně fitovaný) vztah mezi tím, kolik
# vzorků už bylo v daném řádku celkem přijato, a jeho časovou značkou — tím
# se jitter jednotlivých řádků zprůměruje pryč. Všechny vzorky se pak umístí
# na takto získanou ekvidistantní časovou osu. Počet vzorků na řádek se čte
# z dat (ne natvrdo) — mechanicky se může lišit o jednotky.
row_offset = np.concatenate([[0], np.cumsum(row_lens)])[:-1]
cum_end = row_offset + row_lens  # kolik vzorků bylo přijato včetně tohoto řádku

if len(ts_s) > 1:
    dt, t0 = np.polyfit(cum_end, ts_s, 1)
else:
    dt, t0 = 1e-3, ts_s[0]

wave = np.concatenate(row_samples)
wave_ts = t0 + dt * np.arange(1, len(wave) + 1)

wave_dt = np.array([datetime.utcfromtimestamp(t) for t in wave_ts])

# %%
highlight_idx = np.array([
    row_offset[i] + p
    for i in range(len(ts_s))
    for p in phase_indices
    if p < row_lens[i]
])

# %%
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(wave_dt, wave,
        linewidth=0.4, marker='.', markersize=1,
        color="gray", label="Waveform")
ax.plot(wave_dt[highlight_idx], wave[highlight_idx],
        '-o', linewidth=1, markersize=2,
        label=f"Phase samples (idx={phase_indices})")
ax.set_xlabel("UTC time")
ax.set_ylabel("Waveform [ADU]")
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S.%f'))
fig.autofmt_xdate()
ax.legend(loc="upper right")
plt.title(Path(CSV_FILE).name)
plt.tight_layout()
plt.show()
