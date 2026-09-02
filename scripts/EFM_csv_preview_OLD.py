# %%
"""
EFM_csv_preview_OLD.py — rychlý náhled waveformu ze staršího typu EFM
mlýnku (OLD).

Stejné zpracování jako EFM_csv_OLD.py, ale před vykreslením se waveform
zredukuje metodou min/max decimace na PREVIEW_POINTS bodů — vhodné
pro rychlý náhled velkých souborů, kde by vykreslení všech bodů
(a jejich markerů) trvalo dlouho.

OLD mlýnek má 1 periodu na řádek (40 vzorků/řádek) — na rozdíl od
novějšího typu, viz EFM_csv_preview.py (3 periody/řádek).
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
                    default="/media/kakl/Seagate Basic/AUTO1/0719_bourka_D3/efm/20260719_090456_sobeslav.log")
parser.add_argument("--start", default=None, help="Začátek okna (Unix ts nebo ISO)")
parser.add_argument("--end",   default=None, help="Konec okna (Unix ts nebo ISO)")
parser.add_argument("--points", type=int, default=4000,
                    help="Cílový počet bodů waveformu v náhledu (výchozí: 4000)")
parser.add_argument("--linthresh", type=float, default=None,
                    help="Šířka lineárního pásma kolem nuly pro symlog osu Y "
                         "(výchozí: automaticky z dat)")
args, _ = parser.parse_known_args()

CSV_FILE = args.csv_file
T_START  = _parse_time(args.start) if args.start else None
T_END    = _parse_time(args.end)   if args.end   else None
PREVIEW_POINTS = args.points

phase_indices = [10]  # index vzorku v rámci řádku (1 perioda/řádek u OLD mlýnku)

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

# waveform kmitá kolem nuly (polarita pole) → symlog místo obyčejného log,
# aby se nezahodila záporná polovina dat
abs_wave = np.abs(wave)
linthresh = args.linthresh if args.linthresh is not None else max(np.percentile(abs_wave, 1), 1e-9)
#print(f"Y osa: symlog, linthresh={linthresh:.3g}")

# %%
# Boxcar průměr s pevnou šířkou (v počtu vzorků) periodickou složku
# nevynuluje spolehlivě — perioda mlýnku není čistá sinusoida a její délka
# navíc mechanicky trochu kolísá řádek od řádku (row_lens), takže pevně
# široký filtr je vždy o kousek mimo a nechává "duchy" tvaru periody.
#
# Místo toho se od každé periody (řádku) odečte tvar PŘEDCHOZÍ periody,
# obě přeškálované na stejnou fázovou mřížku 0..1 (lineární interpolace).
# Tohle funguje nezávisle na tvaru vlny (nemusí být sinusoida) a je odolné
# vůči kolísání délky periody — porovnává se perioda s periodou, ne pevný
# počet vzorků. Genuinní rychlé události (výboje) naruší periodicitu mezi
# sousedními cykly a zůstanou jako špičky; opakující se tvar periody se
# odečte pryč.
fast = np.zeros_like(wave)
prev_row = None
for i, samples in enumerate(row_samples):
    cur = np.asarray(samples, dtype=np.float64)
    if prev_row is not None and len(prev_row) > 1 and len(cur) > 1:
        phase_prev = np.linspace(0, 1, len(prev_row))
        phase_cur = np.linspace(0, 1, len(cur))
        prev_resampled = np.interp(phase_cur, phase_prev, prev_row)
        fast[row_offset[i]:row_offset[i] + len(cur)] = cur - prev_resampled
    prev_row = cur

wave_dt_ds2, fast_ds = minmax_decimate(wave_dt, fast, PREVIEW_POINTS)

# %%
fig, ax = plt.subplots(figsize=(14, 6))
ax2 = ax.twinx()
ax.set_zorder(ax2.get_zorder() + 1)  # waveform (ax) v popředí
ax.patch.set_visible(False)

ax.plot(wave_dt_ds, wave_ds,
        linewidth=0.4,
        color="tab:blue", label="Waveform (náhled)")
ax.plot(wave_dt[highlight_idx], wave[highlight_idx],
        '-', linewidth=1, markersize=2, color='red',
        label=f"Phase samples (idx={phase_indices})")
ax.set_xlabel("UTC time")
ax.set_ylabel("Waveform [ADU]")
#ax.set_yscale('symlog', linthresh=linthresh)
ax.grid(True, alpha=0.3)

'''
ax2.plot(wave_dt_ds2, fast_ds,
        linewidth=0.6, alpha=0.7,
        color="tab:blue", label="Fast (rozdíl proti předchozí periodě)")
ax2.set_ylabel("Fast [ADU]", color="tab:red")
ax2.tick_params(axis='y', labelcolor="tab:red")
'''
ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S.%f'))
fig.autofmt_xdate()
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
plt.title(Path(CSV_FILE).name + " (náhled)")
plt.tight_layout()
plt.show()
