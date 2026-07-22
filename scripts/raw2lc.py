#!/usr/bin/env python3
"""
Světelná křivka z Chronos .raw souborů (12-bit packed, 928×928).
Pro každý .raw vygeneruje CSV se sloupci: snimek, suma_pixelu

Použití:
  python3 raw2lc.py [/cesta/ke/slozce]

Výchozí cesta: /media/kakl/5F31-E88A
Výstup:        <vstupni_slozka>/chronos_out/<jmeno_souboru>.csv
"""

import os
import sys
import csv
import glob
import numpy as np
from pathlib import Path

WIDTH = 928
HEIGHT = 928
FRAME_BYTES = WIDTH * HEIGHT * 3 // 2  # 12-bit packed: 2 px = 3 bytes


BRIGHT_THRESHOLD  = 3500  # ~85 % saturace
CHANGE_THRESHOLD  = 100   # minimální změna pixelu mezi snímky (nad šumem)


def unpack_frame(data: bytes) -> np.ndarray:
    """Rozbalí 12-bit packed data na uint16 pole pixelů (délka width*height)."""
    arr = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3)
    px_a = (arr[:, 0].astype(np.uint16) << 4) | (arr[:, 1] >> 4).astype(np.uint16)
    px_b = (arr[:, 2].astype(np.uint16) << 4) | (arr[:, 1] & 0x0F).astype(np.uint16)
    pixels = np.empty(len(px_a) * 2, dtype=np.uint16)
    pixels[0::2] = px_a
    pixels[1::2] = px_b
    return pixels


def decode_frame_stats(pixels: np.ndarray,
                       prev: np.ndarray | None) -> tuple[float, int, float, int, int, float]:
    """
    Spočítá statistiky snímku z již rozbalených pixelů. Jediný průchod daty.

    Vrátí (suma, max_pixel, std_pixel, n_bright, n_changed, delta_mean):
      suma       — součet všech pixelů (globální jas)
      max_pixel  — maximum (zachytí i osamělý jasný pixel)
      std_pixel  — std. odchylka (lokální kontrast v rámci snímku)
      n_bright   — počet pixelů nad BRIGHT_THRESHOLD
      n_changed  — počet pixelů, kde |snímek - předchozí| > CHANGE_THRESHOLD
      delta_mean — průměrná abs. změna jasu oproti předchozímu snímku
    """
    suma = float(pixels.sum(dtype=np.uint64))
    mx   = int(pixels.max())
    std  = float(pixels.std())
    nb   = int((pixels > BRIGHT_THRESHOLD).sum())

    if prev is not None:
        abs_diff   = np.abs(pixels.astype(np.int32) - prev.astype(np.int32))
        n_changed  = int((abs_diff > CHANGE_THRESHOLD).sum())
        delta_mean = float(abs_diff.mean())
    else:
        n_changed  = 0
        delta_mean = 0.0

    return suma, mx, std, nb, n_changed, delta_mean


def process_file(raw_path: Path, dst_folder: Path) -> None:
    csv_path = dst_folder / (raw_path.stem + ".csv")
    file_size = raw_path.stat().st_size
    n_frames = file_size // FRAME_BYTES

    print(f"  {raw_path.name}: {n_frames} snímků → {csv_path.name}")

    with open(raw_path, "rb") as f, open(csv_path, "w", newline="") as csvf:
        writer = csv.writer(csvf)
        writer.writerow(["snimek", "suma_pixelu", "max_pixel", "std_pixel",
                         "n_bright", "n_changed", "delta_mean"])

        prev_pixels = None
        for frame in range(1, n_frames + 1):
            data = f.read(FRAME_BYTES)
            if len(data) < FRAME_BYTES:
                break
            pixels = unpack_frame(data)
            suma, mx, std, nb, nc, dm = decode_frame_stats(pixels, prev_pixels)
            prev_pixels = pixels
            writer.writerow([frame, f"{suma:.0f}", mx, f"{std:.2f}", nb, nc, f"{dm:.2f}"])

            if frame % 50 == 0:
                print(f"    snímek {frame}/{n_frames}", end="\r", flush=True)

    print(f"    hotovo ({n_frames} snímků)       ")


def main():
    input_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/media/kakl/5F31-E88A")
    input_dir = input_dir.resolve()

    if not input_dir.is_dir():
        print(f"Chyba: složka neexistuje: {input_dir}", file=sys.stderr)
        sys.exit(1)

    dst_folder = input_dir / "chronos_out"
    dst_folder.mkdir(exist_ok=True)
    print(f"Výstupní složka: {dst_folder}")

    raw_files = sorted(input_dir.glob("*.raw"))
    if not raw_files:
        print(f"Žádné .raw soubory v: {input_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Nalezeno {len(raw_files)} .raw souborů\n")

    for raw_path in raw_files:
        csv_path = dst_folder / (raw_path.stem + ".csv")
        if csv_path.exists():
            print(f"  {raw_path.name}: přeskočeno (CSV již existuje)")
            continue
        process_file(raw_path, dst_folder)

    print("\nVše hotovo.")


if __name__ == "__main__":
    main()
