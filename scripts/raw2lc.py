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


def decode_frame_sum(data: bytes) -> float:
    """Sečte všechny hodnoty pixelů v jednom snímku (12-bit packed)."""
    arr = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3)
    # Pixel A: bity 11-4 z byte0, bity 3-0 z horní půlky byte1
    px_a = (arr[:, 0].astype(np.uint32) << 4) | ((arr[:, 1] >> 4).astype(np.uint32))
    # Pixel B: bity 11-4 z byte2, bity 3-0 z dolní půlky byte1
    px_b = (arr[:, 2].astype(np.uint32) << 4) | ((arr[:, 1] & 0x0F).astype(np.uint32))
    return float(px_a.sum() + px_b.sum())


def process_file(raw_path: Path, dst_folder: Path) -> None:
    csv_path = dst_folder / (raw_path.stem + ".csv")
    file_size = raw_path.stat().st_size
    n_frames = file_size // FRAME_BYTES

    print(f"  {raw_path.name}: {n_frames} snímků → {csv_path.name}")

    with open(raw_path, "rb") as f, open(csv_path, "w", newline="") as csvf:
        writer = csv.writer(csvf)
        writer.writerow(["snimek", "suma_pixelu"])

        for frame in range(1, n_frames + 1):
            data = f.read(FRAME_BYTES)
            if len(data) < FRAME_BYTES:
                break
            writer.writerow([frame, f"{decode_frame_sum(data):.0f}"])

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
