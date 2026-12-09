"""Audit pemasangan label dan audio primer tanpa menghasilkan fitur uji."""
from __future__ import annotations

import argparse
from collections import Counter
import json

from . import data


def audit() -> dict:
    hasil = {"data_hash": data.sidik_data(), "varian": {}}
    for geser in (0, data.GESER_DEFAULT):
        latih, validasi, uji = data._metadata_primer(geser, sertakan_uji=False)
        if uji:
            raise RuntimeError("Audit Sprint 2 hanya untuk latih dan validasi.")
        bagian = {}
        for nama, pasangan in (("latih", latih), ("validasi", validasi)):
            if any(a["partisipan"].strip() != b["partisipan"].strip() for a, b in pasangan):
                raise RuntimeError("Pergeseran melintasi peserta.")
            bagian[nama] = {
                "peserta": sorted({a["partisipan"].strip() for a, _ in pasangan}),
                "jumlah": len(pasangan),
                "label_berbeda_dari_kondisi_audio": sum(a["ucapan"] != b["ucapan"] for a, b in pasangan),
                "ucapan": dict(Counter(a["ucapan"].strip() for a, _ in pasangan)),
            }
        if set(bagian["latih"]["peserta"]) & set(bagian["validasi"]["peserta"]):
            raise RuntimeError("Peserta bocor antara latih dan validasi.")
        hasil["varian"][f"A{int(geser != 0)}"] = {"geser": geser, **bagian}
    return hasil


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(audit(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
