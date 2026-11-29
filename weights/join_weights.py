"""Rejoin the split weight files and check them.  usage: python join_weights.py   (run inside weights/)"""
import glob, hashlib
SHA = {"M7_deberta_kev_D1_s44_best.pt": "2a45a75271466eacbee8f47dd196ea54cc0dd6af98b013e9a936244054bf0f2f",
       "M7_deberta_kev_D1_s46_best.pt": "4a3bdaf3696209d8ce82a9ff94e82c1749168f8f5192dacba02150f768c5d512"}
for name, want in SHA.items():
    parts = sorted(glob.glob(name + ".part*"))
    if not parts: print("missing parts for", name); continue
    h = hashlib.sha256()
    with open(name, "wb") as out:
        for p in parts:
            b = open(p, "rb").read(); out.write(b); h.update(b)
    print(name, "OK" if h.hexdigest() == want else "CHECKSUM MISMATCH", f"({len(parts)} parts)")
