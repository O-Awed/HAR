"""Validate results.txt / time.txt against the PDF format. Usage: python tools/check_submission.py N [labels.txt]"""
import sys, re
n = int(sys.argv[1]); ok = True
def fail(m):
    global ok; ok = False; print("FAIL:", m)
r = open("results.txt").read().split("\n"); t = open("time.txt").read().split("\n")
r = r[:-1] if r and r[-1] == "" else r; t = t[:-1] if t and t[-1] == "" else t
if len(r) != n: fail(f"results.txt has {len(r)} lines, expected {n}")
if len(t) != n: fail(f"time.txt has {len(t)} lines, expected {n}")
if any(not re.fullmatch(r"[0-5]", x) for x in r): fail("results.txt has non 0-5 integer lines")
if any(not re.fullmatch(r"\d+\.\d{3}", x) for x in t): fail("time.txt has lines not in 3-decimal format")
if len(sys.argv) > 2:
    y = open(sys.argv[2]).read().split()
    acc = sum(a == b for a, b in zip(r, y)) / len(y); print(f"accuracy vs labels: {acc:.4f}")
    if acc < 0.5: fail("accuracy suspiciously low (ordering bug?)")
print("max time/sample (s):", max(map(float, t)) if t else None)
print("OK" if ok else "CHECK FAILED"); sys.exit(0 if ok else 1)
