import csv
from pathlib import Path

MAX_ELEMENTS = 8 * 1024 * 1024
PATTERNS = ("random", "equal", "ascending", "descending", "negative", "signedzero",
            "narrow", "infinity", "nan", "bimodal", "tailspike")
LAYOUTS = ("uniform", "causal", "mixed")
rows = (1, 16, 32, 80, 256, 1024)
histories = (100, 511, 2047, 4095, 4096, 4097, 5441, 8192, 8193, 12287,
             12288, 12289, 16384, 16385, 32767, 49153, 65536)
ks = (1, 8, 32, 128, 256, 511, 512, 513, 1024, 2048, 2049, 4096)

shapes = set()
for i, q in enumerate(rows):
    for j, history in enumerate(histories):
        if q * history <= MAX_ELEMENTS:
            k = ks[(i * 5 + j * 7) % len(ks)]
            shapes.add((q, history, k, LAYOUTS[(i + j) % 3], int((i + j * 2) % 5 == 0)))

for i, history in enumerate((98304, 131072, 262144, 524288, 1048576, 2097151)):
    for j, q in enumerate((1, 4, 16, 32, 80)):
        if q * history <= MAX_ELEMENTS:
            k = (8, 512, 1024, 2049, 4096)[(i + j) % 5]
            shapes.add((q, history, k, LAYOUTS[(i + j) % 3], int((i + j) % 5 == 0)))

for q in (4096, 16384):
    for history in (100, 511, 2047):
        if q * history <= MAX_ELEMENTS:
            shapes.add((q, history, 512, "mixed", 0))

for i, q in enumerate((32, 80, 256)):
    for j, history in enumerate((4097, 8193, 12288)):
        for k in (8, 128, 512, 513, 4096):
            shapes.add((q, history, k, LAYOUTS[(i + j) % 3], 0))

for q, history, k in ((32, 4096, 512), (32, 12288, 512), (32, 12289, 512),
                      (80, 16384, 512), (80, 131072, 512), (1024, 8193, 512)):
    for layout in LAYOUTS:
        shapes.add((q, history, k, layout, 0))

cases = []
for q, history, k, layout, values in sorted(shapes):
    for pattern in PATTERNS:
        i = len(cases) + 1
        cases.append((i, q, history, k, layout, pattern, values,
                      (137 + i * 2654435761) % (1 << 32)))
assert len(cases) >= 1000
cost = lambda r: r[1] * r[2] + 300000
loads = [0] * 4
shards = {}
for case in sorted(cases, key=cost, reverse=True):
    slot = min(range(len(loads)), key=loads.__getitem__)
    shards[case[0]] = slot
    loads[slot] += cost(case)
with Path("cases.csv").open("w") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(("case", "q", "history", "top_k", "layout", "pattern", "return_values", "seed", "shard"))
    writer.writerows((*r, shards[r[0]]) for r in cases)
print(len(shapes), "shape/layout/output configurations,", len(PATTERNS), "distributions,", len(cases), "cases")
print("estimated shard weights", loads)
