"""Propose train/val/test assignments for whole survey areas; never modify the input CSV."""

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path


def propose(rows, seed=42):
    groups = defaultdict(list)
    for row in rows:
        if row.get("split", "").strip():
            raise ValueError(
                "Укажите CSV с пустым split. Имеющиеся группы не меняются."
            )
        if (
            not row["area"].strip()
            or not row["source"].strip()
            or row["v8_seen"] not in ("yes", "no", "unknown")
        ):
            raise ValueError("Заполните area, source и v8_seen")
        groups[row["area"].strip().casefold()].append(row)
    if len(groups) < 3:
        raise ValueError("Нужны минимум три независимые территории")
    subjects = Counter(row["source"] for row in rows)
    counts = defaultdict(Counter)
    grouped = list(groups.values())
    random.Random(seed).shuffle(grouped)
    has_clean = any(all(r["v8_seen"] == "no" for r in g) for g in grouped)

    def eligible_test(group):
        return (
            all(r["v8_seen"] == "no" for r in group)
            if has_clean
            else all(r["v8_seen"] != "yes" for r in group)
        )

    grouped.sort(key=lambda g: (not eligible_test(g), -len(g)))
    target = {"test": 0.15, "val": 0.15, "train": 0.70}
    assignments = Counter()
    for k, group in enumerate(grouped):
        members = Counter(r["source"] for r in group)
        eligible = list(target)
        if not eligible_test(group):
            eligible.remove("test")
        empty = [s for s in target if not assignments[s]]
        if len(grouped) - k == len(empty):
            eligible = [s for s in eligible if s in empty]
        if (
            not assignments["test"]
            and "test" in eligible
            and (k + 1 == len(grouped) or not eligible_test(grouped[k + 1]))
        ):
            eligible = ["test"]
        if not eligible:
            raise ValueError(
                "Не удалось выделить независимый test. Добавьте новые территории."
            )

        def cost(s, members=members):
            return sum(
                (
                    (counts[s][src] + n - subjects[src] * target[s]) ** 2
                    - (counts[s][src] - subjects[src] * target[s]) ** 2
                )
                / subjects[src]
                for src, n in members.items()
            )

        chosen = min(eligible, key=cost)
        counts[chosen].update(members)
        assignments[chosen] += 1
        for row in group:
            row["split"] = chosen
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    with a.input.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    totals = propose(rows, a.seed)
    with a.output.open("x", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print("Проверьте распределение вручную:", dict(totals))
