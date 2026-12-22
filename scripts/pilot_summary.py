"""Summarize retrieval both conditional on a feature and counting unmatched crops as misses."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean


def summarize(kind):
    groups = defaultdict(list)
    with Path(f"results/pilot_{kind}_samples.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "query":
                groups[row["mode"], row["effect"]].append(row)
    for (mode,effect), rows in groups.items():
        valid = [r for r in rows if r["recall1"] != ""]
        def avg(key):
            values = [float(r[key]) for r in valid if r[key] != ""]
            return mean(values) if values else None
        # A failed match counts as a retrieval miss, never a zero cosine.
        yield dict(modality=kind, mode=mode, effect=effect, queries=len(rows), matched=len(valid),
                   mean_cosine=avg("cosine"), mean_iou=avg("overlap"),
                   recall1_matched=avg("recall1"), recall3_matched=avg("recall3"),
                   same_fraction3_matched=avg("same_fraction3"),
                   recall1_all=sum(int(r["recall1"]) for r in valid)/len(rows),
                   recall3_all=sum(int(r["recall3"]) for r in valid)/len(rows))


if __name__=="__main__":
    rows = [row for kind in ("audio","image") for row in summarize(kind)]
    with Path("results/pilot_summary.csv").open("w",encoding="utf8",newline="") as f:
        output = csv.DictWriter(f,fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)
