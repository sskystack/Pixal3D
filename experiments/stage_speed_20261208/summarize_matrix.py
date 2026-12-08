"""Validate all independent sampler runs and summarize per-sample stability."""
import argparse
import csv
import json
import statistics
from pathlib import Path


def read_matrix(path):
    key = None
    samples = []
    results = []
    lines = path.read_text().splitlines()
    assert lines[-1] == "CROSS_SAMPLE_BENCH_DONE", path
    for line in lines:
        if line.startswith("CASE "):
            _, name, stage, ratio = line.split()
            key = name, stage, float(ratio)
        elif line.startswith("SAMPLE "):
            samples.append(json.loads(line[7:]))
        elif line.startswith("RESULT "):
            result = json.loads(line[7:])
            assert key is not None and (result["stage"], result["ratio"]) == key[1:]
            assert len([r for r in samples if not r["warmup"]]) == 9
            for sample in samples:
                assert sample["stage"] == key[1]
                assert sample["forward_calls"] == 21 and sample["attention_calls"] == 630
                assert sample["graph_replays"] == (630 if sample["mode"] == "graph" else 0)
            results.append({"sample": key[0], **result})
            key, samples = None, []
    assert key is None and not samples
    images = ("1_img", "4_img", "10_img")
    combinations = (("lr", 0.5), ("lr", 0.8), ("hr", 0.5))
    expected = {(n, s, rate) for n in images for s, rate in combinations}
    observed = {(row["sample"], row["stage"], row["ratio"]) for row in results}
    assert observed == expected and len(results) == len(expected)
    return results


def read_focused(path):
    if path is None:
        return []
    lines = path.read_text().splitlines()
    assert lines[-1] == "CROSS_SAMPLE_BENCH_DONE", path
    rows = [json.loads(line[7:]) for line in lines if line.startswith("RESULT ")]
    assert [r["ratio"] for r in rows] == [0.5, 0.8]
    for row in rows:
        assert row["stage"] == "lr" and row["tokens"] == 2547
        pairs = row["cold_pairs_s"]
        assert len(pairs) == 5
        assert row["against_current"] == {"exact": True, "mse": 0.0, "max_abs": 0.0}
        assert row["against_sdpa"]["graph"] == row["against_sdpa"]["current"]
        deltas = [100 * (1 - pair["graph"] / pair["sdpa"]) for pair in pairs]
        row["cold_paired_percent_less_vs_sdpa"] = deltas
        row["cold_paired_median_percent_less_vs_sdpa"] = statistics.median(deltas)
        row["cold_graph_faster_pairs"] = sum(delta > 0 for delta in deltas)
    return rows


def summarize(args):
    reference = json.loads(args.previous.read_text())["runs"]
    first = [{"sample": "0_img", **row}
             for filename in ("real-image", "real-image-lr50")
             for row in reference[filename]]
    rows = sorted(first + read_matrix(args.matrix),
                  key=lambda row: (row["stage"], row["ratio"], int(row["sample"].split("_")[0])))
    flat = []
    for row in rows:
        key = "graph" if row["stage"] == "lr" else "direct"
        for name, times in row["times_s"].items():
            assert len(times) == 3 and statistics.median(times) == row["median_s"][name]
        change = row["against_current"]
        assert change["exact"] == (change["mse"] == 0.0 and change["max_abs"] == 0.0)
        if change["exact"]:
            assert row["against_sdpa"]["current"] == row["against_sdpa"][key]
        sdpa, current, candidate = (row["median_s"][m] for m in ("sdpa", "current", key))
        cold = row["cold_graph_sampler_s"]
        flat.append({"sample": row["sample"], "stage": row["stage"], "skip_ratio": row["ratio"],
                     "tokens": row["tokens"], "sdpa_s": sdpa, "draftattention2_s": current,
                     "optimized_s": candidate, "cold_optimized_s": cold,
                     "latent_exact_vs_current": change["exact"],
                     "latent_mse_vs_current": change["mse"],
                     "latent_mse_vs_sdpa": row["against_sdpa"][key]["mse"],
                     "pct_less_vs_sdpa": 100 * (1 - candidate / sdpa),
                     "pct_less_vs_current": 100 * (1 - candidate / current),
                     "pct_less_cold_vs_sdpa": None if cold is None else 100 * (1 - cold / sdpa)})
    summaries = []
    for stage, rate in (("lr", .5), ("lr", .8), ("hr", .5)):
        group = [row for row in flat if (row["stage"], row["skip_ratio"]) == (stage, rate)]
        assert len(group) == 4
        aggregate = {"stage": stage, "skip_ratio": rate, "sample_count": len(group),
                     "exact_count": sum(row["latent_exact_vs_current"] for row in group)}
        for field in ("pct_less_vs_sdpa", "pct_less_vs_current", "pct_less_cold_vs_sdpa",
                      "latent_mse_vs_sdpa"):
            numbers = [row[field] for row in group if row[field] is not None]
            if numbers:
                aggregate[field] = {"mean": statistics.mean(numbers), "min": min(numbers),
                                    "max": max(numbers), "positive_count": sum(n > 0 for n in numbers)}
        summaries.append(aggregate)
    with args.csv.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    result = {"source_0_img": "5baebb7", "hardware": "RTX 4090 GPU 2",
              "conditions": "official image features and previously captured fixed SDPA voxel coordinates",
              "steps": 12, "forwards": 21, "self_attention_calls": 630, "noise_seed": 42,
              "groups": summaries, "per_sample": flat, "raw": rows,
              "focused_1_img": read_focused(args.focused)}
    args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for row in flat:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("matrix", "previous", "csv", "json"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--focused", type=Path)
    summarize(parser.parse_args())
