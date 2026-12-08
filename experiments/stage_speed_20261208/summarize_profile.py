"""Aggregate complete sampler regions and CUDA activity in attention replays."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path


def kernel_group(name, category):
    if "mixed_attention_sm89_k64_kernel" in name:
        return "sparse_attention_core"
    if "prepare_h3_sm89_" in name:
        return "packing_and_quantization"
    if any(pattern in name for pattern in ("DeviceRadixSort", "pack_active_rows", "scatter_precision",
                                           "materialize_physical_route", "initialize_composite_sort",
                                           "row_softmax_fusion", "cutlass::Kernel2")):
        return "draft_scores_and_routing"
    if "assemble_h3_k64_output" in name:
        return "output_assembly"
    if category == "gpu_memcpy" or any(p in name for p in
                                        ("direct_copy_kernel", "CatArrayBatchedCopy")):
        return "copies"
    return "other"


def summarize(root):
    sampler = []
    lines = (root / "profile.log").read_text().splitlines()
    assert lines[-1] == "FULL_PROFILE_DONE"
    for line in lines:
        if not line.startswith("PROFILE "):
            continue
        row = json.loads(line.removeprefix("PROFILE "))
        assert row["counts"]["self_backend"] == 630 and row["counts"]["dit"] == 21
        elapsed = row["sampler_stream_ms"]
        assert abs(sum(row["regions_ms"].values()) - elapsed) < 1e-5
        row["regions_percent"] = {k: v * 100 / elapsed for k, v in row["regions_ms"].items()}
        sampler.append(row)
    assert {(v["stage"], v["ratio"]) for v in sampler} == {
        ("lr", 0), ("lr", .5), ("lr", .8), ("hr", 0), ("hr", .5),
    } and len(sampler) == 5
    trace = []
    assert (root / "attention.log").read_text().splitlines()[-1] == "ATTENTION_PROFILE_DONE"
    for path in sorted(root.glob("*.json.gz")):
        stage, ratio = path.name.removesuffix(".json.gz").split("-")
        with gzip.open(path) as source:
            events = json.load(source)["traceEvents"]
        totals = defaultdict(float)
        counts = defaultdict(int)
        for event in events:
            cat = event.get("cat")
            if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
                group = kernel_group(event["name"], cat)
                totals[group] += event["dur"]
                counts[group] += 1
        assert counts["sparse_attention_core"] == 5, counts
        total = sum(totals.values())
        trace.append({"stage": stage, "ratio": float(ratio), "cuda_total_us": total,
                      "totals_us": dict(totals), "counts": dict(counts),
                      "percent": {k: v * 100 / total for k, v in totals.items()}})
    assert len(trace) == 3
    result = {"gpu": "RTX 4090 SM89 GPU 2", "image": "0_img.png", "seed": 42,
              "stage_regions": sampler, "attention_replays": trace,
              "attention_accounting": "sum of CUDA kernels plus memcpy and memset; five QKV replays"}
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for row in trace:
        print(row["stage"], row["ratio"], {k: round(v, 1) for k, v in row["percent"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
