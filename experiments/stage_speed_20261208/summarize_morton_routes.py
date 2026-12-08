import json
from pathlib import Path
from statistics import mean
import sys

folder = Path(sys.argv[1])
data = {
    stage: json.loads((folder / f"route-{stage}.json").read_text())
    for stage in ("lr", "hr")
}
metrics = ("retained_dense_mass", "mass_p05", "empty_queries", "mask_mse", "numeric_mse", "mixed_mse", "interaction")
average = []
for stage, dataset in data.items():
    assert len(dataset) == 72 and {r["sample"] for r in dataset} == {"0_img", "10_img"}
    for ratio in (50, 80):
        groups = {}
        for grouping in ("native", "morton"):
            rows = [r for r in dataset if r["sparsity_pct"] == ratio and r["grouping"] == grouping]
            groups[grouping] = {(r["sample"], r["call"]): r for r in rows}
            assert len(rows) == len(groups[grouping]) == 18
        assert groups["native"].keys() == groups["morton"].keys()
        assert all(row["dense_power"] == groups["morton"][i]["dense_power"]
                   for i, row in groups["native"].items())
        row = {"stage": stage, "sparsity_pct": ratio}
        normalized_names = ("mask_mse", "numeric_mse", "mixed_mse", "interaction")
        for grouping, values in groups.items():
            vals = list(values.values())
            row[grouping] = {metric: mean(x[metric] for x in vals) for metric in metrics}
            row[grouping].update({
                "relative_" + metric: mean(x[metric] / x["dense_power"] for x in vals)
                for metric in normalized_names
            })
        row["morton_worse_mask_mse_cases"] = sum(
            groups["morton"][i]["mask_mse"] > native["mask_mse"] for i, native in groups["native"].items()
        )
        row["morton_lower_retained_mass_cases"] = sum(
            groups["morton"][i]["retained_dense_mass"] < native["retained_dense_mass"]
            for i, native in groups["native"].items()
        )
        row["morton_more_empty_cases"] = sum(
            groups["morton"][i]["empty_queries"] > native["empty_queries"]
            for i, native in groups["native"].items()
        )
        average.append(row)
        print(stage, ratio, row["morton_worse_mask_mse_cases"],
              row["morton_lower_retained_mass_cases"], row["morton_more_empty_cases"])
        for metric in (*metrics[:3], *("relative_"+m for m in normalized_names)):
            print(f"  {metric}: {row['native'][metric]:.6g} → {row['morton'][metric]:.6g}")
(folder / "summary.json").write_text(json.dumps({"average": average, "snapshots": data}, indent=2, allow_nan=False) + "\n")
