"""Summarize matched fixed-trajectory attention error on common reuse steps."""
from argparse import ArgumentParser
import json
from math import sqrt
from pathlib import Path
from statistics import mean


def summarize(source):
    results = json.loads(source.read_text())
    records = results["records"]
    assert len(records) == 63 and len({row["step"] for row in records}) == 12
    modes = tuple(results["schedules"])
    calibration_steps = {step for schedule in results["schedules"].values() for step in schedule}
    regions = tuple(records[0]["metrics"][modes[0]])

    def errors(rows, region):
        return {
            mode: 100 * sqrt(mean(
                data["corrected_sse"] / data["dense_sse"]
                for row in rows
                for data in (row["metrics"][mode][region],)
            ))
            for mode in modes
        }

    common = [row for row in records if row["step"] not in calibration_steps]
    later = [row for row in common if row["step"] > 7]
    return {
        "unit": "relative RMSE (%)",
        "common_reuse_steps": sorted({row["step"] for row in common}),
        "common_reuse_records": len(common),
        "all_common": {region: errors(common, region) for region in regions},
        "late_common": {region: errors(later, region) for region in regions},
        "last_step": {region: errors([row for row in records if row["step"] == 12], region)
                      for region in regions},
        "by_step": {step: errors([row for row in records if row["step"] == step], "uniform")
                    for step in range(1, 13)},
    }


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.write_text(json.dumps(summarize(args.source), indent=2, allow_nan=False) + "\n")
