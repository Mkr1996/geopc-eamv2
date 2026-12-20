"""Two bounded pilots. Inventory gates preprocessing and preprocessing gates shared masks."""

import os
import zipfile
import time
import shutil
import prepare
import samples
import inventory
from common import layout, save, require, work, verify_inventory, atomic, read


def run(base, c, region, per_time):
    if c["period"] == "1y":
        phases = [(base / "smoke_30d", c | {"period": "30d"}), (base, c)]
    else:
        phases = [(base, c)]
    summary = dict(
        stage="discovery",
        status="INCOMPLETE",
        training_started=False,
        phases={},
        job=os.getenv("SLURM_JOB_ID"),
        config=c,
        region=region,
        targets_per_condition_per_time=per_time,
    )
    marker = base / "pilot_status.json"
    save(marker, summary)
    try:
        for dest, cfg in phases:
            layout(dest)
            if dest != base:
                for name in ("manifest.json", "archive_contents"):
                    shutil.copyfile(
                        base / "raw_index" / name, dest / "raw_index" / name
                    )
            print("Phase", cfg["period"], dest, flush=True)
            completed = summary["phases"][cfg["period"]] = {}
            for stage in ("inventory", "prepare", "samples"):
                summary["stage"] = cfg["period"] + " " + stage
                save(marker, summary)
                start = time.monotonic()
                if stage == "inventory":
                    inventory.run(dest, cfg)
                    doc = verify_inventory(dest, cfg)
                    completed.update(
                        records=doc["time_count"],
                        columns=doc["grid"]["ncols"],
                        split=doc["split_counts"],
                        channel_definition=doc["moisture_definition"],
                        min_complete_columns=doc["min_complete_columns"],
                    )
                elif stage == "prepare":
                    prepare.run(dest, cfg)
                    doc, prep = prepare.verified(dest, cfg)
                    completed["prepared_blocks"] = len(prep["blocks"])
                else:
                    path = samples.run(dest, cfg, region, per_time, False)
                    result = read(path)
                    require(
                        result["status"] == "COMPLETE" and len(result["blocks"]) > 0,
                        "No masks",
                    )
                    counts = [
                        sum(b["targets_by_observed_slots"][k] for b in result["blocks"])
                        for k in range(5)
                    ]
                    require(sum(counts) > 0, "No valid targets in selected region")
                    completed.update(
                        masks=str(path.relative_to(base)),
                        mask_blocks=len(result["blocks"]),
                        targets_by_anchor_count_0_to_4=counts,
                    )
                completed[stage + "_seconds"] = round(time.monotonic() - start, 3)
                print(summary["stage"], "complete", completed, flush=True)
        summary.update(stage="data and development masks", status="COMPLETE")
    except BaseException as exc:
        summary.update(status="BLOCKED", error=str(exc))
        raise
    finally:
        save(marker, summary)
        report = base / (
            "geopc-report-" + str(os.getenv("SLURM_JOB_ID", "local")) + ".zip"
        )

        def write(f):
            with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED) as z:
                z.write(marker, marker.name)
                for path, cfg in phases:
                    if cfg["period"] not in summary["phases"]:
                        continue
                    for name in (
                        "inventory/e3sm_inventory.csv",
                        "inventory/e3sm_metadata.json",
                        "inventory/summary.json",
                        "inventory/records.csv",
                        "config/preprocessing.json",
                        "preprocessed/provenance.json",
                        "raw_index/manifest.json",
                    ):
                        p = path / name
                        if p.is_file():
                            z.write(p, str(p.relative_to(base)))
                    mask = summary["phases"][cfg["period"]].get("masks")
                    if mask:
                        z.write(base / mask, mask)

        atomic(report, write, "wb")
        print("Summary", summary["status"], summary["stage"], flush=True)
        print("Local diagnostic report", report, flush=True)
        print("Training disabled. Holdout masks have not been generated.", flush=True)
    return summary


if __name__ == "__main__":
    require(os.getenv("SLURM_JOB_ID"), "Use the CPU job")
    run(
        *work(),
        region=int(os.getenv("REGION", "8")),
        per_time=int(os.getenv("TARGETS_PER_TIME", "4")),
    )
