#!/usr/bin/env python3
"""Safely register planned AskDUNE batches with Balsam.

Dry-run by default. Re-running --submit skips already registered batches.
Never deletes jobs or index directories.
"""
import argparse
import json
import subprocess
from pathlib import Path

from balsam.api import Job

p = argparse.ArgumentParser()
p.add_argument("--plan", type=Path, required=True)
p.add_argument("--submit", action="store_true")
p.add_argument("--site", type=int, default=798)
p.add_argument(
    "--output-root",
    type=Path,
    default=Path("/flare/LLM_for_DUNE/users/aleena/askdune/production"),
)
p.add_argument("--campaign")
a = p.parse_args()

plan = json.loads(a.plan.read_text())
if not isinstance(plan, list) or not plan:
    p.error("Plan must be a nonempty list")

source = plan[0]["source"]
if source not in ("docdb", "indico"):
    p.error("Unknown source")
if any(item["source"] != source for item in plan):
    p.error("Mixed sources in plan")

app = {"docdb": 3017, "indico": 3018}[source]
campaign = a.campaign or f"{source}_full_2026"
root = a.output_root / campaign
workers = 8 if source == "docdb" else 4
max_pending = 16 if source == "docdb" else 8

ranges = sorted((int(x["start"]), int(x["limit"])) for x in plan)

for i, (start, limit) in enumerate(ranges):
    if start < (1 if source == "docdb" else 0) or limit <= 0:
        p.error("Invalid range")
    if i and ranges[i - 1][0] + ranges[i - 1][1] != start:
        p.error("Gap or overlap in plan")

if len(set(ranges)) != len(ranges):
    p.error("Duplicate ranges")

# Retrieve every registered job belonging to this campaign.
existing = list(
    Job.objects.filter(
        site_id=a.site,
        tags=[f"campaign:{campaign}"],
    )
)

registered = {}
for job in existing:
    key = Path(str(job.workdir)).name
    if key in registered:
        raise SystemExit(f"Duplicate Balsam registration: {key}")
    registered[key] = job

missing = []
skipped = []

for start, limit in ranges:
    key = f"{source}_{start:08d}_{limit:06d}"
    output = root / key

    if key in registered:
        job = registered[key]
        if job.app_id != app:
            raise SystemExit(f"Application mismatch for {key}")
        if job.num_nodes != 1:
            raise SystemExit(f"Node count mismatch for {key}")
        if str(job.workdir).rstrip("/") != f"production/{campaign}/{key}":
            raise SystemExit(f"Workdir mismatch for {key}")
        skipped.append((key, job.id, str(job.state)))
        continue

    if output.exists():
        raise SystemExit(
            f"Unregistered batch already has an output directory: {output}"
        )

    missing.append((start, limit, key, output))

print(f"Campaign: {campaign}")
print(f"Planned batches: {len(ranges)}")
print(f"Already registered: {len(skipped)}")
print(f"Missing registrations: {len(missing)}")
print(f"Output root: {root}")

if not a.submit:
    for start, limit, key, output in missing[:5]:
        print(f"DRY RUN: would register {key} -> {output}")
    if len(missing) > 5:
        print(f"... plus {len(missing) - 5} additional batches")
    print("DRY RUN ONLY: no jobs registered.")
    raise SystemExit(0)

if not missing:
    print("All planned batches are already registered.")
    raise SystemExit(0)

answer = input(f"Register {len(missing)} missing jobs? Type YES: ")
if answer != "YES":
    raise SystemExit("Cancelled")

for i, (start, limit, key, output) in enumerate(missing, 1):
    cmd = [
        "balsam", "job", "create",
        "-w", f"production/{campaign}/{key}",
        "-a", str(app),
        "-tag", f"campaign={campaign}",
        "-p", f"start={start}",
        "-p", f"limit={limit}",
        "-p", f"workers={workers}",
        "-p", "batch_size=5",
        "-p", f"max_pending={max_pending}",
        "-p", f"index_path={output}",
        "-n", "1",
        "-t", "360",
        "--site", str(a.site),
        "-y",
    ]
    subprocess.run(cmd, check=True)
    print(f"Registered {i}/{len(missing)}: {key}", flush=True)

print("Registration completed.")
