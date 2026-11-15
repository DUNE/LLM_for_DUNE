#!/usr/bin/env python3
"""Produce deterministic range plan. Does not submit jobs."""
import argparse, json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--source',choices=['docdb','indico'],required=True)
p.add_argument('--start',type=int,required=True)
p.add_argument('--count',type=int,required=True)
p.add_argument('--per-job',type=int,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.start < (1 if a.source=='docdb' else 0) or min(a.count,a.per_job)<1: p.error('invalid range')
plan=[{'source':a.source,'start':s,'limit':min(a.per_job,a.start+a.count-s)} for s in range(a.start,a.start+a.count,a.per_job)]
if a.output.exists(): p.error('plan exists; refusing overwrite')
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(plan,indent=2)+'\n')
print(f'Planned {len(plan)} isolated jobs: {a.output}')
