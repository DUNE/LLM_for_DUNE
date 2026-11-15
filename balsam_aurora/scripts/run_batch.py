#!/usr/bin/env python3
"""Run an isolated AskDUNE indexing batch. Does not submit to Balsam."""
import argparse, json, os, subprocess, sys
from pathlib import Path

APP_DEFAULT = '/flare/LLM_for_DUNE/users/aleena/askdune/LLM_for_DUNE/askdune_app'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source', choices=['docdb','indico'], required=True)
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--limit', type=int, required=True)
    p.add_argument('--workers', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--max-pending', type=int)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--app-root', type=Path, default=Path(APP_DEFAULT))
    a=p.parse_args()
    if a.start < (1 if a.source=='docdb' else 0) or a.limit < 1: p.error('invalid range')
    workers=a.workers or (8 if a.source=='docdb' else 4)
    pending=a.max_pending or workers*2
    if workers < 1 or pending < workers: p.error('invalid workers/max-pending')
    if a.batch_size is not None and a.batch_size < 1: p.error('batch-size must be positive')
    app=a.app_root.resolve(strict=True)
    script=app/'scripts'/('run_docdb_indexing_parallel.py' if a.source=='docdb' else 'run_indico_indexing_parallel.py')
    if not script.is_file(): p.error(f'missing {script}')
    root=a.output_root.expanduser().resolve()
    if str(root) in ('/', str(app), str(app.parent)): p.error('unsafe output root')
    # Each batch gets a unique, empty ChromaDB directory.
    key=f'{a.source}_{a.start:08d}_{a.limit:06d}'
    work=root/key
    if work.exists(): p.error(f'output already exists (no automatic overwrite): {work}')
    root.mkdir(parents=True, exist_ok=True)
    cmd=[sys.executable, str(script),'--start',str(a.start),'--limit',str(a.limit),
         '--workers',str(workers),'--max-pending',str(pending),
         '--batch-size',str(a.batch_size or (32 if a.source=='docdb' else 5)),
         '--index-path',str(work)]
    print('Executing:', ' '.join(cmd), flush=True)
    env=os.environ.copy(); env['PYTHONPATH']=str(app)+os.pathsep+env.get('PYTHONPATH','')
    rc=subprocess.call(cmd,cwd=app,env=env)
    if rc != 0: raise SystemExit(rc)
    # Important: original scripts may log per-item errors and still return 0.
    # This marker denotes process exit only, not validated data completeness.
    (root/(key+'.process_exited_0.json')).write_text(json.dumps({'source':a.source,'start':a.start,'limit':a.limit,'index_path':str(work),'validation':'REQUIRED'},indent=2)+'\n')
    print('Process exited 0. Review indexing summary for per-item failures.',flush=True)

if __name__=='__main__': main()
