# AskDUNE Indexing on Aurora with Balsam

## 1. Overview

This directory contains the Balsam integration used to run parallel
AskDUNE DocDB and Indico indexing jobs on Argonne's Aurora supercomputer.

The workflow uses:

- **PBS** to allocate Aurora compute nodes.
- **Balsam** to register, schedule, and monitor indexing jobs.
- **MPI launcher** to launch Balsam-managed jobs on allocated nodes.
- **Python multiprocessing** within each indexing job.
- **ChromaDB** to store document chunks and embeddings.

Each indexing job writes to its own isolated output directory. Multiple
jobs must never write concurrently to the same ChromaDB database.

The released AskDUNE application is kept unchanged. Balsam integration
and orchestration scripts are maintained separately.

### Current status (November 2026)

- DocDB 5-ID smoke test: completed.
- Indico 10-event smoke test: completed.
- DocDB 100-ID test: completed.
- Production batch planner: implemented.
- Resumable Balsam job registration: implemented and dry-run tested.
- Full DocDB and Indico campaigns: not yet executed.
- Production index validation, merging, and deployment: pending.

A successful Balsam job does not guarantee that every document or event
was indexed. Always inspect the indexing summary.

---

## 2. Directory structure

Working directory:

/flare/LLM_for_DUNE/users/aleena/askdune/balsam_aurora/askdune_site

Important files:

| File | Purpose |
|------|---------|
| README.md | This operations guide |
| settings.yml | Balsam site configuration and allowed queues |
| job-template.sh | PBS job template and Balsam launcher |
| apps/docdb.py | Balsam wrapper for DocDB indexing |
| apps/indico.py | Balsam wrapper for Indico indexing |
| scripts/plan_batches.py | Generate deterministic indexing plans |
| scripts/submit_batches.py | Register planned batches with Balsam |
| scripts/run_batch.py | Standalone single-batch runner |
| plans/*.json | Generated batch plans |
| data/ | Balsam job working directories and local data |

The production indexing scripts remain in the existing AskDUNE
application and are invoked through the Balsam wrappers.

### Python environments

Balsam environment:

/flare/LLM_for_DUNE/users/aleena/askdune/balsam_aurora/venv

Indexing environment:

/flare/LLM_for_DUNE/users/aleena/askdune/askdune_indexing_venv

The Balsam wrappers invoke the indexing scripts with the indexing
environment's Python interpreter.

---

## 3. Activate the environment

From an Aurora login node:

```bash
cd /flare/LLM_for_DUNE/users/aleena/askdune/balsam_aurora/askdune_site

source ../venv/bin/activate
```

Verify Balsam:

```bash
balsam --help
balsam site ls
```

The registered site is:

- Name: AskDUNE_Aurora
- Site ID: 798
- Project: LLM_for_DUNE
- Balsam version used for validation: 0.7.0.a24

The current registered Balsam applications are:

| Source | Application ID |
|--------|---------------:|
| DocDB | 3017 |
| Indico | 3018 |

These IDs are referenced in `scripts/submit_batches.py`.

---

## 4. Where to change parameters

Most parameters are controlled in three places:

1. The batch-planning command.
2. `scripts/submit_batches.py`.
3. The PBS allocation command (`balsam queue submit`).

There is currently no separate central configuration file.

### 4.1 Number of documents/events and jobs

These parameters are supplied to `scripts/plan_batches.py`.

| Parameter | Meaning | Current DocDB | Current Indico |
|-----------|---------|--------------:|---------------:|
| `--source` | Data source | docdb | indico |
| `--start` | First ID or manifest position | 1 | 0 |
| `--count` | Total IDs/events to process | 40000 | 15990 |
| `--per-job` | IDs/events per Balsam job | 250 | 100 |
| `--output` | JSON plan filename | plans/docdb_full_40000.json | plans/indico_full_15990.json |

DocDB IDs are **1-based**.

Indico uses **zero-based manifest positions**, not Indico event IDs.

Number of jobs is approximately:

    ceil(count / per-job)

For the planned production campaigns:

- DocDB: 40000 / 250 = 160 jobs.
- Indico: 15990 / 100 = 160 jobs.

The DocDB count is a planned ID range, not a verified count of
successfully indexable documents. Confirm the latest DocDB ID before
declaring the entire source covered.

### 4.2 Per-job indexing parameters

Edit `scripts/submit_batches.py`.

| Parameter | DocDB | Indico | Meaning |
|-----------|------:|-------:|---------|
| workers | 8 | 4 | Python workers per indexing job |
| batch_size | 5 | 5 | Internal indexing batch size |
| max_pending | 16 | 8 | Maximum pending indexing tasks |
| nodes per job (`-n`) | 1 | 1 | Aurora nodes requested by each Balsam job |
| job walltime (`-t`) | 360 | 360 | Maximum job duration, minutes |
| application ID | 3017 | 3018 | Registered Balsam application |

In the current script, the worker settings are:

```python
workers = 8 if source == "docdb" else 4
max_pending = 16 if source == "docdb" else 8
```

The Balsam job creation command also contains:

```python
"-p", "batch_size=5",
"-n", "1",
"-t", "360",
```

The walltime is currently 6 hours per indexing job.

**Important:** Changing these values does not modify jobs already
registered in Balsam. For an existing campaign, inspect registered
jobs before changing parameters or reusing a campaign name.

### 4.3 Output location

The default production output root is defined in
`scripts/submit_batches.py`:

    /flare/LLM_for_DUNE/users/aleena/askdune/production

You can override it when registering batches:

```bash
python scripts/submit_batches.py \
  --plan plans/docdb_full_40000.json \
  --output-root /flare/LLM_for_DUNE/users/aleena/askdune/production
```

This is a dry run unless `--submit` is included.

The output structure is:

```text
production/
├── docdb_full_2026/
│   ├── docdb_00000001_000250/
│   ├── docdb_00000251_000250/
│   └── ...
└── indico_full_2026/
    ├── indico_00000000_000100/
    ├── indico_00000100_000100/
    └── ...
```

Each batch must have a unique output directory.

Do not reuse an existing nonempty index directory for a fresh run.

---

## 5. Aurora queues and node allocations

Queue limits currently configured in `settings.yml`:

| Queue | Max nodes per allocation | Max queued allocations | Max walltime |
|-------|-------------------------:|-----------------------:|-------------:|
| debug | 2 | 1 | 60 minutes |
| debug-scaling | 256 | 1 | 60 minutes |
| capacity | 16 | 5 | 10080 minutes (7 days) |

These are the configured site limits, not a guarantee that PBS will
immediately grant the requested resources.

The `prod` queue is not currently included in the site's allowed
queues. Large production allocations would require separate
configuration and scheduler-policy verification.

### Which queue should I use?

**debug**

Use for short smoke tests and debugging. Maximum configured walltime
is 60 minutes, so it is not suitable for the current 360-minute
production indexing jobs.

**debug-scaling**

Use for short scaling tests. The configured walltime is also
60 minutes.

**capacity**

Recommended for the current DocDB and Indico campaigns because
individual indexing jobs request 360 minutes.

### Nodes versus jobs

A Balsam indexing job currently requests **one Aurora node**.

A PBS allocation may contain multiple nodes.

For example:

- 160 registered DocDB jobs.
- 2-node PBS allocation.
- Up to 2 one-node indexing jobs running simultaneously, subject to
  scheduler availability and other constraints.
- Remaining jobs wait for free nodes.

Increasing the number of nodes can increase the number of concurrent
jobs without changing the Python worker count within each job.

### PBS allocation walltime versus indexing job walltime

These are different:

- **Indexing job walltime:** set in `scripts/submit_batches.py`.
- **PBS allocation walltime:** set with `balsam queue submit -t`.

Current indexing job walltime: 360 minutes.

A suggested initial PBS allocation walltime is 480 minutes, giving
an 8-hour allocation.

Balsam must have sufficient remaining allocation time to schedule
a job requesting its configured walltime. A longer PBS allocation
does not necessarily mean all registered jobs will finish in one
allocation.

---

## 6. Create production batch plans

Planning is safe: it creates a JSON file but does not register or
execute indexing jobs.

### 6.1 DocDB: 40,000 IDs, 250 per job

```bash
python scripts/plan_batches.py \
  --source docdb \
  --start 1 \
  --count 40000 \
  --per-job 250 \
  --output plans/docdb_full_40000.json
```

Expected:

    Planned 160 isolated jobs

This plan has already been generated.

The planner refuses to overwrite an existing plan file. Do not
rerun the same command unless you intentionally choose a new
filename or first preserve the existing plan.

### 6.2 Indico: 15,990 events, 100 per job

```bash
python scripts/plan_batches.py \
  --source indico \
  --start 0 \
  --count 15990 \
  --per-job 100 \
  --output plans/indico_full_15990.json
```

Expected:

    Planned 160 isolated jobs

Before running the full Indico campaign, verify that the manifest
still contains 15,990 entries and that the event ordering is
unchanged.

### 6.3 Smaller pilot plan

For example, to create a new plan covering 500 DocDB IDs:

```bash
python scripts/plan_batches.py \
  --source docdb \
  --start 1 \
  --count 500 \
  --per-job 250 \
  --output plans/docdb_pilot_500.json
```

This creates two planned jobs.

**Caution:** The current submission script uses a fixed campaign
name for each source (`docdb_full_2026` or `indico_full_2026`).
Do not register overlapping pilot and production plans under the
same campaign without reviewing the registration logic and
existing output paths.

---

## 7. Register indexing jobs with Balsam

The script `scripts/submit_batches.py` reads a JSON plan and creates
Balsam job records.

By default, it performs a dry run.

### 7.1 DocDB dry run

```bash
python scripts/submit_batches.py \
  --plan plans/docdb_full_40000.json
```

Verified dry-run result:

```text
Campaign: docdb_full_2026
Planned batches: 160
Already registered: 0
Missing registrations: 160
DRY RUN ONLY: no jobs registered.
```

### 7.2 Register DocDB jobs

**This command creates Balsam jobs.**

```bash
python scripts/submit_batches.py \
  --plan plans/docdb_full_40000.json \
  --submit
```

The script asks for confirmation:

    Register 160 missing jobs? Type YES:

Enter `YES` only when ready.

This registers jobs but does not itself submit a PBS allocation.

### 7.3 Indico dry run

```bash
python scripts/submit_batches.py \
  --plan plans/indico_full_15990.json
```

### 7.4 Register Indico jobs

```bash
python scripts/submit_batches.py \
  --plan plans/indico_full_15990.json \
  --submit
```

### 7.5 Resume interrupted registration

The submission script checks existing Balsam jobs tagged with the
campaign name and skips already registered batches.

If registration stops partway through, rerun the same command
using the same plan and output root.

Do not delete existing output directories or duplicate registered
jobs.

Check the dry-run summary before proceeding.

---

## 8. Submit PBS allocations

The following commands request Aurora compute resources.

They do not create the Balsam indexing job records. Register the
jobs first using Section 7.

The installed Balsam version supports:

```text
balsam queue submit
  -n / --num-nodes
  -t / --wall-time-min
  -q / --queue
  -A / --project
  -j / --job-mode
  -tag / --tag
  --site
```

### 8.1 DocDB: 2-node capacity allocation

After registering the DocDB jobs:

```bash
balsam queue submit \
  -n 2 \
  -t 480 \
  -q capacity \
  -A LLM_for_DUNE \
  -j mpi \
  -tag campaign=docdb_full_2026 \
  --site 798
```

This requests:

- Queue: capacity
- Nodes: 2
- PBS allocation walltime: 480 minutes (8 hours)
- Project: LLM_for_DUNE
- Launcher: MPI
- Eligible jobs: DocDB production campaign only

### 8.2 DocDB: 16-node capacity allocation

After validating initial production batches:

```bash
balsam queue submit \
  -n 16 \
  -t 480 \
  -q capacity \
  -A LLM_for_DUNE \
  -j mpi \
  -tag campaign=docdb_full_2026 \
  --site 798
```

This permits up to 16 one-node indexing jobs to run concurrently,
subject to Balsam scheduling and available resources.

### 8.3 Indico: 2-node capacity allocation

After registering the Indico jobs:

```bash
balsam queue submit \
  -n 2 \
  -t 480 \
  -q capacity \
  -A LLM_for_DUNE \
  -j mpi \
  -tag campaign=indico_full_2026 \
  --site 798
```

### 8.4 Important scheduling notes

- Use `-j mpi` for the validated launcher mode.
- Keep campaign tags on allocations to isolate workloads.
- An allocation can run multiple indexing jobs over its lifetime.
- Jobs that remain queued may require additional PBS allocations.
- Avoid submitting multiple large allocations before measuring
  throughput, memory use, and failure rates.
- The site configuration currently permits up to five queued
  capacity allocations; this is not a five-job limit.

---

## 9. Monitoring

### 9.1 Balsam jobs

```bash
balsam job ls
```

### 9.2 PBS allocations

```bash
balsam queue ls
```

### 9.3 PBS scheduler

```bash
qstat -u "$USER"
```

### 9.4 Inspect command options

```bash
balsam job --help
balsam queue --help
```

Use the installed Balsam command help for detailed job inspection
and filtering syntax.

### 9.5 Inspect logs and output

Each indexing job has:

- A Balsam job record and work directory.
- Standard output/error logs.
- An isolated index output directory.
- An indexing summary printed by the original indexing script.

Inspect the job's output summary for:

- Items checked.
- Items missing.
- Items without attachments.
- Items failed.
- Items successfully indexed.
- Parent and child chunk counts.
- Elapsed time.
- ChromaDB storage size, where reported.

Do not interpret `JOB_FINISHED` as proof that every requested item
was indexed successfully.

---

## 10. Validated benchmarks

The following results were measured on Aurora using Balsam.

### 10.1 Actual completed tests

| Metric | DocDB 100 IDs | Indico 10 events |
|--------|--------------:|-----------------:|
| Requested | 100 | 10 |
| Successfully indexed | 77 | 7 |
| Parent chunks | 208 | 38 |
| Child chunks | 1130 | 262 |
| Runtime | 30.3 min | 13.6 min |
| ChromaDB storage | 23.19 MB | Not recorded |
| Python workers | 8 | 4 |
| Launcher | MPI | MPI |

DocDB 100-ID test details:

- 100 checked.
- 14 without attachments.
- 9 failed.
- 77 indexed.
- 123 attachments.
- 208 parent chunks.
- 1,130 child chunks.
- 483,752 parent text tokens.
- 488,272 child embedding tokens.
- 1,819.52 seconds elapsed.

### 10.2 Estimated production batch runtime

| Metric | DocDB 250 IDs | Indico 100 events |
|--------|--------------:|------------------:|
| Successfully indexed | ~193 | ~70 |
| Parent chunks | ~520 | ~380 |
| Child chunks | ~2825 | ~2620 |
| Runtime | ~76 min | ~136 min |
| ChromaDB storage | ~58 MB | Unknown |

These are simple extrapolations, not measured production results.

Indico estimates are especially uncertain because they are based
on only 10 events.

Storage values refer to disk usage, not peak RAM.

Peak memory usage has not yet been measured for either workload.

---

## 11. Failure handling and recovery

### 11.1 Per-document indexing failures

The original indexing scripts can report individual failures while
still exiting successfully.

Therefore, for every batch:

1. Check the indexing summary.
2. Record failed IDs or event positions.
3. Verify ChromaDB collection counts.
4. Preserve logs and output directories.
5. Plan targeted retries for failures.

Do not automatically treat all failed items as missing documents.

### 11.2 Existing output directories

The indexing scripts reject nonempty or unsafe index paths.

This prevents accidental reuse of a partial ChromaDB database.

Do not simply rerun a failed job against the same partial output
without an explicit recovery strategy.

### 11.3 Interrupted job registration

The submission script is designed to skip batches already
registered in the campaign.

Run a dry run first to identify missing registrations.

### 11.4 ONNX Runtime warnings

The DocDB 100-ID test produced ONNX Runtime thread-affinity
warnings (`pthread_setaffinity_np`).

These warnings were nonfatal in the completed test.

Thread configuration and resource usage should be monitored
during larger runs.

### 11.5 Unsupported attachments

Some attachment formats may not be supported by the existing
extractors. For example, a `.vsdx` file was skipped in testing.

Record these separately from infrastructure failures where possible.

---

## 12. Index merging and deployment

Each Balsam batch writes to a separate ChromaDB directory.

The planned postprocessing workflow is:

1. Identify completed batches.
2. Validate each batch's indexed document counts.
3. Collect failed IDs/events for retry.
4. Merge validated collections through ChromaDB APIs.
5. Verify collection names, embeddings, metadata, and counts.
6. Transfer the validated final index to the AskDUNE serving host.
7. Test retrieval before making the index available to users.

**Do not concatenate ChromaDB database files or allow concurrent
writers to a shared database directory.**

The final merging and deployment workflow is not yet implemented
or validated.

---

## 13. GitHub and repository safety

This `askdune_site` directory is currently not itself a Git
repository.

Before committing:

1. Locate the intended existing Git repository.
2. Review all changed and untracked files.
3. Exclude runtime data and sensitive information.
4. Commit only the intended source files and documentation.
5. Push to the appropriate repository and branch.

Do not commit:

- Virtual environments.
- API keys, tokens, passwords, or `.env` files.
- ChromaDB databases and generated indexes.
- PBS/Balsam runtime logs and job work directories.
- Large downloaded attachments or extracted document content.
- Private Indico or DocDB content.
- Temporary backup files such as `README.md.bak`.

JSON plans can be version-controlled if they contain only
non-sensitive batch ranges.

Keep the working Balsam site and large runtime outputs outside Git.

---

## 14. Quick reference

### Create DocDB plan

```bash
python scripts/plan_batches.py --source docdb \
  --start 1 --count 40000 --per-job 250 \
  --output plans/docdb_full_40000.json
```

### Dry-run registration

```bash
python scripts/submit_batches.py \
  --plan plans/docdb_full_40000.json
```

### Register jobs

```bash
python scripts/submit_batches.py \
  --plan plans/docdb_full_40000.json --submit
```

### Request 2 nodes on capacity

```bash
balsam queue submit \
  -n 2 -t 480 -q capacity \
  -A LLM_for_DUNE -j mpi \
  -tag campaign=docdb_full_2026 \
  --site 798
```

### Monitor

```bash
balsam job ls
balsam queue ls
qstat -u "$USER"
```

### Before starting a large campaign

- [ ] Verify source ranges and manifest.
- [ ] Confirm output root has sufficient storage.
- [ ] Review worker counts and job walltimes.
- [ ] Review queue, nodes, and allocation walltime.
- [ ] Run submission dry run.
- [ ] Confirm campaign tags.
- [ ] Validate initial production batches before scaling.
- [ ] Preserve failure logs for targeted retries.


---

## Complete Balsam Pilot Submission Examples

The following examples demonstrate the two-step workflow for
running AskDUNE indexing jobs on Aurora.

Run these commands from the `balsam_aurora` directory with
the Balsam virtual environment activated.

### 1. DocDB Pilot (250 documents)

**Step 1: Register the indexing job**

```bash
python scripts/submit_batches.py \
  --plan plans/docdb_pilot_250.json \
  --campaign docdb_pilot_250_2026 \
  --submit
```

**Step 2: Submit the PBS allocation**

```bash
balsam queue submit \
  -n 1 \
  -t 420 \
  -q capacity \
  -A LLM_for_DUNE \
  -j mpi \
  -tag campaign=docdb_pilot_250_2026 \
  --site 798
```

### 2. Indico Pilot (100 events)

**Step 1: Register the indexing job**

```bash
python scripts/submit_batches.py \
  --plan plans/indico_pilot_100.json \
  --campaign indico_pilot_100_2026 \
  --submit
```

**Step 2: Submit the PBS allocation**

```bash
balsam queue submit \
  -n 1 \
  -t 420 \
  -q capacity \
  -A LLM_for_DUNE \
  -j mpi \
  -tag campaign=indico_pilot_100_2026 \
  --site 798
```

### 3. Monitor the Jobs

Check PBS allocations:

```bash
balsam queue ls
```

Check indexing jobs:

```bash
balsam job ls --tag campaign=docdb_pilot_250_2026
balsam job ls --tag campaign=indico_pilot_100_2026
```

### 4. Important Scheduling Notes

- Register indexing jobs before submitting PBS allocations.
- The `--campaign` value must match the allocation's `-tag campaign=...`.
- Each pilot indexing job requests 360 minutes.
- The PBS allocation requests 420 minutes to accommodate the indexing job and startup overhead.
- An allocation that is too short may exit without running its indexing jobs.
- `PREPROCESSED` means the indexing job is registered but has not started.
- A PBS allocation being `finished` does not necessarily mean the indexing job completed successfully.
- Check existing jobs and allocations before submitting again to avoid duplicates.
- The site ID `798` is specific to the current AskDUNE Aurora Balsam site.
