# FOGO PACS reproduction runner

Pinned upstream: `cruiseresearchgroup/FOGO` at `59a769f53c781c7ce5351551b1a4e948f6ca1619`.

The Modal image clones the upstream repo read-only, converts the pinned public `flwrlabs/pacs` dataset revision `394113073258ead631f617d2e13bb377c0715c4b` into the upstream folder layout, runs the authors' `scripts/run_pacs.sh`, and writes all raw logs plus `modal_job.json` metadata to the public-results volume.

Modes:

- `dataprep`: conversion and count check only.
- `smoke`: Muon + FOGO, order 0, seed 0.
- `full`: Muon + FOGO, orders 0/1/2, seeds 0/1 (12 training runs).
- `full-with-adam`: optional Adam reference added.

Commands:

```bash
cd reproduce
modal run modal_run.py --mode dataprep
modal run modal_run.py --mode smoke
modal run modal_run.py --mode full
```

No command should be run until the participant has approved the expected GPU spend.
