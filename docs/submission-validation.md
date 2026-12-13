# Submission verification

This checkout combines the user guide and offline verifier from GitHub's main
branch with the Think Earlier ablation, report, and robustness commits. The
[report guide](final-report.md) maps the seven required sections and links each
deliverable. The [source-to-test index](development/source-documentation.md)
identifies module-level checks as well as remaining gaps.

## Environment and commands

The standard environment used Python 3.13.2 and
[`requirements-freeway.txt`](../requirements-freeway.txt). The historical smoke
fixture used Python 3.13.5 and [its separate requirements](../requirements-freeway-smoke.txt)
with RealtimeGym at `3d5b3ef37dafee25ca2e8d2e8d71f5fe842eda7b`.
After dependency setup, the tests and analysis ran in a Linux container
with networking disabled, a read-only source mount, and writable temporary
storage. Compute was local CPU time. No inference calls or new episodes from
a model were needed.

```sh
python scripts/verify_offline.py \
  --smoke-python /path/to/smoke/bin/python \
  --smoke-pythonpath /path/to/pinned/RealtimeGym/src
git diff --check
```

See [Testing](testing.md#run-every-offline-suite) for the exact environment setup.
The initial Linux attempt used a base interpreter without the project
dependencies. Installing the documented environments resolved those import
failures. The new train-only delay test also needed a fixture with both policy
arms, matching the scored data schema.

## Results

| Suite | Passed |
| --- | ---: |
| Core Freeway and offline audits | 91 |
| Decision model, setup and verifier | 171 |
| Observation age and CPU baselines | 29 |
| Worksheets | 21 |
| Anticipatory reasoning | 82 |
| Diagnose-Then-Fix | 32 |
| Frozen actor/advisor baselines | 17 |
| Historical smoke | 7 |
| **Total** | **450** |

The final rerun reported zero failures, errors, or skips.

## Evidence and report checks

- The full-game audit read 2,016 original cases. Regenerating the paired table
  produced the checked-in table byte for byte. The same summary rendered the
  efficiency PDF. [Archive and analysis commands](game-robustness.md)
- Regenerating the 48-case ablation produced byte-identical case and summary
  CSVs from the checked-in logs. [Ablation reproduction](anticipate.md#reproduce)
- The [report PDF](report/main.pdf) was compiled from the checked-in source and
  contains all seven required sections. The compile retained existing
  underfull-line warnings.
- A source audit found an opening docstring or descriptive header in every
  nonempty maintained Python module, excluding archived evidence. Historical
  source snapshots and original result files were preserved.

This verification covers offline behavior and reproducible analysis. Live
model services, GPU generation and full video encoding were not exercised.
The coverage percentages in the report refer to the historical report
validation snapshot.
