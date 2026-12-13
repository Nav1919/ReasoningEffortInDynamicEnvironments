# Think Earlier: game-level robustness and efficiency

**Question.** Does the improvement over Think Now remain when uncertainty is
estimated across matched games, and how much inference does each policy use?
The evaluation reuses the frozen Freeway archive, Qwen3-8B, prompt C, two speeds,
two per-job thinking budgets and Easy/Hard seeds 2–7. Compute allowance was local
CPU analysis and zero model requests. The audit ends after checking provenance,
case coverage, paired estimates and reproducible report outputs.

## Evidence and commands

The [original results archive](https://github.com/shohinirheasarkar/DiagnoseThenFix/tree/5b91a4dff19c55e930ddf6b455b940f69ee42e68/results/freeway-anticipate-freeway-final)
records experiment source commit `6c5e14e7c5c7e787420bbbee8ef2e02dae363b68`.
The only compressed part has SHA-256
`b3db28ed5ad352a906a1b291d14bfa159cd176602132ccaecb0d547b5c343011`.
Git archive extraction retrieves bytes without running any of the experiment
launchers. From the root of this branch, in a shell with Git, tar and Python
with NumPy, pandas and Matplotlib:

```sh
git fetch --no-tags https://github.com/shohinirheasarkar/DiagnoseThenFix.git refs/heads/anticipate-results
git archive --format=tar --output=freeway-records.tar 5b91a4dff19c55e930ddf6b455b940f69ee42e68 results/freeway-anticipate-freeway-final
tar -xf freeway-records.tar
python -m anticipate.analysis.summarize_final --game-robustness --results results/freeway-anticipate-freeway-final/final.jsonl.gz.part-aa --out results/robustness-check
python -m anticipate.analysis.plot_final --game-robustness results/robustness-check/game_robustness.json --out results/robustness-check
python -m unittest anticipate.tests.test_game_robustness -v
git diff --check
```

Use a fresh output directory. The [checked-in JSON](../anticipate/results/robustness/game_robustness.json)
contains per-game crossing, crash, token,
job and request counts, pooled arm means, paired estimates and the fast 2k
diagnostics. The checked-in table and figure are
[`docs/report/paired_games.tex`](report/paired_games.tex) and
[`docs/report/figures/fig_game_efficiency.pdf`](report/figures/fig_game_efficiency.pdf).
The report prose sits under Think Earlier results, with the resampling design in
the Think Earlier methods and an audit sentence in Testing and Validation.
The branch's LaTeX numbering differs from the numbers in the task brief, so
these additions use the corresponding sections by name.

## Audit and interpretation

- All 2,016 lines were finished, their case IDs matched the configuration
  digests, and there were zero duplicate IDs, score disagreements, invalid
  request counters or missing cases. The four primary contrasts have 12 live
  pairs apiece. The 216 live records include other policy arms. The 1,800 frozen
  records reuse 100 snapshot starts across arms and settings.
- The 32 published arm values checked across the four primary settings
  matched the raw logs at their displayed precision: crossed, mean crashes,
  generated tokens and decision jobs for both arms. Historical point values
  and intervals are retained. The supplemental intervals use a different
  procedure, with 20,000 paired percentile draws stratified by difficulty and
  a deterministic seed of 473.
- The appendix values labeled “Calls” matched job counts. The turn-level
  `model_calls` field counts backend requests and the `job` field counts
  submitted decisions. One job can make multiple requests. At medium speed
  and 1k, the mean job counts were 91.8 vs. 1.6 and the mean backend-request
  counts were 183.7 vs. 3.2 (Think Now vs. Think Earlier). Appendix labels
  now identify jobs. The ablation CSV exposes both counters and its job
  values remain intact.
- Saved trap states share source games. The supplemental frozen result first
  averages paired outcomes within each source game and then gives each of
  the 12 games equal weight. Its crash interval excludes zero in the first
  three settings. It is a distinct endpoint from a full-game crossing.
  `age_study/analyze.py` already uses paired trajectory-cluster resampling
  for its policy intervals and remains the source of Study 1 estimates.
- At fast 2k Think Earlier crossed seven games vs. six and the paired
  difference interval includes zero. Only 14 of 557 Hard-game hazard turns
  met the strict scheduler threshold (warning more than nine turns ahead).
  Four Hard games submitted no jobs. The exact model-free search crossed
  all 12 games without crashes and can evaluate action sequences without
  spending simulator time on generated tokens.

The six targeted tests and the source-data audit ran under Python 3.13.5.
Two analysis runs produced byte-identical JSON and LaTeX tables. The local
report compiled in Tectonic (run `tectonic main.tex` from `docs/report/`)
with the existing underfull-box warnings. The new table and figure were
inspected in the compiled PDF.
The pre-existing combined analysis suite could not import the Unix-only
`fcntl` module on Windows. That suite's existing tests were not rerun in
the new analysis environment.
