# CPU-only matched Freeway baselines

## Research question

The hypothesis was that budgeted deliberation would improve net lane progress over quick decisions, at the cost of more tokens and CPU time per call. Always Up and the existing greedy-safe controller anchor the comparison. The greedy controller can simulate the next transition for each action and serves as a privileged local comparator.

## Protocol and acceptance checks

- Both LLM strategies use Ollama's installed Qwen3‑4B Q4_K_M with the same digest, prompt, legal actions, temperature 0, seed 7, and 4,096-token context. They differ in native thinking and total generation cap. Each strategy gets one request per model decision and the same stay fallback for an unusable response. Truncation is counted separately from invalid formatting. The runner requests zero GPU layers and checks the active model digest and zero VRAM.
- The pilot used one Easy and one Hard development start, seed index 0. The final candidates are drawn from the observation-age study's test split, whose seed indices are 5–7. In that study, 0–3 are training and 4 is validation. These labels establish split eligibility for this task. Some of these starts have appeared in previous analyses.
- The token clock charges one simulated waiting turn per complete 1,000 generated tokens, using the existing observation-age implementation. Traffic advances on each action or waiting turn. CPU latency measures elapsed request time, including prompt processing and any loading. The clock uses generated tokens including reasoning and excludes prompt tokens and wall time.
- Net progress is final player height minus starting height, measured in lane rows. The starting curb is y=0, a collision resets the player to y=0, and a crossing is credited as y=9 even though the simulator resets its terminal position. Maximum progress uses the highest recorded post-transition height under the same convention. For decision replay, a negative value means the player ended lower than the saved start.
- The runner writes the selected protocol and exact seed/prefix manifest before evaluating any held-out model actions. Identical starts must reproduce the saved observations. Checkpoints retain raw calls and per-strategy episode status. The summary admits a start only after all four strategy episodes finish. A horizon stop is a completed observation even if no crossing occurs.
- Execution allowance is 1,500 seconds across pilot and evaluation using local CPU and zero paid API spend. The runner stops when the manifest is complete or the deadline is reached. The pilot-based selector tries 4 starts × 30 turns, 4 × 20, and 2 × 20 before switching to up to 20 decision replays. Its conservative forecast includes a 20% margin. Replaying a decision means evaluating the selected action once, then using the same greedy continuation until five total turns or a crossing.

The October evidence uses live wall-clock ticks and a different baseline set. The saved observation-age calls use Qwen3‑8B with different caps and a possible extra follow-up, and the previous standalone Qwen episode runner waits for its action. The new run uses its own matched records.

## Development pilot

Each row covers the same Easy and Hard seed-0 starts. Prompt processing is Ollama's reported prefill duration, which can include cache reuse. Tokens per second use server generation time, while latency uses client wall time.

| Shared prompt | Mode | Cap | Valid | Truncated | Mean prompt (s) | Mean latency (s) | Generated tokens/s |
|---|---|---:|---:|---:|---:|---:|---:|
| actor | quick | 16 | 2/2 | 0 | 12.64 | 15.94 | 27.83 |
| actor | deliberate | 128 | 0/2 | 2 | 0.20 | 9.73 | 13.46 |
| actor | deliberate | 384 | 0/2 | 2 | 8.02 | 45.43 | 10.29 |
| actor | deliberate | 768 | 0/2 | 2 | 0.52 | 76.86 | 10.11 |
| concise | quick | 16 | 2/2 | 0 | 9.76 | 10.22 | 9.05 |
| concise | deliberate | 256 | 0/2 | 2 | 0.18 | 32.52 | 7.92 |
| concise | deliberate | 384 | 0/2 | 2 | 0.16 | 25.82 | 15.15 |
| concise | deliberate | 768 | 0/2 | 2 | 0.23 | 50.06 | 15.52 |

Both quick-prompt variants returned valid actions. Every deliberate pilot call consumed its cap before returning an action. The concise shared prompt asked for short internal reasoning, with the same instructions for both modes. It also produced two truncations at every tested deliberate cap. The pre-evaluation rule broke the tie in valid-action count by choosing the lowest cap, 128, with the original shared actor prompt.

The conservative four-board, 30-turn gameplay forecast was 3,186 seconds (53.1 minutes) before headroom. Even two 20-turn games were outside the remaining allowance with headroom. The runner froze a 20-snapshot decision-level manifest with five total turns per replay. It took five existing test snapshots per seed-index/difficulty group from seeds 5 and 6, ranking candidates by SHA-256 of their saved IDs. Only the first decision differs by strategy. Every later turn uses the common greedy-safe controller.

## Results

All 20 matched snapshots completed for all four strategies, with 10 Easy and 10 Hard. The run recorded 80 replays and 40 evaluation model calls, with zero interrupted episodes, model errors, or timeouts. The first decision is isolated over a five-turn horizon with a common greedy continuation.

| Strategy | Boards | Crossings | Mean progress (rows) | Mean collisions | Mean tokens/decision | Mean CPU seconds/decision | Invalid responses | Truncations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always advance | 20 | 4 | 1.90 | 0.50 | — | — | 0 | 0 |
| Greedy controller | 20 | 4 | 1.80 | 0.45 | — | — | 0 | 0 |
| Quick LLM | 20 | 4 | 1.85 | 0.50 | 2.00 | 12.16 | 0 | 0 |
| Budgeted deliberate LLM | 20 | 2 | 0.85 | 0.55 | 128.00 | 10.71 | 0 | 20 |

### Difficulty breakdown

Each cell covers 10 matched snapshots per strategy. The complete difficulty-stratified cost and response metrics are in [summary.csv](summary.csv).

| Strategy | Easy crossings | Easy mean progress | Easy mean collisions | Hard crossings | Hard mean progress | Hard mean collisions |
|---|---:|---:|---:|---:|---:|---:|
| Always advance | 3 | 2.50 | 0.40 | 1 | 1.30 | 0.60 |
| Greedy controller | 3 | 2.30 | 0.30 | 1 | 1.30 | 0.60 |
| Quick LLM | 3 | 2.40 | 0.40 | 1 | 1.30 | 0.60 |
| Budgeted deliberate LLM | 1 | 0.40 | 0.50 | 1 | 1.30 | 0.60 |

### Interpretation

Always advance had the highest mean net progress at 1.90 lane rows, with quick close at 1.85 and greedy at 1.80. All three crossed in four replays. Greedy had the fewest collisions, 0.45 per snapshot. Its first action uses simulator lookahead, and its policy is also the common continuation.

The 128-token deliberate setting averaged 0.85 lane rows and two crossings. It used 64× as many generated tokens as quick and trailed quick on seven snapshots, tied on 12, and led on one. The difference in mean progress came from the Easy group. The Hard group tied on mean progress and crossings. All 20 deliberate calls truncated without a final action, so all 20 executed Stay as a fallback. Quick returned 19 Up actions and one Stay, all properly formatted. The observed extra generation produced no usable deliberate decisions, so this run provides evidence about this budget and fallback policy. A larger study with valid deliberate actions is needed to estimate the benefit of deliberation itself.

Deliberate spent 10.47 seconds in generation per call versus 0.12 for quick, yet had lower measured end-to-end latency. Quick ran first on every snapshot and averaged 11.60 seconds of prompt processing, versus 0.21 seconds for deliberate. This ordering allows prompt-cache reuse for the second call, so the measured end-to-end gap depends on the benchmark order. At 1,000 generated tokens per turn, both output caps result in zero simulated waiting turns. The run therefore measures a first-action and fallback tradeoff at this rate. Full-game performance, other rates, and generalization across difficulty would require more evaluation. The 20 snapshots share four seed/difficulty groups and should not be treated as independent games.

### Usage

Total elapsed execution from the start of the pilot was 16 minutes 32 seconds. The pilot measured 16 requests and 5,384 generated tokens. Evaluation measured 40 requests and 2,600 generated tokens, with 457.23 total seconds of inference elapsed time. Local CPU was the only inference resource and paid API cost was $0.

## Reproduction

From the repository root with Python 3.13 and local CPU-accessible Ollama, activate a virtual environment with the pinned Freeway requirements and install Matplotlib for the figures. The installed model tag is `qwen3:4b-q4_K_M`. Compare its digest with [runtime.json](runtime.json). Use a fresh directory for a new run.

```sh
python -m pip install -r requirements-freeway.txt matplotlib==3.11.2
python -m age_study.cpu_baselines results/final_baselines_cpu_reproduction \
  --replay-config results/final_baselines_cpu
python -m age_study.cpu_baselines_summary results/final_baselines_cpu_reproduction
```

To rerun the original pilot and allow the runner to select coverage based on your CPU timings, omit `--replay-config`. The fixed-manifest command uses a fresh 25-minute execution allowance. Its completed coverage can still depend on hardware. Regenerate the published tables and figures from saved records without Ollama using `python -m age_study.cpu_baselines_summary results/final_baselines_cpu`.

## Artifacts

[Configuration and starts](config.json) · [Runtime and model digest](runtime.json) · [Pilot calls](pilot.jsonl) · [Pilot summary](pilot_summary.csv) · [Episode checkpoints](episodes.jsonl) · [Model decision traces](decisions.jsonl) · [Coverage](coverage.json) · [Summary CSV](summary.csv) · [Progress PNG](mean_progress.png) / [SVG](mean_progress.svg) · [Cost table PNG](collision_and_cost.png) / [SVG](collision_and_cost.svg)

## Human review and checks

Codex assisted with the runner, evaluation, replay audit, and report. Base revision `a82d0bb88c3810d4884916d26df9edfbb146aa6a`. Changes are isolated on `codex/final-baselines-cpu`. The research code is in `age_study/cpu_baselines.py`, `age_study/cpu_baselines_summary.py`, and `age_study/tests/test_cpu_baselines.py`. All new evidence lives in this results directory.

| Check | Result |
|---|---|
| `SDL_VIDEODRIVER=dummy python -m unittest discover` | 35 passed with the evaluation interpreter, Python 3.13.2. |
| `python -m unittest age_study.tests.test_cpu_baselines -v` | All three targeted checks passed, covering deterministic observation/prompt reconstruction, truncation fallback and interrupted-group exclusion. The combined targeted, observation-age, and reproducibility command passed 15 checks. |
| `SDL_VIDEODRIVER=dummy python -m unittest discover -s tests` | 155 passed and the existing smoke fixture failed on exact provenance under the evaluation interpreter. The first rerun with NumPy 2.2.6 exposed the Python 3.13.5 fixture requirement. This failure also reproduced on the base checkout. The exact-runtime rerun required `PYGAME_HIDE_SUPPORT_PROMPT=1` so the subprocess emits only JSON. The full test directory passed all 156 tests under Python 3.13.5 with NumPy 2.2.6 and that flag. |

The original execution started with `python -m age_study.cpu_baselines results/final_baselines_cpu`. During development, a second invocation with `--resume-pilot` read the completed pilot checkpoints, tried the concise prompt, and ran evaluation under the original deadline. The new evaluation ran once. The fixed-manifest command for a second live inference run was left unexecuted to preserve the approved compute allowance.

The offline summary command replayed all 80 saved action sequences and matched each turn's height, collision flag, and crossing flag. A separate raw audit reconstructed all 20 saved observations and validated all 40 request prompts, action parses, output caps, model digests, CPU loads, and recorded first actions. Both PNG figures were rendered from these completed records.
