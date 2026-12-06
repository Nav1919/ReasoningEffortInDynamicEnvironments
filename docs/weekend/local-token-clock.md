# Approved local token-clock development pilot

The owner approved the rendered proposal after reviewing the wall-clock and
fresh-state failures. Keep that proposal immutable; a separate approval receipt
binds its exact file SHA-256. This pilot retains Qwen3:8b, its served digest and
the repository actor prompts, and changes the experimental clock/scoring with
explicit owner approval. Historical grounded and live data remain separate.

`python -m local_token_clock PROPOSAL APPROVAL INSTALLATION EMPTY_OUTPUT` runs
inside the dedicated local experiment container. Host setup, shared budget,
approval receipt, image identity, private networking, sleep prevention and
independent deadline watchdog are maintained outside this repository.

The pilot reconstructs development starts 2 and 3 after UUU, verifies their exact
snapshots and literal approved requests, then collects one native quick and one
native deliberate answer per snapshot. The only extra generation is a recorded
S warmup: at most five calls, 180 seconds per request and 1200 seconds total,
zero paid model APIs, no retries, rescue answers, training or held-out calls.
The output/context ceilings are explicitly 8192/16384 on the local Q4_K_M GPU
runtime; this data is separate from historical vLLM/BF16 data.

The existing age-study parser and completed-response check apply. Incorrect
actions remain scored outcomes. Invalid/truncated responses, missing token
counts and transport failures stay in the denominator with explicit statuses;
they receive no substituted S action. On transport failure, later requests
remain missing. A proposal cannot be delivered twice through the shared host
ledger. Raw started/completed/failed HTTP attempts are preserved durably.

Scoring uses existing rates 4000/1000/250 generated tokens per world turn, ages
0/2 turns and four continuation turns after the latest candidate landing.
Within a snapshot/rate/age both modes share the same horizon. The continuation
is the existing greedy-safe simulator reference, not an LLM policy. No
unrecorded interruption arms are invented. Two snapshots produce twelve
correlated counterfactual settings and 24 mode rows; the statistical unit count
is still two. These are single-decision development results, not whole-policy
crossings, held-out evaluation or evidence of general superiority.

Acceptance: immutable source/request/split validation, recorded runtime/model
identity and GPU placement, complete call-status accounting, honest paired
coverage and reproducible time-matched scores. A positive finding is not an
acceptance requirement. Stop after the approved pilot for human review.

Tests: `python -m unittest test_local_token_clock -v`; synthetic requests verify
scope/prompt drift refusal, no retries, no invented interruption results,
retained invalid/missing cells and common horizons. Codex-assisted implementation
at the owner's request; no model result is claimed by those tests.
