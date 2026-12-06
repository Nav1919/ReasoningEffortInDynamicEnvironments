# Qwen routing / GPT actor: proposed development pilot

Hypothesis: choosing GPT reasoning effort from public observations and timing
can improve progress under delay relative to a single fixed effort. This is a
new experiment family, separate from the Qwen-only token-clock results.

Proposed actor: GPT-6 Luna, `gpt-6-luna` (verify available model and returned
version before freezing). Native low, medium, and high effort, one identical
board prompt and output-token ceiling. No tools or hidden simulator inputs.
Router: existing local Qwen3:8b digest, thinking disabled; only public board,
observation age, and seconds per turn enter the router. The adaptive actor
gets its own independent GPT response, not a cherry-picked baseline result.

Start with four easy development snapshots (seeds 0–3, prefix UUU), age zero,
one second per turn. Verify snapshot recreation and prompt bytes first. Four
local router calls and at most 16 GPT requests, no automatic retries. Suggested
initial ceiling 2048 output tokens including reasoning, 20 minutes and $2 total
API allowance. These limits are proposed, not execution authorization. Freeze
exact model identifiers, pricing, maximum input length, request order and
timeout/reservation before any paid run. Incomplete output is explicitly
unscored; record failures and report their frequency for every policy. No
held-out input, automated publication, or substitution of model actions.

Record all responses, usage (including reasoning tokens), status, selected
effort, elapsed seconds and prompt. Include router time in adaptive latency.
Use common-horizon simulator replay with waiting and identical reference
continuation; compare progress, collisions, and elapsed time. This is a
single-decision counterfactual, not whole-game policy performance. Expand to
balanced development situations and randomized request order only after pilot
review; freeze the router before held-out evaluation.

Acceptance: offline tests verify identical actor input/model/budget, correct
effort selection, router overhead, invalid routing and development split.
Live acceptance additionally requires an explicitly authorized API budget,
configured API credentials, bounded transport, durable attempt journal,
model-version verification and replay of recorded responses. No paid requests
or real model results were produced by the offline tests.

Verification: `python -m unittest test_adaptive_gpt -v`.
