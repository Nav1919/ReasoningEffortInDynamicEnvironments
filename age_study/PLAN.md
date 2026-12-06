# Finish plan: Wed Dec 2 → Fri Dec 4 (talk Dec 8)

## Timeline
| When | Who | What | Done when |
|---|---|---|---|
| Wed AM | Rhea | Copy `age_study/` into the repo on a branch; run tests + stub pipeline locally | `python -m unittest age_study.tests.test_age_study` passes |
| Wed midday | Rhea | RunPod pilot (`--limit 20`), check RUNPOD.md pilot criteria | fallback <10%, modes differ |
| Wed PM | Rhea | Full `pairs` + `interrupts` run, **stop pod** | `calls.jsonl` ≈ 1,050 lines |
| Wed night | Rhea | `replay` → `analyze --split val`; freeze; `analyze --split test` once | `results/summary.json` |
| Thu AM | Akash | Closed-loop sanity: his existing `--reasoning` vs `--thinking off` qwen3:8b episodes on 2–3 seeds (already built); report as limited validation | 1 table |
| Thu | Pranav | Slides 1–4 + "what didn't get done"; Akash slides 5–7 + demo; Rhea results slides 8–12 | draft deck |
| Thu PM | all | DTF secondary slide **only if** main results are in | — |
| Fri | all | Two timed dry runs (<14 min), Q&A drill below | |

## Deck (15 min hard cap → aim for 13). Rubric points in brackets.
1. **Title + team** (all three speak: 20 pts completion)
2. **Goal, 45 s** [10]: "When an agent's view of the world is already old, should it still think hard?" One sentence on Freeway.
3. **How we got here** [20, "how you arrived at it"]: proposal (router, SFT+GRPO, 3 envs) → mentor rescope → Oct pilot finding (qwen3:4b fails even on frozen states; slower ticks 0/5 → 2/5 crossings) → Akash: qwen3:8b + thinking crosses when the world pauses (score 86) → so the tradeoff is real → final study.
4. **Method in one picture**: snapshot → fast/deliberate call once → replay under 3 update rates × 2 observation ages. Key trick: the model input does not depend on rate or age, so 2 calls cover all 6 conditions.
5. **Utility + controls**: lanes gained at a common end turn; paused control (quality only), fast+delay control (timing only).
6. **Selectors**: 5 policies + random matched compute + the frozen tree (fig6). Say "frozen on val before test".
7. **Demo** [10]: `python -m age_study.demo` output: the board, both answers, and the outcome table at each rate (concrete inputs → outputs).
8. **Fig 1**: where deliberate pays off (interpret: which rate/age flips the sign).
9. **Fig 3**: better answer vs. cost of acting later. This is the "why".
10. **Fig 2**: policy comparison with CIs. State the headline: does age add beyond rate? (`age_adds_beyond_rate`)
11. **Fig 5 + TA question**: interrupting vs. choosing up front.
12. **Not accomplished and why** [10]: no SFT/GRPO router (rescoped, and a tree is enough to test the question); no Gaia2/Mobile (integration cost); no 3-level effort (only native on/off control); closed loop is limited; logical-clock time, not wall clock; DTF explored and paused (if no results).
13. **Takeaways + next steps**.

Rule for every chart: title states the takeaway, say what the axes are, one sentence of interpretation.

## Q&A drill (10 pts). Prepare a 2-sentence answer for each.
- **TA: "Providers let you interrupt or steer mid-reasoning, so does choosing effort up front matter?"** We tested it directly:
  `interrupt_deadline` = always start thinking, force an answer when the deadline hits (ThoughtTerminator-style forced `</think>`).
  Compare with the age-aware tree (`tree_vs_interrupt` CI) and the hindsight-best cut (an upper bound on any interruption rule).
  Point to note either way: interruption still needs a *when-to-stop* rule, which is the same age/rate signal; the tree is a cheap version of it.
- Why a decision tree, not an LLM router? → The question is whether the *signal* exists; a depth ≤ 3 tree shows it and is inspectable. ARES-style training was out of budget.
- Isn't update rate given to the selector? → Yes, it's an explicit assumption; the noisy-rate test (`noisy_rate_utility`) shows the sensitivity.
- Tokens → turns is a modeling choice? → Yes, a logical clock calibrated in tokens/turn; wall clock would add GPU noise. Same as RealtimeGym's token-based mode.
- Why the greedy-safe continuation? → Identical for every branch, non-LLM, predeclared; measures the local consequence of one decision. Closed loop checks transfer.
- Isn't snapshot independence violated? → CIs are bootstrapped over trajectory clusters; splits are by env seed.
- Difficulty E vs H? → In RealtimeGym the tier only changes the seed pool, so we also use observable complexity features (threats near the player).
- Why is this new vs AgileThinker/Gaia2? → They show delay hurts; we ask whether *observation age* is a useful selection signal beyond complexity and update rate, with controls that separate answer quality from timing.
