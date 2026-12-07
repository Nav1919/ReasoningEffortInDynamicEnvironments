# December 6 research execution and replay

Run `python scripts/research_runs/verify_evidence.py` to check the published
artifact checksums without API access. In the pinned Freeway environment from
the repository setup instructions, add `--replay` to independently verify
the recent closed-loop trajectories and matched snapshot outcomes. The
verification only reads files; it never sends observations to model services.

The `archive/` directory records the experiment collectors as retained at
handoff, with the machine-specific key path replaced by the explicit
`OPENAI_API_KEY_FILE` environment setting. They are source evidence for the
run order, request construction, time/usage accounting, and bounded launch
logic. Some were edited between pilots (e.g. the original, expanded and hard
episode modes); they are not claimed to be bit-for-bit historical versions
of every invocation. Each run's exact configuration, literal requests,
original result journal, and source commit are in the accompanying evidence.

The archived host launchers assume a Windows experimental workspace, an
already configured private Ollama network and the pinned scientific worker
image; they are not standalone installation scripts. Setup, host credentials,
Hermes state, publishing and VPS orchestration remain external to this
repository, per `AGENTS.md`. Do not run the archived paid collectors as part
of verification or expect them to reproduce provider sampling deterministically.
Fresh collection requires a separately approved new protocol, a configured
runtime, and a new output directory/budget; the frozen held-out results must
not be replaced or used for tuning.

The reusable research modules and unit tests live at the repository root.
`evidence/20261206-adaptive-effort/` is the reviewable record of the entire
experimental sequence, including failed local-model readiness gates, raw
model requests/responses, partial and full episodes, protocols, receipt
summaries, results, and final reports. Large JSON/JSONL items are gzip encoded;
the manifest records source and published hashes. Opaque provider-encrypted
reasoning blobs and local filesystem paths are omitted or redacted, while
visible model text, output tokens, latency, actions and labels remain intact.
