# Collect the paired, interrupted, and worksheet responses used by the observation-age study
# without dropping failed requests.
# Use python -m age_study.collect_calls --help. Reads snapshot and call JSONL, calls a configured
# OpenAI-compatible endpoint, and appends JSONL results.
# Tests: age_study/tests/test_age_study.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/62).
# Tests: age_study/worksheet/tests/test_thinking_budget.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66, https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67).
# Tests: age_study/worksheet/tests/test_worksheet_experiment.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65, https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).
# Added regression coverage: age_study/tests/test_age_regressions.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/73).
# Remaining coverage: Live provider and real tokenizer compatibility remain unverified.

"""Step 2: one fast and one deliberate call per snapshot (+ interrupt cuts).

Talks to any OpenAI-compatible server. Intended: vLLM serving Qwen/Qwen3-8B
on a RunPod GPU (see age_study/RUNPOD.md). Resumable: rerunning skips jobs
already in the output file. Failed requests are written, never dropped.

    # paired fast/deliberate calls (+ a 10% repeat subset)
    python -m age_study.collect_calls pairs --snapshots age_study/data/snapshots.jsonl \
        --out age_study/data/calls.jsonl --base-url http://localhost:8000/v1

    # TA question: cut each deliberate trace at k tokens and force an answer
    python -m age_study.collect_calls interrupts --calls age_study/data/calls.jsonl \
        --snapshots age_study/data/snapshots.jsonl --out age_study/data/interrupts.jsonl
"""
import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from age_study.common import INTERRUPT_CUTS, parse_action

from age_study.worksheet.config import THINKING_BUDGET, THINKING_VARIANTS
from age_study.worksheet.examples import pick_examples
from age_study.worksheet.parse import parse_worksheet
from age_study.worksheet.prompts import build_prompt as build_worksheet_prompt

WORKSHEET_VARIANTS = tuple(
    variant + suffix for variant in ("worksheet", *THINKING_VARIANTS)
    for suffix in ("", "_examples")
)
LEGACY_WORKSHEET_VARIANTS = {"thinking": "thinking_unbudgeted",
                             "thinking_examples": "thinking_unbudgeted_examples"}
FORCE_WORKSHEET = "\n\nTime is up. Write the worksheet now.\n</think>\n\n"
FORCE_JSON = "\n\nTime is up. Return only the requested JSON answer.\n</think>\n\n"
WORKSHEET_MAX_TOKENS = 512
MODEL = "Qwen/Qwen3-8B"
TEMPERATURE, TOP_P = 0.6, 0.95       # same sampling for both modes
FAST_MAX_TOKENS = 16
DELIB_MAX_TOKENS = 8192
REPEAT_FRACTION = 0.10
FORCE_ANSWER = "\n\nTime is up. I have to commit to one move now.\n</think>\n\n"

_lock = threading.Lock()
_tokenizer = None


def tokenizer():
    global _tokenizer
    if _tokenizer is None:
        from transformers import AutoTokenizer
        _tokenizer = AutoTokenizer.from_pretrained(MODEL)
    return _tokenizer


def count_tokens(text):
    if not text:
        return 0
    try:
        return len(tokenizer().encode(text, add_special_tokens=False))
    except Exception:
        return None


def post(base_url, path, payload, timeout=1800):
    req = Request(f"{base_url.rstrip('/')}{path}", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json",
                           "Authorization": "Bearer EMPTY"}, method="POST")
    t0 = time.time()
    try:
        with urlopen(req, timeout=timeout) as r:
            return json.loads(r.read()), None, time.time() - t0
    except (HTTPError, URLError, TimeoutError, OSError) as e:
        body = e.read().decode()[:500] if isinstance(e, HTTPError) else ""
        return None, f"{type(e).__name__}: {e} {body}", time.time() - t0


def split_reply(message):
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    content = message.get("content") or ""
    if not reasoning and "</think>" in content:   # server without a reasoning parser
        reasoning, content = content.split("</think>", 1)
        reasoning = reasoning.replace("<think>", "")
    return reasoning.strip(), content.strip()


def chat(base_url, prompt, thinking, max_tokens, seed):
    payload = dict(model=MODEL, messages=[{"role": "user", "content": prompt}],
                   max_tokens=max_tokens, temperature=TEMPERATURE, top_p=TOP_P, seed=seed,
                   chat_template_kwargs={"enable_thinking": thinking})
    return post(base_url, "/chat/completions", payload)


def run_pair_job(job, snap, base_url):
    thinking = job["mode"] == "deliberate"
    prompt = snap["prompt_deliberate" if thinking else "prompt_fast"]
    resp, err, latency = chat(base_url, prompt, thinking,
                              DELIB_MAX_TOKENS if thinking else FAST_MAX_TOKENS, job["seed"])
    rec = dict(job, error=err, latency_s=latency, followup=False)
    if resp:
        choice = resp["choices"][0]
        reasoning, content = split_reply(choice["message"])
        usage = resp.get("usage") or {}
        rec.update(content=content, reasoning=reasoning, finish_reason=choice.get("finish_reason"),
                   completion_tokens=usage.get("completion_tokens"),
                   prompt_tokens=usage.get("prompt_tokens"),
                   reasoning_tokens=count_tokens(reasoning))
        rec["action"] = parse_action(content)
        # Same rule as reasoning_actor_agent: a think that exhausted the budget
        # with no answer gets one thinking-off follow-up for the letter.
        if thinking and rec["action"] is None and not content:
            r2, e2, l2 = chat(base_url, prompt + "\n\nThe hidden reasoning produced no final "
                              "answer. Reasoning is off. Reply with only U, D, or S.",
                              False, FAST_MAX_TOKENS, job["seed"])
            rec["followup"] = True
            rec["latency_s"] += l2
            if r2:
                _, c2 = split_reply(r2["choices"][0]["message"])
                rec["action"] = parse_action(c2)
                rec["completion_tokens"] = (rec["completion_tokens"] or 0) + \
                    ((r2.get("usage") or {}).get("completion_tokens") or 0)
            rec["error"] = rec["error"] or e2
    else:
        rec.update(action=None, content=None, reasoning=None, completion_tokens=None,
                   reasoning_tokens=None)
    rec["fallback"] = rec["action"] is None
    rec["executed_action"] = rec["action"] or "S"
    return rec


def run_interrupt_job(job, snap, base_url):
    tok = tokenizer()
    prompt = snap["prompt_deliberate"]
    templated = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=True)
    ids = tok.encode(job["full_reasoning"], add_special_tokens=False)[: job["cut"]]
    raw = templated + "<think>\n" + tok.decode(ids) + FORCE_ANSWER
    payload = dict(model=MODEL, prompt=raw, max_tokens=4, temperature=TEMPERATURE,
                   top_p=TOP_P, seed=job["seed"])
    resp, err, latency = post(base_url, "/completions", payload)
    text = resp["choices"][0]["text"] if resp else None
    rec = {k: v for k, v in job.items() if k != "full_reasoning"}
    rec.update(error=err, latency_s=latency, content=text, action=parse_action(text))
    rec["fallback"] = rec["action"] is None
    rec["executed_action"] = rec["action"] or "S"
    return rec


def load_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def execute(jobs, snaps, out, fn, base_url, workers):
    done = {j["key"] for j in load_jsonl(out)}
    todo = [j for j in jobs if j["key"] not in done]
    print(f"{len(jobs)} jobs, {len(done)} already done, running {len(todo)}")
    t0, n = time.time(), 0
    with ThreadPoolExecutor(workers) as pool, open(out, "a") as f:
        futures = [pool.submit(fn, j, snaps[j["id"]], base_url) for j in todo]
        failure = None
        for fut in as_completed(futures):
            try:
                rec = fut.result()
            except Exception as exc:
                failure = failure or exc
                continue
            with _lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            n += 1
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
        if failure:
            raise failure


def worksheet_job(snapshot, variant, train, seed=7):
    variant = LEGACY_WORKSHEET_VARIANTS.get(variant, variant)
    if variant not in WORKSHEET_VARIANTS:
        raise ValueError(f"Unknown worksheet variant: {variant}")
    use_examples = variant.endswith("_examples")
    mode = variant.removesuffix("_examples")
    examples = None
    if use_examples:
        examples = pick_examples(row for row in train if row["id"] != snapshot["id"])
    prompt = build_worksheet_prompt(snapshot["observation"], mode, examples)
    digest = sha256(prompt.encode("utf-8")).hexdigest()
    return dict(key=f"{snapshot['id']}|{variant}|{seed}|{digest}", id=snapshot["id"],
                split=snapshot["split"], variant=variant, seed=seed,
                prompt=prompt, prompt_sha256=digest)


def worksheet_payload(prompt, variant, seed=7):
    mode = LEGACY_WORKSHEET_VARIANTS.get(variant, variant).removesuffix("_examples")
    thinking = mode in THINKING_VARIANTS
    cap = {"thinking_budget": THINKING_BUDGET, "thinking_unbudgeted": DELIB_MAX_TOKENS}
    return dict(model=MODEL, temperature=TEMPERATURE, top_p=TOP_P, seed=seed,
                messages=[dict(role="user", content=prompt)], max_tokens=cap.get(mode, WORKSHEET_MAX_TOKENS),
                chat_template_kwargs=dict(enable_thinking=thinking))


def generate_variant(prompt, variant, seed, send, *, tok=None, worksheet=True,
                     thinking_budget=THINKING_BUDGET, force_close=None):
    """Execute shared reasoning and answer generation with auditable token accounting.

    A caller can supply a budget and continuation instruction for another
    answer format. The worksheet and JSON defaults retain their existing flow.
    """
    mode = LEGACY_WORKSHEET_VARIANTS.get(variant, variant).removesuffix("_examples")
    thinking = mode in THINKING_VARIANTS
    budgeted = mode == "thinking_budget"
    limit = (thinking_budget if budgeted else DELIB_MAX_TOKENS) if thinking else WORKSHEET_MAX_TOKENS
    params = dict(model=MODEL, temperature=TEMPERATURE, top_p=TOP_P, seed=seed)
    requests = []

    def call(route, payload):
        response, error, latency = send(route, payload)
        requests.append(dict(route=route, response=response, error=error, latency_s=latency))
        return response or {}

    def chat_call(text, enable_thinking, max_tokens):
        return call("/chat/completions", dict(
            params, messages=[dict(role="user", content=text)], max_tokens=max_tokens,
            chat_template_kwargs=dict(enable_thinking=enable_thinking),
        ))

    def choice(result):
        return (result.get("choices") or [{}])[0]

    def usage(result):
        return result.get("usage") or {}

    def token_count(result, text):
        counted = usage(result).get("completion_tokens")
        return counted if counted is not None else (len(tok.encode(text, add_special_tokens=False)) if tok else None)

    payload = worksheet_payload(prompt, variant, seed)
    if budgeted and thinking_budget != THINKING_BUDGET:
        payload["max_tokens"] = limit
    first = call("/chat/completions", payload)
    initial = choice(first)
    message = initial.get("message") or {}
    raw_content = message.get("content")
    raw_reasoning = message.get("reasoning_content") or message.get("reasoning")
    generated_text = (raw_reasoning or "") + (raw_content or "")
    reasoning, content = split_reply(message)
    if thinking and not raw_reasoning and raw_content and raw_content.lstrip().startswith("<think>"):
        raw_reasoning, closed, _ = raw_content.lstrip().removeprefix("<think>").partition("</think>")
        raw_reasoning = raw_reasoning.removeprefix("\n")
        reasoning = raw_reasoning.strip()
        if not closed:
            content = ""
    initial_tokens = token_count(first, generated_text) if first else 0
    ledger = [initial_tokens]
    details = usage(first).get("completion_tokens_details") or {}
    reasoning_tokens = details.get("reasoning_tokens", None if thinking else 0)
    if thinking and reasoning_tokens is None:
        if not content:
            reasoning_tokens = initial_tokens
        elif tok is not None:
            reasoning_tokens = min(initial_tokens, len(tok.encode(reasoning, add_special_tokens=False)))
    cap_hit = budgeted and (initial.get("finish_reason") == "length" or (
        initial_tokens is not None and initial_tokens >= limit))
    forced_prompt = None
    worksheet_tokens = (initial_tokens - reasoning_tokens
                        if initial_tokens is not None and reasoning_tokens is not None else None)
    if cap_hit and not content and "</think>" not in (raw_content or ""):
        reasoning_tokens = initial_tokens
        if tok is None:
            raise ValueError("Budgeted generation requires a preloaded tokenizer")
        templated = tok.apply_chat_template([dict(role="user", content=prompt)], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True)
        opening = "" if templated.rstrip().endswith("<think>") else "<think>\n"
        forced_prompt = templated + opening + (raw_reasoning if raw_reasoning is not None else reasoning)
        forced_prompt += force_close if force_close is not None else (FORCE_WORKSHEET if worksheet else FORCE_JSON)
        forced = call("/completions", dict(params, prompt=forced_prompt, max_tokens=WORKSHEET_MAX_TOKENS))
        content = (choice(forced).get("text") or "").strip()
        worksheet_tokens = token_count(forced, content) if forced else 0
        ledger.append(worksheet_tokens)

    parsed = parse_worksheet(content) if worksheet else None
    answer_followup = thinking and not budgeted and not content and bool(first)
    retried = bool(first) and ((worksheet and not parsed["format_ok"]) or answer_followup)
    retry_prompt = None
    if retried:
        if worksheet:
            complaint = "Your answer was missing the Answer line. " if parsed["answer"] is None else ""
            error = " ".join(parsed["errors"])
            direction = f"{complaint}Parser error: {error} Reply with only the four-line worksheet block."
        else:
            direction = "The reasoning produced no final answer. Reply with only the requested JSON."
        retry_prompt = prompt + "\n\n" + direction
        retry = chat_call(retry_prompt, False, WORKSHEET_MAX_TOKENS)
        _, content = split_reply(choice(retry).get("message") or {})
        retry_tokens = token_count(retry, content) if retry else 0
        ledger.append(retry_tokens)
        worksheet_tokens = (worksheet_tokens + retry_tokens
                            if worksheet_tokens is not None and retry_tokens is not None else None)
        parsed = parse_worksheet(content) if worksheet else None

    total = sum(ledger) if None not in ledger else None
    errors = [record["error"] for record in requests if record["error"]]
    prompt_costs = [usage(record["response"] or {}).get("prompt_tokens") for record in requests]
    return dict(error="; ".join(errors) if errors else None,
                latency_s=sum(record["latency_s"] for record in requests), model=MODEL,
                enable_thinking=thinking, max_tokens=limit, temperature=TEMPERATURE, top_p=TOP_P,
                raw_content=raw_content, raw_reasoning=raw_reasoning, content=content, reasoning=reasoning,
                finish_reason=initial.get("finish_reason"), parse=parsed, cap_hit=cap_hit,
                prompt_tokens=sum(prompt_costs) if None not in prompt_costs else None,
                completion_tokens=total, reasoning_tokens=reasoning_tokens, thinking_tokens=reasoning_tokens,
                worksheet_tokens=worksheet_tokens, total_tokens=total, calls=len(requests),
                retried=retried, answer_followup=answer_followup, format_ok=parsed["format_ok"] if worksheet else None,
                category=("valid" if parsed["format_ok"] else "malformed") if worksheet else None,
                forced_prompt=forced_prompt, retry_prompt=retry_prompt, requests=requests)


def run_worksheet_job(job, _snap, base_url, *, runtime=None):
    def transport(route, payload):
        if route == "/chat/completions":
            return chat(base_url, payload["messages"][0]["content"],
                        payload["chat_template_kwargs"]["enable_thinking"], payload["max_tokens"], job["seed"])
        return post(base_url, route, payload)

    if runtime:
        return dict(job, **runtime.worksheet(job["prompt"], job["variant"], job["seed"],
                                             transport, _tokenizer))
    return dict(job, **generate_variant(job["prompt"], job["variant"], job["seed"],
                                       transport, tok=_tokenizer))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["pairs", "interrupts", "worksheet"])
    ap.add_argument("--snapshots", default="age_study/data/snapshots.jsonl")
    ap.add_argument("--calls", default="age_study/data/calls.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="pilot: first N snapshots only")
    ap.add_argument("--seed", type=int, default=473)
    ap.add_argument("--variant", choices=(*WORKSHEET_VARIANTS, *LEGACY_WORKSHEET_VARIANTS))
    ap.add_argument("--split", choices=("train", "val", "test"), default="test")
    args = ap.parse_args()
    if args.phase == "worksheet":
        if args.variant is None:
            ap.error("worksheet phase requires --variant")
        output = Path(args.out)
        reserved = {"calls.jsonl", "interrupts.jsonl"}
        if output.name.lower() in reserved or output.resolve().name.lower() in reserved:
            ap.error("worksheet output cannot use calls.jsonl or interrupts.jsonl")

    snaps = {s["id"]: s for s in load_jsonl(args.snapshots)}
    ids = list(snaps)[: args.limit] if args.limit else list(snaps)
    rng = random.Random(args.seed)
    if args.phase == "worksheet":
        train = [snap for snap in snaps.values() if snap["split"] == "train"]
        selected = [snap for snap in snaps.values() if snap["split"] == args.split]
        if args.limit is not None:
            selected = selected[:args.limit]
        if not selected:
            ap.error(f"no {args.split} snapshots selected")
        jobs = [worksheet_job(snap, args.variant, train) for snap in selected]
        rng.shuffle(jobs)
        if args.variant.startswith("thinking"):
            tokenizer()  # Preload before creating worksheet workers.
        worker = run_worksheet_job
        if args.run_dir:
            from functools import partial
            from dtf.runtime import RunRuntime
            worker = partial(worker, runtime=RunRuntime(args.run_dir, "worksheet"))
        execute(jobs, snaps, args.out, worker, args.base_url, args.workers)
    elif args.phase == "pairs":
        repeat_ids = set(rng.sample(ids, max(1, int(len(ids) * REPEAT_FRACTION))))
        jobs = []
        for sid in ids:
            for rep in ((0, 1) if sid in repeat_ids else (0,)):
                for mode in ("fast", "deliberate"):
                    jobs.append(dict(key=f"{sid}|{mode}|{rep}", id=sid, mode=mode, rep=rep,
                                     seed=1000 * rep + 7))
        rng.shuffle(jobs)          # randomize call order across modes
        execute(jobs, snaps, args.out, run_pair_job, args.base_url, args.workers)
    else:
        tokenizer()   # load once here: transformers' lazy import is not thread-safe
        calls = [c for c in load_jsonl(args.calls)
                 if c["mode"] == "deliberate" and c["rep"] == 0 and c.get("reasoning")
                 and c["id"] in set(ids)]
        jobs = []
        for c in calls:
            n = c.get("reasoning_tokens") or count_tokens(c["reasoning"])
            for cut in INTERRUPT_CUTS:
                if cut < n:   # a cut at or beyond the full trace = the deliberate answer
                    jobs.append(dict(key=f"{c['id']}|cut{cut}", id=c["id"], cut=cut,
                                     seed=7, full_reasoning=c["reasoning"]))
        rng.shuffle(jobs)
        execute(jobs, snaps, args.out, run_interrupt_job, args.base_url, args.workers)


if __name__ == "__main__":
    main()
