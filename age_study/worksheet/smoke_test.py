# Check the worksheet collection and scoring path on training examples before spending an
# evaluation budget.
# Run python -m age_study.worksheet.smoke_test --fake --variant all --out-dir PATH. Writes
# per-variant JSONL, with a configured model endpoint needed for live mode.
# Tests: age_study/worksheet/tests/test_worksheet_experiment.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65, https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Smoke-test the worksheet collector on TRAIN boards.

Run python -m age_study.worksheet.smoke_test --variant all [--fake] [--n 5].
Inputs: snapshots JSONL and an OpenAI-compatible base URL or canned responses.
Outputs: per-board raw replies, parse and grade, and JSONL per variant.
"""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

from age_study.collect_calls import (
    THINKING_BUDGET, WORKSHEET_VARIANTS, run_worksheet_job, tokenizer, worksheet_job,
)
from age_study.worksheet.answer_key import true_worksheet
from age_study.worksheet.check_answer_key import SNAPSHOTS_PATH, load_snapshots
from age_study.worksheet.examples import render_worksheet
from age_study.worksheet.grade import grade_worksheet
from age_study.worksheet.summary import summarize


def _fake_server(boards):
    replies = []
    for index, snapshot in enumerate(boards):
        truth = true_worksheet(snapshot["observation"])
        lines = render_worksheet(truth).splitlines()
        if index == 0 and truth["U"]["cars"]:
            span = truth["U"]["cars"][0]["span_now"]
            lines[0] = lines[0].replace(str(span), str([span[0] - 1, span[1]]), 1)
        elif index == 1:
            label = truth["S"]["safety"]
            wrong = "SAFE" if label == "UNSAFE" else "UNSAFE"
            lines[1] = lines[1].removesuffix(label) + wrong
        elif index == 2:
            lines[3] = "Answer: " + ("S" if lines[3].endswith("U") else "U")
        elif index == 4:
            lines.pop()
        replies.append("\n".join(lines))
    board_index = 0

    class FakeTokenizer:
        def apply_chat_template(self, messages, **_kwargs):
            return f"<user>\n{messages[0]['content']}\n<assistant>\n"

        def encode(self, text, **_kwargs):
            return text.split()


    def post(_base_url, _path, payload):
        nonlocal board_index
        if _path == "/completions":
            text = replies[board_index]
            board_index += 1
            return {"choices": [{"text": text, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 300}}, None, 0.0
        prompt = payload["messages"][0]["content"]
        if "Parser error:" in prompt:
            return {"choices": [{"message": {"content": "Still malformed."}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 8}}, None, 0.0
        if payload["max_tokens"] == THINKING_BUDGET and board_index == 0:
            message = {"content": "", "reasoning_content": "The U lane contains a right-moving car."}
            return {"choices": [{"message": message, "finish_reason": "length"}],
                    "usage": {"completion_tokens": THINKING_BUDGET}}, None, 0.0
        message = {"content": replies[board_index]}
        board_index += 1
        thinking = payload["chat_template_kwargs"]["enable_thinking"]
        if thinking:
            message["reasoning_content"] = "Canned reasoning."
        return {"choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 300 + 2 * thinking,
                          "completion_tokens_details": {"reasoning_tokens": 2 * thinking}}}, None, 0.0

    return patch.multiple("age_study.collect_calls", post=post, _tokenizer=FakeTokenizer())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--variant", choices=(*WORKSHEET_VARIANTS, "all"), default="all")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--snapshots", type=Path, default=SNAPSHOTS_PATH)
    parser.add_argument("--out-dir", type=Path, default=Path("worksheet-smoke"))
    args = parser.parse_args(argv)
    train = [s for s in load_snapshots(args.snapshots) if s["split"] == "train"]
    if not 1 <= args.n <= len(train):
        parser.error("--n must be between 1 and the number of TRAIN snapshots")
    boards, examples = train[:args.n], train[args.n:]
    variants = WORKSHEET_VARIANTS if args.variant == "all" else (args.variant,)
    jobs = {variant: [worksheet_job(s, variant, examples) for s in boards]
            for variant in variants}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.fake and any(variant.startswith("thinking") for variant in variants):
        tokenizer()
    summaries = []
    for variant in variants:
        records = []
        server = _fake_server(boards) if args.fake else nullcontext()
        with server, (args.out_dir / f"{variant}.jsonl").open("a", encoding="utf-8") as output:
            for snap, job in zip(boards, jobs[variant]):
                record = run_worksheet_job(job, snap, args.base_url)
                parsed = record["parse"]
                grade = grade_worksheet(parsed, true_worksheet(snap["observation"]))
                records.append(record)
                print(f"{variant} {snap['id']}")
                print(record["raw_content"])
                print(f"Parse: {json.dumps(parsed)}")
                print(f"Grade: {json.dumps(grade)}")
                output.write(json.dumps(dict(record, grade=grade, fake=args.fake)) + "\n")
                output.flush()
        summary = summarize(records)
        n = summary["n"]
        parsed_count = sum(record["parse"]["answer"] is not None for record in records)
        format_count = n - summary["malformed"]
        cap = f", cap_hit={summary['cap_hit_pct']:.1f}%" if variant.startswith("thinking_budget") else ""
        summaries.append(
            f"{variant}: {parsed_count}/{n} parsed, {format_count}/{n} format_ok"
            f" | n={n}, parsed={summary['parsed_pct']:.1f}%, format_ok={summary['format_ok_pct']:.1f}%, "
            f"retried={summary['retried_pct']:.1f}%{cap}, malformed={summary['malformed']}, "
            f"median_total_tokens={summary['median_total_tokens']}, "
            f"max_total_tokens={summary['max_total_tokens']}, token_counts={summary['token_counts']}/{n}")
    print("\n".join(summaries))


if __name__ == "__main__":
    main()
