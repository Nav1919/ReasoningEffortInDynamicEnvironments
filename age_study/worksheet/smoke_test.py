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

from age_study.collect_calls import WORKSHEET_VARIANTS, run_worksheet_job, worksheet_job
from age_study.worksheet.answer_key import true_worksheet
from age_study.worksheet.check_answer_key import SNAPSHOTS_PATH, load_snapshots
from age_study.worksheet.examples import render_worksheet
from age_study.worksheet.grade import grade_worksheet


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
    fixtures = iter(replies)

    def post(_base_url, _path, payload):
        thinking = payload["chat_template_kwargs"]["enable_thinking"]
        message = {"content": next(fixtures)}
        if thinking:
            message["reasoning_content"] = "Canned reasoning."
        return {"choices": [{"message": message, "finish_reason": "stop"}]}, None, 0.0

    return patch("age_study.collect_calls.post", side_effect=post)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--variant", choices=(*WORKSHEET_VARIANTS, "all"), default="all")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--snapshots", type=Path, default=SNAPSHOTS_PATH)
    parser.add_argument("--out-dir", type=Path, default=SNAPSHOTS_PATH.parent / "smoke")
    args = parser.parse_args(argv)
    train = [s for s in load_snapshots(args.snapshots) if s["split"] == "train"]
    if not 1 <= args.n <= len(train):
        parser.error("--n must be between 1 and the number of TRAIN snapshots")
    boards, examples = train[:args.n], train[args.n:]
    variants = WORKSHEET_VARIANTS if args.variant == "all" else (args.variant,)
    jobs = {variant: [worksheet_job(s, variant, examples) for s in boards]
            for variant in variants}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for variant in variants:
        parsed_count = format_count = 0
        server = _fake_server(boards) if args.fake else nullcontext()
        with server, (args.out_dir / f"{variant}.jsonl").open("a", encoding="utf-8") as output:
            for snap, job in zip(boards, jobs[variant]):
                record = run_worksheet_job(job, snap, args.base_url)
                parsed = record["parse"]
                grade = grade_worksheet(parsed, true_worksheet(snap["observation"]))
                parsed_count += parsed["answer"] is not None
                format_count += parsed["format_ok"]
                print(f"{variant} {snap['id']}")
                print(record["raw_content"])
                print(f"Parse: {json.dumps(parsed)}")
                print(f"Grade: {json.dumps(grade)}")
                output.write(json.dumps(dict(record, grade=grade, fake=args.fake)) + "\n")
                output.flush()
        summaries.append(f"{variant}: {parsed_count}/{args.n} parsed, {format_count}/{args.n} format_ok")
    print("\n".join(summaries))


if __name__ == "__main__":
    main()
