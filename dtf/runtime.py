"""Persist model responses and enforce the first-50-call stage gate.
Import RunRuntime; inputs are a run directory, stage and request payload.
Outputs are cached responses, status.txt, and a stage abort on excess errors.
"""
import json
from contextlib import closing
import os
import sqlite3
from hashlib import sha256
from pathlib import Path
from threading import Condition, Lock
from time import time

from age_study.collect_calls import generate_variant, worksheet_payload
from age_study.worksheet.parse import parse_worksheet


def cache_key(route, payload):
    raw = json.dumps([route, payload], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(raw.encode()).hexdigest()


class ResponseCache:
    def __init__(self, run_dir, *, read_only=False):
        self.path = Path(run_dir).resolve() / "responses.sqlite3"
        self.read_only = read_only
        self.lock = Lock()
        self.key_locks = {}
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, reply TEXT NOT NULL)")

    def _connect(self):
        return _sqlite_connect(self.path.as_uri() + "?mode=ro", uri=True) if self.read_only else _sqlite_connect(self.path)

    def get(self, route, payload):
        if not self.path.exists():
            return None
        with closing(self._connect()) as db:
            item = db.execute("SELECT reply FROM answers WHERE key = ?", (cache_key(route, payload),)).fetchone()
        return json.loads(item[0]) if item else None

    def remember(self, route, payload, produce, *, cacheable=lambda reply: reply is not None):
        key = cache_key(route, payload)
        with self.lock:
            key_lock = self.key_locks.setdefault(key, Lock())
        with key_lock:
            cached = self.get(route, payload)
            if cached is not None:
                return cached, True
            reply = produce()
            if cacheable(reply):
                with closing(self._connect()) as db, db:
                    db.execute("INSERT OR IGNORE INTO answers VALUES (?, ?)", (key, json.dumps(reply)))
            return reply, False


class StageAbort(RuntimeError):
    pass


class StageHealth:
    def __init__(self, run_dir, stage):
        self.status = Path(run_dir) / stage / "status.txt"
        self.status.parent.mkdir(parents=True, exist_ok=True)
        self.condition = Condition()
        self.path = self.status.with_name("health.json")
        self.state = (json.loads(self.path.read_text()) if self.path.exists() else
                      dict(stage=stage, calls_done=0, errors=0, malformed=0, started=time(),
                           first_errors=0, first_malformed=0, aborted=False))
        self.started = self.state["calls_done"]
        self._save()

    def _save(self):
        state = self.state
        for target, data in (
            (self.path, json.dumps(state) + "\n"),
            (self.status, f"stage={state['stage']} calls_done={state['calls_done']} errors={state['errors']} "
             f"malformed={state['malformed']} elapsed_seconds={time() - state['started']:.1f} "
             f"aborted={str(state['aborted']).lower()}\n"),
        ):
            temporary = target.with_suffix(".tmp")
            temporary.write_text(data)
            os.replace(temporary, target)

    def reserve(self):
        with self.condition:
            while self.started >= 50 > self.state["calls_done"]:
                self.condition.wait()
            if self.state["aborted"]:
                raise StageAbort(f"{self.state['stage']} failed the first-50-call health gate")
            self.started += 1
            return self.started

    def finish(self, index, error, malformed):
        with self.condition:
            state = self.state
            state["calls_done"] += 1
            state["errors"] += bool(error)
            state["malformed"] += bool(malformed)
            if index <= 50:
                state["first_errors"] += bool(error)
                state["first_malformed"] += bool(malformed)
            if state["calls_done"] == 50:
                state["aborted"] = state["first_errors"] > 2 or state["first_malformed"] > 25
            self.condition.notify_all()
            self._save()


def malformed_reply(route, payload, response, task):
    if not response or not response.get("choices"):
        return False
    choice = response["choices"][0]
    if route == "/completions":
        text = choice.get("text") or ""
    else:
        text = (choice.get("message") or {}).get("content") or ""
        if "</think>" in text:
            text = text.split("</think>", 1)[1]
        elif text.lstrip().startswith("<think>"):
            text = ""
        thinking = payload.get("chat_template_kwargs", {}).get("enable_thinking")
        if thinking and not text.strip() and choice.get("finish_reason") == "length":
            return False  # A capped reasoning prefix is a planned intermediate response.
    if task == "reading" and choice.get("finish_reason") == "length":
        return False  # ran out of room = wrong answer, not broken plumbing
    if task == "reading":
        try:
            return type(answer_obj(text)["answer"]) not in (int, bool)
        except (ValueError, TypeError, KeyError):
            return True
    return not parse_worksheet(text)["format_ok"]


class RunRuntime:
    def __init__(self, run_dir, stage=None):
        self.cache = ResponseCache(run_dir)
        self.health = StageHealth(run_dir, stage) if stage else None

    def send(self, route, payload, task, transport):
        def request():
            index = self.health.reserve() if self.health else None
            failed, malformed = True, False
            try:
                response, error, latency = transport(route, payload)
                failed = bool(error) or not response or not response.get("choices")
                malformed = not failed and malformed_reply(route, payload, response, task)
                return [response, error, latency]
            finally:
                if self.health:
                    self.health.finish(index, failed, malformed)

        result, hit = self.cache.remember(route, payload, request,
                                         cacheable=lambda value: bool(value[0]) and value[1] is None)
        return (*result, hit)

    def worksheet(self, prompt, variant, seed, transport, tok):
        initial = worksheet_payload(prompt, variant, seed)

        def generate():
            calls = tokens = 0

            def send(route, payload):
                nonlocal calls, tokens
                response, error, latency, hit = self.send(route, payload, "worksheet", transport)
                if route == "/completions" and response is not None and error is None:
                    self.cache.remember("worksheet-forced-v1", initial, lambda: True)
                if not hit:
                    calls += 1
                    tokens += ((response or {}).get("usage") or {}).get("completion_tokens") or 0
                return response, error, latency

            record = generate_variant(prompt, variant, seed, send, tok=tok)
            return dict(record, uncached_calls=calls, uncached_tokens=tokens)

        result, hit = self.cache.remember("worksheet-result-v1", initial, generate,
                                         cacheable=lambda record: record["error"] is None)
        return dict(result, uncached_calls=0, uncached_tokens=0) if hit else result


def answer_obj(text):
    """Find the last {"answer": ...} object, even inside a code block or after an explanation."""
    import re
    hits = re.findall(r'\{[^{}]*"answer"[^{}]*\}', text or "")
    return json.loads(hits[-1] if hits else text)


def _sqlite_connect(*args, **kwargs):
    """Many threads share the cache: wait for the lock instead of crashing."""
    import sqlite3 as _sq
    kwargs.setdefault("timeout", 120)
    conn = _sq.connect(*args, **kwargs)
    for pragma in ("PRAGMA journal_mode=WAL", "PRAGMA busy_timeout=120000"):
        try:
            conn.execute(pragma)
        except Exception:
            pass
    return conn
