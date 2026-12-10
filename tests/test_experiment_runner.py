# Validate decision_model_experiments/experiment_runner.py.
# Synthetic traces, stub agents, and selected real simulator runs check reveal timing,
#   context, log details, and episode termination.
# Run: python -m unittest discover -s tests -p test_experiment_runner.py -v
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/54,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/61

# Offline checks for the runner-owned reveal schedule, actor context,
# episode loop, and JSON log. They do not call Ollama and cannot be
# mistaken for episode performance.
import argparse
import copy
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from decision_model_experiments.actor_agent import ActorAgent
from decision_model_experiments.domain_knowledge import DomainKnowledgeAgent
from decision_model_experiments.generic_advisor_agent import GenericAdvisorAgent
from decision_model_experiments.experiment_runner import (
    ADVICE_LABEL,
    EXPERIMENT_MODES,
    FREEWAY_WINDOW_CELL,
    FREEWAY_WINDOW_COLS,
    FREEWAY_WINDOW_ROWS,
    OBSERVATION_FRESHNESS,
    OBSERVATION_LABEL,
    REVEALED_REASONING_LABEL,
    TOKENIZATION_METHOD,
    ExperimentRunner,
    build_actor_context,
    count_reasoning_tokens,
    create_actor,
    create_reasoning_writer,
    draw_freeway_surface,
    format_move_probabilities,
    join_reasoning_tokens,
    model_config_for,
    parse_args,
    reveal_prefix_lengths,
    revealed_reasoning_prefixes,
    tokenize_reasoning,
    unused_reasoning_from_trace,
)
from decision_model_experiments.models import GenerationResult, ModelClient, ModelConfig
from decision_model_experiments.reasoning_actor_agent import (
    DIRECT_ACTOR_MAX_TOKENS,
    EVALUATION_ACTOR_MAX_TOKENS,
    REASONING_ACTOR_MAX_TOKENS,
    REASONING_ACTOR_NUM_CTX,
    REASONING_ACTOR_TIMEOUT_SECONDS,
    ReasoningActorAgent,
)


TEN_TOKEN_TRACE = "t1 t2 t3 t4 t5 t6 t7 t8 t9 t10"
REVEALED_PREFIX = "UNIQUE_REASONING_PREFIX cars approaching"
FROZEN_OBSERVATION = {
    "state_string": "FROZEN_BOARD",
    "game_turn": 0,
    "state": {"player_states": 0, "car_states": []},
}
LIVE_OBSERVATION = {
    "state_string": "LIVE_BOARD",
    "game_turn": 2,
    "state": {"player_states": 3, "car_states": [[1, 12, "right", 6, 4]]},
}


class MoveProbabilityPrintTests(unittest.TestCase):
    def test_turn_line_lists_each_action_probability(self):
        result = GenerationResult(
            prompt="state",
            max_tokens=0,
            think=False,
            payload={},
            response={
                "answers": {
                    "action": {
                        "type": "choice",
                        "choice": "U",
                        "probabilities": {"U": 0.4028, "D": 0.2712, "S": 0.326},
                    },
                },
            },
            error=None,
            content="U",
            thinking="",
            done_reason="stop",
            output_tokens=0,
            input_tokens=10,
            latency_seconds=0.1,
        )
        self.assertEqual(
            format_move_probabilities(result),
            "U=0.403 D=0.271 S=0.326",
        )
        self.assertEqual(format_move_probabilities(None), "probabilities unavailable")


class TokenizationMethodTests(unittest.TestCase):
    def test_method_is_the_named_whitespace_approximation(self):
        # Model tokenization is unavailable offline. The method name is what
        # later episode logs must record; do not switch it silently.
        self.assertEqual(TOKENIZATION_METHOD, "whitespace")
        self.assertEqual(tokenize_reasoning(TEN_TOKEN_TRACE), TEN_TOKEN_TRACE.split())
        self.assertEqual(count_reasoning_tokens(TEN_TOKEN_TRACE), 10)
        self.assertEqual(count_reasoning_tokens(""), 0)
        self.assertEqual(count_reasoning_tokens("   "), 0)
        self.assertEqual(
            join_reasoning_tokens(["t1", "t2", "t3"]),
            "t1 t2 t3",
        )

    def test_unknown_method_is_rejected(self):
        with self.assertRaises(ValueError) as raised:
            tokenize_reasoning(TEN_TOKEN_TRACE, method="characters")
        self.assertIn("whitespace", str(raised.exception))


class RevealScheduleTests(unittest.TestCase):
    def test_ten_tokens_pressure_three_makes_four_prefixes(self):
        lengths = reveal_prefix_lengths(10, 3)
        prefixes = revealed_reasoning_prefixes(TEN_TOKEN_TRACE, 3)
        self.assertEqual(lengths, [3, 6, 9, 10])
        self.assertEqual(len(prefixes), 4)
        self.assertEqual(
            [count_reasoning_tokens(prefix) for prefix in prefixes],
            [3, 6, 9, 10],
        )
        self.assertEqual(prefixes[0], "t1 t2 t3")
        self.assertEqual(prefixes[1], "t1 t2 t3 t4 t5 t6")
        self.assertEqual(prefixes[2], "t1 t2 t3 t4 t5 t6 t7 t8 t9")
        self.assertEqual(prefixes[3], TEN_TOKEN_TRACE)

    def test_empty_trace_does_not_invent_steps(self):
        self.assertEqual(reveal_prefix_lengths(0, 3), [])
        self.assertEqual(revealed_reasoning_prefixes("", 3), [])
        self.assertEqual(revealed_reasoning_prefixes("   ", 3), [])

    def test_short_trace_uses_actual_token_count(self):
        # Observer budget x=10 would overstate the schedule. Five actual
        # tokens at pressure 3 is two prefixes, not four.
        short_trace = "a b c d e"
        self.assertEqual(count_reasoning_tokens(short_trace), 5)
        self.assertEqual(reveal_prefix_lengths(5, 3), [3, 5])
        self.assertEqual(
            revealed_reasoning_prefixes(short_trace, 3),
            ["a b c", "a b c d e"],
        )

    def test_pressure_larger_than_trace_is_one_full_prefix(self):
        self.assertEqual(reveal_prefix_lengths(2, 3), [2])
        self.assertEqual(revealed_reasoning_prefixes("a b", 3), ["a b"])

    def test_exact_multiple_has_no_partial_final_chunk(self):
        self.assertEqual(reveal_prefix_lengths(9, 3), [3, 6, 9])

    def test_invalid_time_pressure_is_rejected(self):
        with self.assertRaises(ValueError):
            reveal_prefix_lengths(10, 0)
        with self.assertRaises(ValueError):
            revealed_reasoning_prefixes(TEN_TOKEN_TRACE, -1)

    def test_helpers_do_not_take_context_mode_or_x(self):
        # x is the observer generation budget. The schedule uses actual
        # token count. context_mode belongs to build_actor_context.
        for function in (
            tokenize_reasoning,
            count_reasoning_tokens,
            reveal_prefix_lengths,
            revealed_reasoning_prefixes,
        ):
            parameters = inspect.signature(function).parameters
            self.assertNotIn("context_mode", parameters)
            self.assertNotIn("x", parameters)
            self.assertNotIn("observer_tokens", parameters)


class ActorContextBuilderTests(unittest.TestCase):
    def test_freshness_policy_is_live(self):
        self.assertEqual(OBSERVATION_FRESHNESS, "live")
        self.assertEqual(
            EXPERIMENT_MODES,
            ("state", "advisor", "observer", "generic", "domain", "reasoning"),
        )

    def test_state_mode_is_live_state_only(self):
        # Even a non-empty revealed prefix must stay out of this mode.
        context = build_actor_context(
            "state", REVEALED_PREFIX, LIVE_OBSERVATION,
        )
        self.assertIn(OBSERVATION_LABEL, context)
        self.assertIn("LIVE_BOARD", context)
        self.assertIn('"player_states": 3', context)
        self.assertNotIn(REVEALED_REASONING_LABEL, context)
        self.assertNotIn(ADVICE_LABEL, context)
        self.assertNotIn(REVEALED_PREFIX, context)
        self.assertNotIn("FROZEN_BOARD", context)

    def test_reasoning_without_a_prefix_is_live_state_only(self):
        context = build_actor_context("reasoning", "", LIVE_OBSERVATION)
        self.assertIn(OBSERVATION_LABEL, context)
        self.assertIn("LIVE_BOARD", context)
        self.assertNotIn(REVEALED_REASONING_LABEL, context)
        self.assertNotIn(ADVICE_LABEL, context)
        self.assertNotIn(REVEALED_PREFIX, context)

    def test_reasoning_prefix_is_included_for_a_guided_chunk(self):
        context = build_actor_context(
            "reasoning", REVEALED_PREFIX, LIVE_OBSERVATION,
        )
        self.assertIn(REVEALED_REASONING_LABEL, context)
        self.assertIn(REVEALED_PREFIX, context)
        self.assertIn("LIVE_BOARD", context)
        self.assertLess(context.index(REVEALED_PREFIX), context.index("LIVE_BOARD"))

    def test_observer_mode_uses_revealed_trace_and_live_observation(self):
        context = build_actor_context("observer", REVEALED_PREFIX, LIVE_OBSERVATION)
        self.assertIn(REVEALED_REASONING_LABEL, context)
        self.assertIn(REVEALED_PREFIX, context)
        self.assertIn(OBSERVATION_LABEL, context)
        self.assertIn("LIVE_BOARD", context)
        self.assertIn('"player_states": 3', context)
        self.assertNotIn("FROZEN_BOARD", context)
        self.assertNotIn(ADVICE_LABEL, context)
        self.assertLess(
            context.index(REVEALED_PREFIX),
            context.index("LIVE_BOARD"),
        )

    def test_advisor_generic_and_domain_use_advice_plus_live_observation(self):
        for experiment in ("advisor", "generic", "domain"):
            context = build_actor_context(experiment, REVEALED_PREFIX, LIVE_OBSERVATION)
            self.assertIn(ADVICE_LABEL, context)
            self.assertIn(REVEALED_PREFIX, context)
            self.assertIn(OBSERVATION_LABEL, context)
            self.assertIn("LIVE_BOARD", context)
            self.assertNotIn(REVEALED_REASONING_LABEL, context)
            self.assertLess(
                context.index(REVEALED_PREFIX),
                context.index("LIVE_BOARD"),
            )

    def test_observer_does_not_substitute_the_frozen_snapshot(self):
        frozen_context = build_actor_context(
            "observer", REVEALED_PREFIX, FROZEN_OBSERVATION,
        )
        live_context = build_actor_context(
            "observer", REVEALED_PREFIX, LIVE_OBSERVATION,
        )
        self.assertIn("FROZEN_BOARD", frozen_context)
        self.assertNotIn("LIVE_BOARD", frozen_context)
        self.assertIn("LIVE_BOARD", live_context)
        self.assertNotIn("FROZEN_BOARD", live_context)

    def test_structured_board_drops_the_text_drawing_only(self):
        saved = copy.deepcopy(LIVE_OBSERVATION)
        full = build_actor_context(
            "state", "", LIVE_OBSERVATION, board="full",
        )
        structured = build_actor_context(
            "state", "", LIVE_OBSERVATION, board="structured",
        )
        self.assertIn("LIVE_BOARD", full)
        self.assertNotIn("LIVE_BOARD", structured)
        self.assertIn('"player_states": 3', structured)
        self.assertEqual(LIVE_OBSERVATION, saved)

    def test_unknown_experiment_is_rejected(self):
        with self.assertRaises(ValueError) as raised:
            build_actor_context("observer_snapshot", REVEALED_PREFIX, LIVE_OBSERVATION)
        self.assertIn("experiment", str(raised.exception))


def _args(log_path, **overrides):
    values = dict(
        experiment="state",
        time_pressure=3,
        observer_tokens=10,
        seed=0,
        model="qwen3:4b-q4_K_M",
        model_seed=0,
        thinking="on",
        board="full",
        render=False,
        log_path=log_path,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def _generation(content, latency=0.05, error=None):
    return GenerationResult(
        prompt="stub",
        max_tokens=10,
        think=True,
        payload={"model": "stub"},
        response=None if error else {
            "message": {"content": content},
            "done_reason": "stop",
        },
        error=error,
        content=content,
        thinking="",
        done_reason=None if error else "stop",
        output_tokens=len(str(content).split()),
        input_tokens=4,
        latency_seconds=latency,
    )


class RaisingObserver:
    def think(self, observation):
        raise AssertionError("observer.think must not be called in observation mode")


class StubObserver:
    def __init__(self, traces):
        self.traces = list(traces)
        self.calls = []
        self.last_result = None

    def think(self, observation):
        self.calls.append(copy.deepcopy(observation))
        text = self.traces.pop(0) if self.traces else ""
        self.last_result = _generation(text)
        return text


class StubAdvisor:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []
        self.last_result = None

    def advise(self, observation):
        self.calls.append(copy.deepcopy(observation))
        text = self.answers.pop(0) if self.answers else ""
        result = _generation(text)
        # The hidden trace is logged on last_result and must not reach the actor.
        self.last_result = GenerationResult(
            prompt=result.prompt,
            max_tokens=result.max_tokens,
            think=True,
            payload=result.payload,
            response=result.response,
            error=result.error,
            content=text,
            thinking="HIDDEN_REASONING_TRACE",
            done_reason=result.done_reason,
            output_tokens=result.output_tokens,
            input_tokens=result.input_tokens,
            latency_seconds=result.latency_seconds,
        )
        return text


class RecordingActor:
    def __init__(self, action="S", source="actor"):
        self.action = action
        self.calls = []
        self.last_result = None
        self.last_action_source = source

    def act(self, context, current_y=None, goal_y=None):
        self.calls.append(context)
        return self.action


class FakeEnv:
    def __init__(self, observations, done_after, collisions=(), events=None):
        self._observations = [copy.deepcopy(item) for item in observations]
        self.done_after = done_after
        self.collisions_on = set(collisions)
        self.events = events if events is not None else []
        self.game_turn = 0
        self.reward = 100.0
        self.actions = []
        self.summary_calls = 0

    def reset(self):
        self.events.append("reset")
        self.game_turn = 0
        self.reward = 100.0
        return copy.deepcopy(self._observations[0]), False

    def step(self, action):
        self.actions.append(action)
        self.game_turn += 1
        self.reward -= 1
        done = self.game_turn >= self.done_after
        collided = self.game_turn in self.collisions_on
        if done:
            observation = {}
        else:
            index = min(self.game_turn, len(self._observations) - 1)
            observation = copy.deepcopy(self._observations[index])
        return observation, done, float(self.reward), collided

    def summary(self):
        self.summary_calls += 1


EXPECTED_SETTINGS_KEYS = {
    "model", "decision_model", "seed", "model_seed", "observer_tokens", "time_pressure",
    "guidance", "token_guidance",
    "experiment", "context_mode", "observation_freshness", "tokenization_method",
    "observer_tokens_unused", "time_pressure_unused", "thinking",
    "thinking_unused", "board", "fallback_action", "actor_thinking",
    "actor_evaluates_actions",
    "render", "log_path",
}
EXPECTED_STEP_KEYS = {
    "turn", "revealed_token_count", "context_mode", "context", "action",
    "source", "score", "collision", "done", "actor_attempts",
}
EXPECTED_SUMMARY_KEYS = {
    "turns", "collisions", "final_score", "success",
    "unused_reasoning_tokens", "observer_call_count",
}


class ParseArgsTests(unittest.TestCase):
    def test_refuses_an_existing_log_path(self):
        with tempfile.NamedTemporaryFile() as existing:
            with self.assertRaises(SystemExit):
                parse_args([
                    "--state",
                    "--log-path", existing.name,
                ])

    def test_requires_one_experiment(self):
        with self.assertRaises(SystemExit):
            parse_args([])

    def test_experiment_flags_are_mutually_exclusive(self):
        with self.assertRaises(SystemExit):
            parse_args(["--state", "--advisor"])
        with self.assertRaises(SystemExit):
            parse_args(["--generic", "--domain"])

    def test_domain_flag_selects_the_knowledge_work_mode(self):
        args = parse_args(["--domain", "--no-render", "--time-pressure", "8"])
        self.assertEqual(args.experiment, "domain")
        self.assertEqual(args.time_pressure, 8)

    def test_observer_tokens_short_flag_and_thinking_default(self):
        args = parse_args([
            "--observer", "-x", "10", "--time-pressure", "3",
        ])
        self.assertEqual(args.experiment, "observer")
        self.assertEqual(args.observer_tokens, 10)
        self.assertEqual(args.time_pressure, 3)
        self.assertEqual(args.thinking, "on")
        self.assertEqual(args.model, "qwen3:8b")
        self.assertEqual(args.decision_model, "d1")
        self.assertTrue(args.render)

    def test_advisor_can_turn_reasoning_off(self):
        args = parse_args(["--advisor", "--thinking", "off", "--no-render"])
        self.assertEqual(args.experiment, "advisor")
        self.assertEqual(args.thinking, "off")

    def test_no_render_disables_the_pygame_window(self):
        args = parse_args(["--state", "--no-render"])
        self.assertFalse(args.render)

    def test_reasoning_flag_selects_the_qwen_actor_budget(self):
        args = parse_args(["--reasoning", "--no-render"])
        self.assertEqual(args.experiment, "reasoning")
        self.assertEqual(args.reasoning_tokens, REASONING_ACTOR_MAX_TOKENS)
        self.assertEqual(args.thinking, "on")
        self.assertEqual(args.model, "qwen3:8b")
        with self.assertRaises(SystemExit):
            parse_args(["--reasoning", "--state"])
        with self.assertRaises(SystemExit):
            parse_args(["--reasoning", "--reasoning-tokens", "0", "--no-render"])

    def test_reasoning_actor_uses_the_wide_context_and_timeout(self):
        args = parse_args(["--reasoning", "--thinking", "off", "--no-render"])
        config = model_config_for(args)
        actor = create_actor(ModelClient(config, post_json_fn=lambda endpoint, payload: {}), args)
        self.assertIsInstance(actor, ReasoningActorAgent)
        self.assertEqual(args.model, "qwen3:8b")
        self.assertEqual(args.reasoning_tokens, EVALUATION_ACTOR_MAX_TOKENS)
        self.assertEqual(actor.max_tokens, EVALUATION_ACTOR_MAX_TOKENS)
        self.assertFalse(actor.thinking)
        self.assertTrue(actor.evaluate_actions)
        self.assertEqual(config.num_ctx, REASONING_ACTOR_NUM_CTX)
        self.assertEqual(config.timeout_seconds, REASONING_ACTOR_TIMEOUT_SECONDS)
        explicit = parse_args([
            "--reasoning", "--thinking", "off", "--reasoning-tokens", "64", "--no-render",
        ])
        explicit_actor = create_actor(
            ModelClient(model_config_for(explicit), post_json_fn=lambda endpoint, payload: {}),
            explicit,
        )
        self.assertEqual(explicit_actor.max_tokens, 64)
        self.assertTrue(explicit_actor.evaluate_actions)
        state_args = parse_args(["--state", "--no-render"])
        state_config = model_config_for(state_args)
        self.assertIsInstance(create_actor(ModelClient(state_config), state_args), ActorAgent)
        self.assertEqual(state_config.num_ctx, 4096)
        self.assertEqual(state_config.timeout_seconds, 180)
        self.assertEqual(state_args.reasoning_tokens, REASONING_ACTOR_MAX_TOKENS)

    def test_observer_can_use_qwen_as_the_actor(self):
        args = parse_args([
            "--observer", "--qwen-actor", "--time-pressure", "8",
            "--observer-tokens", "32", "--no-render",
        ])
        self.assertEqual(args.experiment, "observer")
        self.assertTrue(args.qwen_actor)
        self.assertEqual(args.time_pressure, 8)
        self.assertEqual(args.thinking, "on")
        self.assertEqual(args.model, "qwen3:8b")
        actor = create_actor(
            ModelClient(model_config_for(args), post_json_fn=lambda endpoint, payload: {}),
            args,
        )
        self.assertIsInstance(actor, ReasoningActorAgent)
        self.assertFalse(actor.thinking)
        self.assertFalse(actor.evaluate_actions)
        self.assertEqual(actor.max_tokens, DIRECT_ACTOR_MAX_TOKENS)
        with self.assertRaises(SystemExit):
            parse_args(["--state", "--qwen-actor", "--no-render"])
        with self.assertRaises(SystemExit):
            parse_args(["--reasoning", "--qwen-actor", "--no-render"])

    def test_guidance_writes_one_trace_and_chooses_letters_without_thinking(self):
        args = parse_args([
            "--reasoning", "--guidance", "--time-pressure", "32", "--no-render",
        ])
        self.assertTrue(args.guidance)
        self.assertEqual(args.time_pressure, 32)
        self.assertEqual(args.thinking, "on")
        self.assertEqual(args.reasoning_tokens, REASONING_ACTOR_MAX_TOKENS)
        client = ModelClient(model_config_for(args), post_json_fn=lambda endpoint, payload: {})
        writer = create_reasoning_writer(client, args)
        actor = create_actor(client, args)
        self.assertIsInstance(writer, ReasoningActorAgent)
        self.assertTrue(writer.thinking)
        self.assertEqual(writer.token_guidance, 32)
        self.assertEqual(writer.max_tokens, REASONING_ACTOR_MAX_TOKENS)
        self.assertIsInstance(actor, ReasoningActorAgent)
        self.assertFalse(actor.thinking)
        self.assertFalse(actor.evaluate_actions)
        self.assertIsNone(actor.token_guidance)
        self.assertEqual(actor.max_tokens, DIRECT_ACTOR_MAX_TOKENS)
        plain = parse_args(["--reasoning", "--no-render"])
        self.assertFalse(plain.guidance)
        self.assertIsNone(create_reasoning_writer(
            ModelClient(model_config_for(plain), post_json_fn=lambda endpoint, payload: {}),
            plain,
        ))
        plain_actor = create_actor(
            ModelClient(model_config_for(plain), post_json_fn=lambda endpoint, payload: {}),
            plain,
        )
        self.assertTrue(plain_actor.thinking)
        self.assertFalse(plain_actor.evaluate_actions)
        self.assertIsNone(plain_actor.token_guidance)
        with self.assertRaises(SystemExit):
            parse_args(["--state", "--guidance", "--no-render"])
        with self.assertRaises(SystemExit):
            parse_args([
                "--reasoning", "--guidance", "--thinking", "off", "--no-render",
            ])
        with self.assertRaises(SystemExit):
            parse_args([
                "--reasoning", "--guidance", "--time-pressure", "64",
                "--reasoning-tokens", "32", "--no-render",
            ])


class ExperimentRunnerLoopTests(unittest.TestCase):
    def _run(self, observer, actor, env, advisor=None, **overrides):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        log_path = Path(directory) / "episode.json"
        events = env.events
        args = _args(str(log_path), **overrides)

        def fake_post(endpoint, payload):
            events.append(endpoint)
            if endpoint == "show":
                return {"model": "stub-qwen", "details": {}}
            return {"message": {"content": "S"}, "done_reason": "stop"}

        def fake_open_window(title="Freeway"):
            events.append(("window", title))
            return None

        runner = ExperimentRunner(observer, actor, args, advisor=advisor)
        with patch(
            "decision_model_experiments.experiment_runner.post_json",
            fake_post,
        ), patch(
            "decision_model_experiments.experiment_runner._make_freeway",
            return_value=(env, 1000, None),
        ) as make_freeway, patch(
            "decision_model_experiments.experiment_runner._open_freeway_window",
            fake_open_window,
        ):
            episode = runner.run()
            make_freeway.assert_called_with(args.seed)
        saved = json.loads(log_path.read_text())
        return episode, saved, events, log_path

    def test_constructor_does_not_take_an_injected_environment(self):
        parameters = list(inspect.signature(ExperimentRunner.__init__).parameters)
        self.assertEqual(parameters, ["self", "observer", "actor", "args", "advisor"])

    def test_observation_shows_the_board_before_loading_the_actor(self):
        # The window opens before System One loads. Observation does not
        # warm the unused observer chat model.
        events = []
        env = FakeEnv([LIVE_OBSERVATION], done_after=1, events=events)
        _, saved, _, _ = self._run(
            RaisingObserver(), RecordingActor(), env, experiment="state",
        )
        self.assertEqual(events[:3], ["show", "reset", "systemone"])
        self.assertNotIn("chat", events)
        self.assertTrue(saved["warmup"]["skipped_observer"])

    def test_reasoning_mode_loads_qwen_and_acts_once_per_state(self):
        events = []
        env = FakeEnv(
            [FROZEN_OBSERVATION, LIVE_OBSERVATION],
            done_after=2,
            events=events,
        )
        actor = RecordingActor("U")
        _, saved, _, _ = self._run(
            RaisingObserver(), actor, env,
            experiment="reasoning", reasoning_tokens=8192, thinking="on",
        )
        self.assertEqual(events[:3], ["show", "reset", "chat"])
        self.assertNotIn("systemone", events)
        self.assertEqual(len(actor.calls), 2)
        self.assertNotIn(REVEALED_PREFIX, actor.calls[0])
        self.assertIn("FROZEN_BOARD", actor.calls[0])
        self.assertIn("LIVE_BOARD", actor.calls[1])
        self.assertEqual(saved["observer_cycles"], [])
        self.assertEqual(saved["settings"]["experiment"], "reasoning")
        self.assertEqual(saved["settings"]["context_mode"], "reasoning")
        self.assertTrue(saved["settings"]["actor_thinking"])
        self.assertFalse(saved["settings"]["actor_evaluates_actions"])
        self.assertEqual(saved["settings"]["actor_model"], saved["settings"]["model"])
        self.assertEqual(saved["settings"]["reasoning_tokens"], 8192)
        self.assertFalse(saved["settings"]["reasoning_tokens_unused"])
        self.assertTrue(saved["settings"]["time_pressure_unused"])
        self.assertFalse(saved["settings"]["guidance"])
        self.assertIsNone(saved["settings"]["token_guidance"])
        self.assertTrue(saved["settings"]["observer_tokens_unused"])
        self.assertFalse(saved["settings"]["thinking_unused"])
        self.assertTrue(saved["warmup"]["decision_model"]["skipped"])
        self.assertEqual(saved["settings"]["actor_num_ctx"], REASONING_ACTOR_NUM_CTX)
        self.assertEqual(
            saved["settings"]["actor_timeout_seconds"],
            REASONING_ACTOR_TIMEOUT_SECONDS,
        )
        self.assertEqual([step["action"] for step in saved["steps"]], ["U", "U"])
        self.assertEqual([step["context_mode"] for step in saved["steps"]], ["reasoning", "reasoning"])
        self.assertEqual([step["actor_attempts"] for step in saved["steps"]], [[], []])

    def test_evaluation_retries_are_stored_on_the_step(self):
        def chat(content):
            return {
                "message": {"content": content, "thinking": ""},
                "done_reason": "stop",
                "eval_count": 4,
                "prompt_eval_count": 6,
            }

        replies = iter([
            chat("U: clear no\nD: clear no\nS: clear yes"),
            chat("U: clear yes\n**ACTION: U**"),
        ])

        def fake_post(endpoint, payload):
            return next(replies)

        client = ModelClient(ModelConfig(), post_json_fn=fake_post)
        actor = ReasoningActorAgent(
            client, thinking=False, evaluate_actions=True, max_tokens=256,
        )
        env = FakeEnv([FROZEN_OBSERVATION], done_after=1)
        _, saved, _, _ = self._run(
            RaisingObserver(), actor, env,
            experiment="reasoning", thinking="off", reasoning_tokens=256,
        )
        step = saved["steps"][0]
        self.assertEqual(step["action"], "U")
        self.assertEqual(step["source"], "actor")
        self.assertEqual(len(step["actor_attempts"]), 2)
        self.assertEqual(step["actor_attempts"][0]["attempt"], 1)
        self.assertIsNone(step["actor_attempts"][0]["parsed_action"])
        self.assertIn("clear yes", step["actor_attempts"][0]["result"]["content"])
        self.assertEqual(step["actor_attempts"][1]["attempt"], 2)
        self.assertEqual(step["actor_attempts"][1]["parsed_action"], "U")
        self.assertIn("**ACTION: U**", step["actor_attempts"][1]["result"]["content"])
        self.assertEqual(step["actor_result"]["content"], step["actor_attempts"][1]["result"]["content"])

    def test_guidance_reveals_one_trace_in_time_pressure_chunks(self):
        observer = StubObserver([TEN_TOKEN_TRACE])
        actor = RecordingActor("U")
        env = FakeEnv(
            [FROZEN_OBSERVATION, LIVE_OBSERVATION],
            done_after=2,
        )
        _, saved, _, _ = self._run(
            observer, actor, env,
            experiment="reasoning", guidance=True, time_pressure=3,
            reasoning_tokens=8192, thinking="on",
        )
        self.assertEqual(len(observer.calls), 1)
        self.assertEqual(len(actor.calls), 2)
        self.assertEqual(
            [step["revealed_token_count"] for step in saved["steps"]],
            [3, 6],
        )
        self.assertIn("t1 t2 t3", actor.calls[0])
        self.assertNotIn("t4", actor.calls[0])
        self.assertIn("t1 t2 t3 t4 t5 t6", actor.calls[1])
        self.assertIn("FROZEN_BOARD", actor.calls[0])
        self.assertIn("LIVE_BOARD", actor.calls[1])
        self.assertTrue(saved["settings"]["guidance"])
        self.assertEqual(saved["settings"]["token_guidance"], 3)
        self.assertFalse(saved["settings"]["time_pressure_unused"])
        self.assertFalse(saved["settings"]["actor_thinking"])
        self.assertEqual(saved["summary"]["observer_call_count"], 1)

    def test_qwen_actor_sees_the_revealed_reasoning_prefix(self):
        events = []
        env = FakeEnv([LIVE_OBSERVATION], done_after=1, events=events)
        actor = RecordingActor("U")
        _, saved, _, _ = self._run(
            StubObserver([TEN_TOKEN_TRACE]), actor, env,
            experiment="observer", qwen_actor=True, time_pressure=3, observer_tokens=10,
        )
        self.assertIn("chat", events)
        self.assertNotIn("systemone", events)
        self.assertEqual(len(actor.calls), 1)
        self.assertIn(REVEALED_REASONING_LABEL, actor.calls[0])
        self.assertIn("t1 t2 t3", actor.calls[0])
        self.assertNotIn("t4", actor.calls[0])
        self.assertIn("LIVE_BOARD", actor.calls[0])
        self.assertTrue(saved["settings"]["qwen_actor"])
        self.assertFalse(saved["settings"]["actor_thinking"])
        self.assertFalse(saved["settings"]["time_pressure_unused"])
        self.assertEqual(saved["settings"]["actor_model"], saved["settings"]["model"])
        self.assertEqual(saved["steps"][0]["revealed_token_count"], 3)
        self.assertTrue(saved["warmup"]["decision_model"]["skipped"])

    def test_reasoning_warms_the_observer_after_the_board_is_ready(self):
        events = []
        env = FakeEnv([LIVE_OBSERVATION], done_after=1, events=events)
        self._run(
            StubObserver(["a b c"]), RecordingActor(), env, experiment="observer",
        )
        self.assertEqual(events[:4], ["show", "reset", "chat", "systemone"])

    def test_render_true_opens_our_window_not_upstream_sprites(self):
        env = FakeEnv([LIVE_OBSERVATION], done_after=1)
        _, saved, events, _ = self._run(
            RaisingObserver(), RecordingActor(), env,
            experiment="state", render=True,
        )
        self.assertTrue(saved["settings"]["render"])
        self.assertIn(("window", "Freeway | state"), events)

    def test_render_false_does_not_open_a_window(self):
        env = FakeEnv([LIVE_OBSERVATION], done_after=1)
        _, saved, events, _ = self._run(
            RaisingObserver(), RecordingActor(), env,
            experiment="state", render=False,
        )
        self.assertFalse(saved["settings"]["render"])
        self.assertFalse(any(item[0] == "window" for item in events if isinstance(item, tuple)))

    def test_observation_never_calls_think_and_acts_once_per_state(self):
        observer = RaisingObserver()
        actor = RecordingActor("S")
        env = FakeEnv(
            [FROZEN_OBSERVATION, LIVE_OBSERVATION],
            done_after=3,
        )
        episode, saved, _, _ = self._run(
            observer, actor, env, experiment="state",
            observer_tokens=10, time_pressure=3,
        )
        self.assertEqual(env.actions, ["S", "S", "S"])
        self.assertEqual(len(actor.calls), 3)
        self.assertEqual(len(episode["steps"]), 3)
        self.assertEqual(episode["observer_cycles"], [])
        self.assertEqual(saved["summary"]["observer_call_count"], 0)
        self.assertTrue(saved["settings"]["observer_tokens_unused"])
        self.assertTrue(saved["settings"]["time_pressure_unused"])
        for step, context in zip(saved["steps"], actor.calls):
            self.assertEqual(step["revealed_token_count"], 0)
            self.assertEqual(step["context_mode"], "state")
            self.assertEqual(step["context_mode"], saved["settings"]["experiment"])
            self.assertEqual(step["source"], "actor")
            self.assertIn(OBSERVATION_LABEL, context)
            self.assertNotIn(REVEALED_REASONING_LABEL, context)
            self.assertNotIn(REVEALED_PREFIX, context)
        self.assertIn("FROZEN_BOARD", actor.calls[0])
        self.assertIn("LIVE_BOARD", actor.calls[1])
        self.assertEqual(env.summary_calls, 1)

    def test_inner_loop_uses_actual_token_count_not_x(self):
        # x=10 would be four prefixes at pressure 3. Five actual tokens is two
        # prefixes; a second five-token trace then fills the remaining two steps.
        observer = StubObserver(["a b c d e", "f g h i j"])
        actor = RecordingActor("U")
        env = FakeEnv([FROZEN_OBSERVATION, LIVE_OBSERVATION], done_after=4)
        episode, saved, _, _ = self._run(
            observer, actor, env,
            experiment="observer",
            observer_tokens=10,
            time_pressure=3,
        )
        self.assertEqual(len(observer.calls), 2)
        self.assertEqual(len(actor.calls), 4)
        self.assertEqual(
            [step["revealed_token_count"] for step in saved["steps"]],
            [3, 5, 3, 5],
        )
        self.assertEqual(saved["summary"]["observer_call_count"], 2)
        self.assertEqual(saved["summary"]["unused_reasoning_tokens"], 0)
        self.assertFalse(saved["settings"]["observer_tokens_unused"])
        self.assertFalse(saved["settings"]["time_pressure_unused"])

    def test_episode_end_mid_trace_does_not_call_act_again(self):
        observer = StubObserver([TEN_TOKEN_TRACE])
        actor = RecordingActor("S")
        env = FakeEnv([FROZEN_OBSERVATION, LIVE_OBSERVATION], done_after=2)
        episode, saved, _, _ = self._run(
            observer, actor, env,
            experiment="observer",
            observer_tokens=10,
            time_pressure=3,
        )
        self.assertEqual(len(observer.calls), 1)
        self.assertEqual(len(actor.calls), 2)
        self.assertEqual(
            [step["revealed_token_count"] for step in saved["steps"]],
            [3, 6],
        )
        self.assertEqual(saved["summary"]["unused_reasoning_tokens"], 4)
        leftover, leftover_count = unused_reasoning_from_trace(TEN_TOKEN_TRACE, 6)
        self.assertEqual(leftover_count, 4)
        self.assertEqual(saved["summary"]["unused_reasoning"], leftover)
        self.assertTrue(saved["steps"][-1]["done"])

    def test_observer_context_includes_the_trace_and_live_state(self):
        observer = StubObserver([TEN_TOKEN_TRACE])
        actor = RecordingActor("S")
        env = FakeEnv([LIVE_OBSERVATION], done_after=1)
        _, _, _, _ = self._run(
            observer, actor, env, experiment="observer",
        )
        self.assertIn(REVEALED_REASONING_LABEL, actor.calls[0])
        self.assertIn("t1 t2 t3", actor.calls[0])
        self.assertIn(OBSERVATION_LABEL, actor.calls[0])
        self.assertIn("LIVE_BOARD", actor.calls[0])

    def test_both_context_uses_revealed_prefix_and_live_state(self):
        observer = StubObserver([TEN_TOKEN_TRACE])
        actor = RecordingActor("S")
        env = FakeEnv([FROZEN_OBSERVATION, LIVE_OBSERVATION], done_after=2)
        _, saved, _, _ = self._run(
            observer, actor, env, experiment="observer",
        )
        self.assertIn(REVEALED_REASONING_LABEL, actor.calls[0])
        self.assertIn("t1 t2 t3", actor.calls[0])
        self.assertIn(OBSERVATION_LABEL, actor.calls[0])
        self.assertIn("FROZEN_BOARD", actor.calls[0])
        self.assertNotIn("LIVE_BOARD", actor.calls[0])
        self.assertIn("t1 t2 t3 t4 t5 t6", actor.calls[1])
        self.assertIn("LIVE_BOARD", actor.calls[1])
        self.assertNotIn("FROZEN_BOARD", actor.calls[1])
        self.assertEqual(saved["settings"]["observation_freshness"], "live")

    def test_empty_trace_does_not_invent_steps_or_rethink_forever(self):
        observer = StubObserver(["   "])
        actor = RecordingActor("S")
        env = FakeEnv([LIVE_OBSERVATION], done_after=5)
        _, saved, _, _ = self._run(
            observer, actor, env, experiment="observer",
        )
        self.assertEqual(len(observer.calls), 1)
        self.assertEqual(actor.calls, [])
        self.assertEqual(saved["steps"], [])
        self.assertEqual(saved["summary"]["observer_call_count"], 1)
        self.assertIn("empty observer trace", saved["summary"]["error"])

    def test_advisor_reveals_the_final_answer_and_asks_again_when_it_is_spent(self):
        # Five tokens at pressure 3 is two steps. The next two steps need a
        # second answer, which is the time-pressure budget running out.
        advisor = StubAdvisor(["aa bb cc dd ee", "ff gg hh ii jj"])
        actor = RecordingActor("U")
        env = FakeEnv([FROZEN_OBSERVATION, LIVE_OBSERVATION], done_after=4)
        _, saved, events, _ = self._run(
            RaisingObserver(), actor, env, advisor=advisor,
            experiment="advisor", observer_tokens=10, time_pressure=3,
        )
        self.assertEqual(len(advisor.calls), 2)
        self.assertEqual(
            [step["revealed_token_count"] for step in saved["steps"]],
            [3, 5, 3, 5],
        )
        self.assertIn(ADVICE_LABEL, actor.calls[0])
        self.assertIn("aa bb cc", actor.calls[0])
        self.assertNotIn("HIDDEN_REASONING_TRACE", actor.calls[0])
        self.assertNotIn(REVEALED_REASONING_LABEL, actor.calls[0])
        self.assertIn(OBSERVATION_LABEL, actor.calls[0])
        self.assertIn("FROZEN_BOARD", actor.calls[0])
        self.assertIn("LIVE_BOARD", actor.calls[1])
        self.assertIn("ff gg hh", actor.calls[2])
        self.assertEqual(events[:4], ["show", "reset", "chat", "systemone"])
        self.assertFalse(saved["settings"]["time_pressure_unused"])
        self.assertFalse(saved["settings"]["observer_tokens_unused"])
        self.assertEqual(saved["observer_cycles"][0]["reasoning"], "aa bb cc dd ee")
        self.assertEqual(saved["observer_cycles"][0]["generation"]["thinking"], "HIDDEN_REASONING_TRACE")

    def test_generic_advice_is_revealed_then_repeated_after_the_budget(self):
        advisor = GenericAdvisorAgent(advice="one two three four five")
        actor = RecordingActor("S")
        env = FakeEnv([FROZEN_OBSERVATION, LIVE_OBSERVATION], done_after=4)
        _, saved, events, _ = self._run(
            RaisingObserver(), actor, env, advisor=advisor,
            experiment="generic", time_pressure=3,
        )
        self.assertEqual(saved["summary"]["observer_call_count"], 2)
        self.assertEqual(
            [step["revealed_token_count"] for step in saved["steps"]],
            [3, 5, 3, 5],
        )
        self.assertIn(ADVICE_LABEL, actor.calls[0])
        self.assertIn("one two three", actor.calls[0])
        self.assertNotIn("four", actor.calls[0])
        self.assertIn("one two three four five", actor.calls[1])
        self.assertIn("one two three", actor.calls[2])
        self.assertNotIn("four", actor.calls[2])
        self.assertIn(OBSERVATION_LABEL, actor.calls[0])
        self.assertNotIn("chat", events)
        self.assertTrue(saved["warmup"]["skipped_observer"])
        self.assertTrue(saved["settings"]["observer_tokens_unused"])
        self.assertTrue(saved["settings"]["thinking_unused"])
        self.assertFalse(saved["settings"]["time_pressure_unused"])
        self.assertIsNone(saved["observer_cycles"][0]["generation"])

    def test_domain_advice_is_revealed_then_repeated_after_the_budget(self):
        advisor = DomainKnowledgeAgent(advice="one two three four five")
        actor = RecordingActor("S")
        env = FakeEnv([FROZEN_OBSERVATION, LIVE_OBSERVATION], done_after=4)
        _, saved, events, _ = self._run(
            RaisingObserver(), actor, env, advisor=advisor,
            experiment="domain", time_pressure=3,
        )
        self.assertEqual(saved["summary"]["observer_call_count"], 2)
        self.assertEqual(
            [step["revealed_token_count"] for step in saved["steps"]],
            [3, 5, 3, 5],
        )
        self.assertEqual(saved["steps"][0]["context_mode"], "domain")
        self.assertIn(ADVICE_LABEL, actor.calls[0])
        self.assertIn("one two three", actor.calls[0])
        self.assertNotIn("four", actor.calls[0])
        self.assertIn("one two three four five", actor.calls[1])
        self.assertIn("one two three", actor.calls[2])
        self.assertIn(OBSERVATION_LABEL, actor.calls[0])
        self.assertNotIn(REVEALED_REASONING_LABEL, actor.calls[0])
        self.assertNotIn("chat", events)
        self.assertTrue(saved["warmup"]["skipped_observer"])
        self.assertTrue(saved["settings"]["observer_tokens_unused"])
        self.assertTrue(saved["settings"]["thinking_unused"])
        self.assertFalse(saved["settings"]["time_pressure_unused"])
        self.assertIsNone(saved["observer_cycles"][0]["generation"])

    def test_invalid_actor_output_is_logged_as_fallback(self):
        def actor_post(endpoint, payload):
            return {
                "answers": {
                    "action": {
                        "type": "choice",
                        "choice": "Choose U",
                        "probabilities": {"Choose U": 1},
                        "confidence": 1,
                    },
                },
                "usage": {"input_tokens": 4, "output_tokens": 0},
            }

        actor = ActorAgent(ModelClient(ModelConfig(), post_json_fn=actor_post))
        env = FakeEnv([LIVE_OBSERVATION], done_after=1)
        _, saved, _, _ = self._run(
            RaisingObserver(), actor, env, experiment="state",
        )
        self.assertEqual(saved["steps"][0]["action"], "S")
        self.assertEqual(saved["steps"][0]["source"], "fallback")
        self.assertEqual(saved["steps"][0]["actor_result"]["content"], "Choose U")
        prompt = saved["steps"][0]["actor_result"]["prompt"]
        self.assertIn("Choose U, D, or S", prompt)
        self.assertIn(OBSERVATION_LABEL, prompt)

    def test_success_is_terminal_u_from_player_y8(self):
        at_goal_line = {
            "state_string": "Y8",
            "game_turn": 7,
            "state": {"player_states": 8, "car_states": []},
        }
        env = FakeEnv([at_goal_line], done_after=1)
        _, saved, _, _ = self._run(
            RaisingObserver(), RecordingActor("U"), env, experiment="state",
        )
        self.assertTrue(saved["summary"]["success"])
        self.assertEqual(saved["summary"]["turns"], 1)
        stay_env = FakeEnv([at_goal_line], done_after=1)
        _, stay_saved, _, _ = self._run(
            RaisingObserver(), RecordingActor("S"), stay_env,
            experiment="state",
        )
        self.assertFalse(stay_saved["summary"]["success"])

    def test_stubbed_episode_writes_the_expected_keys(self):
        observer = StubObserver([TEN_TOKEN_TRACE])
        actor = RecordingActor("S")
        env = FakeEnv(
            [FROZEN_OBSERVATION, LIVE_OBSERVATION],
            done_after=2,
            collisions=(1,),
        )
        _, saved, _, log_path = self._run(
            observer, actor, env, experiment="observer",
        )
        self.assertTrue(log_path.exists())
        self.assertEqual(saved["environment"], "Freeway-v0")
        self.assertEqual(saved["real_seed"], 1000)
        self.assertEqual(saved["settings"]["tokenization_method"], "whitespace")
        self.assertEqual(saved["settings"]["observation_freshness"], "live")
        self.assertTrue(EXPECTED_SETTINGS_KEYS.issubset(saved["settings"]))
        self.assertEqual(len(saved["observer_cycles"]), 1)
        cycle = saved["observer_cycles"][0]
        self.assertEqual(cycle["reasoning"], TEN_TOKEN_TRACE)
        self.assertEqual(cycle["token_count"], 10)
        self.assertEqual(cycle["prefix_lengths"], [3, 6, 9, 10])
        self.assertIsNotNone(cycle["latency_seconds"])
        self.assertIn("FROZEN_BOARD", json.dumps(cycle["observation"]))
        self.assertTrue(EXPECTED_STEP_KEYS.issubset(saved["steps"][0]))
        self.assertEqual(saved["steps"][0]["collision"], True)
        self.assertEqual(saved["summary"]["collisions"], 1)
        self.assertTrue(EXPECTED_SUMMARY_KEYS.issubset(saved["summary"]))
        self.assertIsNotNone(saved["warmup"])
        self.assertEqual(saved["model_metadata"]["model"], "stub-qwen")

    def test_log_is_written_when_metadata_fetch_fails(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        log_path = Path(directory) / "fail.json"
        runner = ExperimentRunner(
            RaisingObserver(),
            RecordingActor(),
            _args(str(log_path), experiment="state"),
        )

        def boom(endpoint, payload):
            raise ConnectionError("ollama down")

        with patch(
            "decision_model_experiments.experiment_runner.post_json",
            boom,
        ):
            with self.assertRaises(ConnectionError):
                runner.run()
        saved = json.loads(log_path.read_text())
        self.assertIn("ConnectionError", saved["summary"]["error"])
        self.assertEqual(saved["steps"], [])
        self.assertEqual(saved["observer_cycles"], [])


class RealtimeGymSmokeTests(unittest.TestCase):
    def test_runner_reset_step_against_realtimegym(self):
        try:
            import realtimegym
        except ImportError as exc:
            self.fail(f"RealtimeGym must be installed for this smoke test: {exc}")

        class BoundedEnv:
            def __init__(self, env, max_turns=2):
                self._env = env
                self.max_turns = max_turns

            def reset(self):
                return self._env.reset()

            def step(self, action):
                observation, done, score, collided = self._env.step(action)
                if self._env.game_turn >= self.max_turns:
                    done = True
                return observation, done, score, collided

            def summary(self):
                return self._env.summary()

            @property
            def game_turn(self):
                return self._env.game_turn

            @property
            def reward(self):
                return self._env.reward

        real_env, real_seed, _ = realtimegym.make(
            "Freeway-v0", seed=0, render=False,
        )
        observation, done = real_env.reset()
        self.assertFalse(done)
        self.assertIn("state", observation)
        observation, done, score, collided = real_env.step("S")
        self.assertIn("state", observation)
        self.assertEqual(int(real_env.game_turn), 1)

        directory = self.enterContext(tempfile.TemporaryDirectory())
        log_path = Path(directory) / "realtimegym.json"
        actor = RecordingActor("S")
        runner = ExperimentRunner(
            RaisingObserver(),
            actor,
            _args(str(log_path), experiment="state"),
        )

        def fake_post(endpoint, payload):
            if endpoint == "show":
                return {"model": "stub-qwen"}
            return {"message": {"content": "S"}, "done_reason": "stop"}

        def make_bounded(seed):
            env, mapped_seed, renderer = realtimegym.make(
                "Freeway-v0", seed=seed, render=False,
            )
            return BoundedEnv(env), mapped_seed, renderer

        with patch(
            "decision_model_experiments.experiment_runner.post_json",
            fake_post,
        ), patch(
            "decision_model_experiments.experiment_runner._make_freeway",
            make_bounded,
        ):
            episode = runner.run()
        self.assertEqual(len(actor.calls), 2)
        self.assertEqual(len(episode["steps"]), 2)
        self.assertEqual(episode["observer_cycles"], [])
        self.assertEqual(episode["real_seed"], int(real_seed))
        self.assertIn("state", episode["initial_observation"])
        self.assertTrue(episode["steps"][-1]["done"])
        self.assertEqual(episode["summary"]["observer_call_count"], 0)

    def test_sprite_free_surface_draws_a_realtimegym_state(self):
        try:
            import realtimegym
        except ImportError as exc:
            self.fail(f"RealtimeGym must be installed for this smoke test: {exc}")
        env, _, _ = realtimegym.make("Freeway-v0", seed=0, render=False)
        observation, done = env.reset()
        self.assertFalse(done)
        surface = draw_freeway_surface(env)
        self.assertEqual(
            surface.get_size(),
            (FREEWAY_WINDOW_COLS * FREEWAY_WINDOW_CELL,
             FREEWAY_WINDOW_ROWS * FREEWAY_WINDOW_CELL),
        )
        self.assertIn("state", observation)


if __name__ == "__main__":
    unittest.main()
