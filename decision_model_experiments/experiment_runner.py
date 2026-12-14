# Run one seeded Freeway episode and record exact agent context and simulator
#   transitions.
# Run python -m decision_model_experiments.experiment_runner --help. The reveal schedule uses the named whitespace approximation. Real model modes need the configured local endpoints. Replay consumes the emitted JSON.
# Tests: tests/test_experiment_runner.py and tests/test_decision_replay.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/54,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/61

"""Run one discrete Freeway episode with token-reveal time pressure.

The runner owns the episode loop, the reveal schedule, and the actor
context string. Time pressure is how many new advice or reasoning tokens
are appended each environment step, not wall-clock delay. The actor never
sees which experiment is running; this module chooses what to put in
`context`.

Usage from the repository root (no Ollama in offline tests):

    python -m decision_model_experiments.experiment_runner --help
    python -m decision_model_experiments.experiment_runner \\
        --state --log-path logs/state_episode.json
    python -m decision_model_experiments.experiment_runner \\
        --observer --observer-tokens 10 --time-pressure 3 \\
        --log-path logs/observer_episode.json
    python -m decision_model_experiments.experiment_runner \\
        --advisor --thinking on --observer-tokens 64 --time-pressure 8 \\
        --log-path logs/advisor_episode.json
    python -m decision_model_experiments.experiment_runner \\
        --generic --time-pressure 8 --log-path logs/generic_episode.json
    python -m decision_model_experiments.experiment_runner \\
        --domain --time-pressure 8 --log-path logs/domain_episode.json
    python -m decision_model_experiments.experiment_runner \\
        --reasoning --seed 0 --no-render \\
        --log-path logs/reasoning_actor_seed0.json
    python -m decision_model_experiments.experiment_runner \\
        --reasoning --guidance --time-pressure 32 --seed 0 --no-render \\
        --log-path logs/reasoning_guidance_seed0.json
    python -m decision_model_experiments.experiment_runner \\
        --reasoning --thinking off --seed 0 --no-render \\
        --log-path logs/qwen8b_direct_seed0.json
    python -m decision_model_experiments.experiment_runner \\
        --observer --qwen-actor --observer-tokens 32 --time-pressure 8 \\
        --seed 0 --no-render \\
        --log-path logs/observer_qwen8b_seed0.json

The pygame Freeway window is on by default and opens before model warmup,
so the board is visible while Ollama loads. Pass `--no-render` for a
headless run (offline tests always stay headless). The installed
RealtimeGym wheel has no sprite assets, so the window is drawn from
`env.pos` / `env.cars` rather than `FreewayRender`.

Inputs: CLI settings, an optional local Ollama advisor or observer, the
System One actor (`/v1/systemone`) or the Qwen reasoning actor, and live
Freeway observations.
Output: one JSON file per episode (`logs/decision_model_*.json` by default).
`--log-path` refuses to overwrite an existing file.

`--state` is one `act`/`step` per current state and never calls a second
model. `--observer` reveals the observer trace, thinking included.
`--advisor` reveals the advisor's final answer only. `--generic` reveals
the fixed game advice. `--domain` reveals the same kind of fixed advice,
worded as a knowledge-work routing task. Those four call their source
once, reveal `time_pressure` tokens per step, and call it again after
that text has been fully revealed. The inner-loop length uses the actual
token count, so a short or empty reply does not invent extra steps.
Generation budget and thinking are unused for `--state`, `--generic`,
and `--domain`. Time pressure is unused for `--state`.

`--reasoning` gives that same live state to `qwen3:8b` and waits for one
U, D, or S. It does not call System One, an advisor, or an observer.
The observer token budget is unused. Time pressure is unused unless
`--guidance` is set. Thinking is on unless `--thinking off` is set.
Thinking on uses `--reasoning-tokens` (default 8192). Thinking off is
the no-reasoning actor: it evaluates each legal action on the current
observation and ends with `ACTION: U`, `ACTION: D`, or `ACTION: S`.
That ceiling defaults to 256 tokens. The per-decision wait is 1800
seconds and the context window for that actor is 16384 tokens.

`--guidance` is only valid with `--reasoning` and thinking on. `qwen3:8b`
writes one response, including reasoning, under `--reasoning-tokens`.
The prompt says that response is revealed `--time-pressure` tokens at a
time. The runner splits the saved response into those chunks and steps
the environment once per chunk. It does not write a new response after
every state change. Each chunk is given to the same model with thinking
off, which returns U, D, or S. The instructed chunk size cannot exceed
the generation ceiling.

`--observer` asks `qwen3:8b` for a trace, then reveals it under
`--time-pressure`. The revealed text is the model's thinking field
followed by its content, split on whitespace. The default actor is
System One. `--qwen-actor` makes `qwen3:8b` choose the letter from that
revealed prefix and the live state, with thinking off, so the move does
not add reasoning beyond the revealed tokens.

`TOKENIZATION_METHOD` is the named approximation (`whitespace`) used
because model tokenization is unavailable offline; record this name in
the episode log and do not switch methods across runs.
`OBSERVATION_FRESHNESS` is the locked inner-loop policy (`live`).

Tests: `python -m unittest tests.test_experiment_runner -v`
"""

import argparse
import copy
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from decision_model_experiments.actor_agent import FALLBACK_ACTION, ActorAgent
from decision_model_experiments.advisor_agent import AdvisorAgent
from decision_model_experiments.domain_knowledge import DomainKnowledgeAgent
from decision_model_experiments.generic_advisor_agent import GenericAdvisorAgent
from decision_model_experiments.models import (
    DEFAULT_DECISION_MODEL,
    DEFAULT_REASONING_MODEL,
    ModelClient,
    ModelConfig,
    choice_probabilities,
    post_json,
    systemone_choice_payload,
)
from decision_model_experiments.observer_agent import ObserverAgent
from decision_model_experiments.reasoning_actor_agent import (
    DIRECT_ACTOR_MAX_TOKENS,
    EVALUATION_ACTOR_MAX_TOKENS,
    REASONING_ACTOR_MAX_TOKENS,
    REASONING_ACTOR_NUM_CTX,
    REASONING_ACTOR_TIMEOUT_SECONDS,
    ReasoningActorAgent,
)


# Named approximation, not Qwen/Ollama tokens. Model tokenization would
# require a live Ollama call; using it only when reachable would silently
# switch methods across machines. Keep this name fixed and log it.
TOKENIZATION_METHOD = "whitespace"


def tokenize_reasoning(trace, method=TOKENIZATION_METHOD):
    """Split an observer trace with the named method. Empty text is zero tokens."""
    if method != TOKENIZATION_METHOD:
        raise ValueError(
            f"unknown tokenization method {method!r}; "
            f"record {TOKENIZATION_METHOD!r} in the episode log"
        )
    return str(trace).split()


def count_reasoning_tokens(trace, method=TOKENIZATION_METHOD):
    """Return the actual token count of one observer trace."""
    return len(tokenize_reasoning(trace, method=method))


def reveal_prefix_lengths(token_count, time_pressure):
    """Prefix lengths for `ceil(actual_token_count / time_pressure)` steps.

    Example: 10 tokens and pressure 3 → (3, 6, 9, 10). Zero tokens → no steps.
    """
    if time_pressure <= 0:
        raise ValueError("time_pressure must be a positive token count")
    if token_count < 0:
        raise ValueError("token_count cannot be negative")
    if token_count == 0:
        return []
    # Cap the final prefix at the actual trace length so a partial chunk
    # cannot reveal words the model never generated.
    n_chunks = math.ceil(token_count / time_pressure)
    return [
        min((index + 1) * time_pressure, token_count)
        for index in range(n_chunks)
    ]


def join_reasoning_tokens(tokens, method=TOKENIZATION_METHOD):
    """Rebuild a revealed prefix from tokens using the same named method."""
    if method != TOKENIZATION_METHOD:
        raise ValueError(
            f"unknown tokenization method {method!r}; "
            f"record {TOKENIZATION_METHOD!r} in the episode log"
        )
    return " ".join(tokens)


def revealed_reasoning_prefixes(trace, time_pressure, method=TOKENIZATION_METHOD):
    """Successive revealed prefixes of the observer trace.

    Each step appends up to `time_pressure` new tokens. The last prefix is the
    full actual trace, which may be shorter than the observer generation budget.
    """
    tokens = tokenize_reasoning(trace, method=method)
    lengths = reveal_prefix_lengths(len(tokens), time_pressure)
    return [join_reasoning_tokens(tokens[:length], method=method) for length in lengths]


# Locked inner-loop policy: every experiment uses the state the runner
# passes in, which is the live env observation after previous steps.
# Do not add a frozen-snapshot argument; the second model's original view
# stays out of actor context unless the caller passes that same dict.
OBSERVATION_FRESHNESS = "live"
EXPERIMENT_MODES = (
    "state", "advisor", "observer", "generic", "domain", "reasoning",
)
# Revealed text in these modes is labeled Advice. The actor still does not
# learn which mode produced it.
ADVICE_CONTEXT_MODES = ("advisor", "generic", "domain")
# Fixed text. These modes do not call the chat model.
FIXED_ADVICE_MODES = ("generic", "domain")
# Saved episodes from the earlier three-way comparison. Replay still accepts
# them. New runs record one of EXPERIMENT_MODES.
LEGACY_CONTEXT_MODES = ("reasoning", "observation", "both")
REPLAY_CONTEXT_MODES = LEGACY_CONTEXT_MODES + EXPERIMENT_MODES
REVEALED_REASONING_LABEL = "Revealed reasoning:"
ADVICE_LABEL = "Advice:"
OBSERVATION_LABEL = "Observation:"


def convert_scalar(value):
    # Observations can contain NumPy scalars; JSON needs plain Python values.
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def format_observation_text(observation, board="full"):
    """Serialize a raw Freeway observation for actor context."""
    if isinstance(observation, str):
        return observation
    snapshot = copy.deepcopy(observation)
    if board == "structured" and isinstance(snapshot, dict):
        snapshot.pop("state_string", None)
    return json.dumps(snapshot, default=convert_scalar)


def build_actor_context(experiment, revealed, observation, board="full"):
    """Assemble the string `ActorAgent.act` receives.

    The actor does not know the experiment. Every mode includes the live
    observation. `advisor`, `generic`, and `domain` add the revealed advice
    prefix. `observer` adds the revealed observer trace. `state` adds nothing
    else. `reasoning` without a revealed prefix is the live observation only.
    `--guidance` reveals a prefix of the one written response, and that
    prefix is included here. The letter call does not think again.
    """
    if experiment not in EXPERIMENT_MODES:
        raise ValueError(
            f"unknown experiment {experiment!r}; "
            f"expected one of {EXPERIMENT_MODES}"
        )
    parts = []
    if experiment == "observer" or (experiment == "reasoning" and str(revealed).strip()):
        parts.append(f"{REVEALED_REASONING_LABEL}\n{revealed}")
    elif experiment in ADVICE_CONTEXT_MODES:
        parts.append(f"{ADVICE_LABEL}\n{revealed}")
    parts.append(
        f"{OBSERVATION_LABEL}\n"
        f"{format_observation_text(observation, board=board)}"
    )
    return "\n\n".join(parts)


def actor_attempt_records(actor):
    """Evaluation calls for this turn, including replies that did not parse.

    `attempt` starts at 1. `parsed_action` is null when that call was not
    used. The runner stores this list on the step so a fallback can be
    compared with the retries that preceded it.
    """
    attempts = getattr(actor, "last_attempts", None) or []
    records = []
    for index, attempt in enumerate(attempts, start=1):
        records.append({
            "attempt": index,
            "parsed_action": attempt.get("parsed_action"),
            "result": generation_result_fields(attempt.get("result")),
        })
    return records


def generation_result_fields(result):
    """Serialize a GenerationResult so failed requests stay in the JSON log."""
    if result is None:
        return None
    return {
        "prompt": result.prompt,
        "max_tokens": result.max_tokens,
        "think": result.think,
        "payload": result.payload,
        "response": result.response,
        "error": result.error,
        "content": result.content,
        "thinking": result.thinking,
        "done_reason": result.done_reason,
        "output_tokens": result.output_tokens,
        "input_tokens": result.input_tokens,
        "latency_seconds": result.latency_seconds,
    }


def format_move_probabilities(result):
    """Text for the turn line: the decision model's probability for U, D, and S.

    The printed letter is the chosen action. These numbers are the distribution
    that choice came from. A missing or failed reply has no distribution.
    """
    response = getattr(result, "response", None)
    probabilities = choice_probabilities(response)
    if not probabilities:
        return "probabilities unavailable"
    parts = []
    for action in ("U", "D", "S"):
        value = probabilities.get(action)
        if value is None:
            parts.append(f"{action}=?")
        else:
            parts.append(f"{action}={value:.3f}")
    return " ".join(parts)


def unused_reasoning_from_trace(trace, revealed_token_count, method=TOKENIZATION_METHOD):
    """Unrevealed suffix and its token count after a prefix has been shown."""
    tokens = tokenize_reasoning(trace, method=method)
    leftover_count = max(len(tokens) - revealed_token_count, 0)
    leftover_text = join_reasoning_tokens(tokens[revealed_token_count:], method=method)
    return leftover_text, leftover_count


FREEWAY_WINDOW_COLS = 9
FREEWAY_WINDOW_ROWS = 10
FREEWAY_WINDOW_CELL = 48


def draw_freeway_surface(env, cell_size=FREEWAY_WINDOW_CELL, terminal_label=None):
    """Draw Freeway; replay may supply a verified terminal outcome label."""
    import pygame
    if not pygame.get_init():
        pygame.init()
    width = FREEWAY_WINDOW_COLS * cell_size
    height = FREEWAY_WINDOW_ROWS * cell_size
    surface = pygame.Surface((width, height))
    grass = (62, 140, 72)
    road = (72, 72, 78)
    lane_line = (230, 230, 230)
    crossing = (210, 190, 60)
    car_right = (200, 70, 60)
    car_left = (70, 110, 200)
    player = (250, 220, 70)
    for row in range(FREEWAY_WINDOW_ROWS):
        for col in range(FREEWAY_WINDOW_COLS):
            rect = pygame.Rect(col * cell_size, row * cell_size, cell_size, cell_size)
            if row in (0, FREEWAY_WINDOW_ROWS - 1):
                surface.fill(grass, rect)
            elif col == 4:
                surface.fill(crossing, rect)
            else:
                surface.fill(road, rect)
            if row not in (0, FREEWAY_WINDOW_ROWS - 1) and col < FREEWAY_WINDOW_COLS - 1:
                pygame.draw.line(
                    surface, lane_line,
                    ((col + 1) * cell_size, row * cell_size),
                    ((col + 1) * cell_size, (row + 1) * cell_size),
                    1,
                )
    for car in getattr(env, "cars", []) or []:
        if len(car) < 5:
            continue
        x, y, _timer, speed, length = car[:5]
        if x is None or speed is None or y is None or length is None:
            continue
        going_right = speed > 0
        car_y = int(y) * cell_size
        if going_right:
            car_x = (int(x) - int(length) + 1) * cell_size
        else:
            car_x = int(x) * cell_size
        car_rect = pygame.Rect(car_x, car_y, int(length) * cell_size, cell_size)
        pygame.draw.rect(surface, car_right if going_right else car_left, car_rect)
        pygame.draw.rect(surface, (20, 20, 20), car_rect, 1)
    pos = getattr(env, "pos", None)
    if pos is not None:
        center = (
            4 * cell_size + cell_size // 2,
            int(pos) * cell_size + cell_size // 2,
        )
        pygame.draw.circle(surface, player, center, max(cell_size // 3, 8))
        pygame.draw.circle(surface, (20, 20, 20), center, max(cell_size // 3, 8), 2)
    font = pygame.font.Font(None, 28)
    turn = getattr(env, "game_turn", "?")
    score = getattr(env, "reward", "")
    info = font.render(f"Turn {turn}  Score {score}", True, (255, 255, 255))
    background = info.get_rect()
    background.topleft = (8, 8)
    pygame.draw.rect(surface, (0, 0, 0), background.inflate(10, 6))
    surface.blit(info, background)
    if getattr(env, "terminal", False):
        overlay = pygame.Surface((width, height))
        overlay.set_alpha(120)
        overlay.fill((0, 0, 0))
        surface.blit(overlay, (0, 0))
        end_text = terminal_label or (
            "SUCCESS" if int(getattr(env, "game_turn", 100)) < 100 else "GAME OVER"
        )
        end = pygame.font.Font(None, 48).render(end_text, True, (255, 255, 255))
        end_rect = end.get_rect(center=(width // 2, height // 2))
        surface.blit(end, end_rect)
    return surface


class FreewayPygameWindow:
    """Live pygame window for one episode. Missing sprites are not required."""

    def __init__(self, title="Freeway"):
        import pygame
        pygame.init()
        pygame.display.init()
        self._pygame = pygame
        self.screen = pygame.display.set_mode(
            (FREEWAY_WINDOW_COLS * FREEWAY_WINDOW_CELL,
             FREEWAY_WINDOW_ROWS * FREEWAY_WINDOW_CELL),
        )
        pygame.display.set_caption(title)
        self.closed = False

    def draw(self, env):
        if self.closed:
            return
        pygame = self._pygame
        try:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
                    return
            self.screen.blit(draw_freeway_surface(env), (0, 0))
            pygame.display.flip()
        except pygame.error:
            self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self._pygame.display.quit()
        except Exception:
            pass


def _open_freeway_window(title="Freeway"):
    return FreewayPygameWindow(title)


def _make_freeway(seed):
    # Always headless at the RealtimeGym layer. The installed package has no
    # sprite assets, so FreewayRender raises FileNotFoundError on chicken.png.
    import realtimegym
    return realtimegym.make("Freeway-v0", seed=seed, render=False)


def _current_player_y(observation):
    """Live player row for the actor's goal line. Freeway stores it in player_states."""
    if not isinstance(observation, dict):
        raise ValueError("actor goal line needs an observation dict with state.player_states")
    state = observation.get("state")
    if not isinstance(state, dict) or "player_states" not in state:
        raise ValueError("actor goal line needs state.player_states")
    value = state["player_states"]
    if hasattr(value, "item"):
        value = value.item()
    return int(value)


def _reached_goal(done, steps):
    # Moving up from y=8 reaches the goal, including on the last turn.
    last_step = steps[-1] if steps else None
    if not (done and last_step and last_step["action"] == "U"):
        return False
    before = last_step.get("observation_before") or {}
    state = before.get("state") or {}
    return state.get("player_states") == 8


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Run one Freeway episode. The actor always sees the live state. "
            "Optionally reveal advisor advice, an observer trace, fixed game "
            "advice, or a knowledge-work framing of the same advice. "
            "--reasoning lets the Qwen model choose the move itself."
        ),
    )
    experiment = parser.add_mutually_exclusive_group(required=True)
    experiment.add_argument(
        "--state",
        dest="experiment",
        action="store_const",
        const="state",
        help="Live state only. No second model.",
    )
    experiment.add_argument(
        "--advisor",
        dest="experiment",
        action="store_const",
        const="advisor",
        help="Reveal the advisor's final answer, then the live state. "
             "The reasoning trace is not shown.",
    )
    experiment.add_argument(
        "--observer",
        dest="experiment",
        action="store_const",
        const="observer",
        help="Reveal the observer trace, thinking included, then the live state. "
             "Add --qwen-actor to let qwen3:8b choose the move from that trace.",
    )
    experiment.add_argument(
        "--generic",
        dest="experiment",
        action="store_const",
        const="generic",
        help="Reveal the fixed Freeway advice, then the live state.",
    )
    experiment.add_argument(
        "--domain",
        dest="experiment",
        action="store_const",
        const="domain",
        help="Reveal a fixed knowledge-work framing of Freeway, then the live state. "
             "No second model.",
    )
    experiment.add_argument(
        "--reasoning",
        dest="experiment",
        action="store_const",
        const="reasoning",
        help="qwen3:8b chooses U, D, or S from the live state. The environment "
             "waits for each decision. No advisor, observer, or System One actor. "
             "Add --thinking off for the same model with no reasoning trace. "
             "That actor evaluates each legal action, then answers "
             "ACTION: U, D, or S.",
    )
    parser.add_argument(
        "--time-pressure",
        type=int,
        default=8,
        help="New advice or reasoning tokens revealed per environment step. "
             "Unused for --state, and unused for --reasoning unless --guidance "
             "is set. With --guidance, one qwen3:8b response is split into "
             "chunks of this size. The next response is written only after "
             "the current one has been fully revealed.",
    )
    parser.add_argument(
        "--guidance",
        action="store_true",
        help="With --reasoning and thinking on, qwen3:8b writes one response "
             "and the runner reveals it --time-pressure tokens at a time. "
             "The prompt states that chunk size. The generation ceiling stays "
             "--reasoning-tokens.",
    )
    parser.add_argument(
        "--observer-tokens",
        "-x",
        type=int,
        default=256,
        dest="observer_tokens",
        help="Advisor or observer generation budget x. Unused for --state, "
             "--generic, --domain, and --reasoning. With thinking on, this "
             "budget is spent on thinking first.",
    )
    parser.add_argument(
        "--reasoning-tokens",
        type=int,
        default=None,
        dest="reasoning_tokens",
        help="Generation ceiling for --reasoning. The model may stop earlier. "
             f"Default with thinking on: {REASONING_ACTOR_MAX_TOKENS}. "
             f"Default with thinking off: {EVALUATION_ACTOR_MAX_TOKENS}. "
             "Unused for other modes.",
    )
    parser.add_argument(
        "--qwen-actor",
        action="store_true",
        dest="qwen_actor",
        help="With --observer, qwen3:8b chooses U, D, or S from the revealed "
             "reasoning and the live state. That choice does not think. "
             "--time-pressure is how many new reasoning tokens are shown "
             "before each move.",
    )
    parser.add_argument("--seed", type=int, choices=range(8), default=0)
    parser.add_argument("--model", default=DEFAULT_REASONING_MODEL)
    parser.add_argument(
        "--decision-model",
        default=DEFAULT_DECISION_MODEL,
        dest="decision_model",
        help="System One model that chooses U, D, or S (default: d1).",
    )
    parser.add_argument("--model-seed", type=int, default=0, dest="model_seed")
    parser.add_argument(
        "--thinking",
        choices=["off", "on"],
        default="on",
        help="Advisor, observer, or reasoning-actor thinking. On keeps a "
             "hidden trace; off asks for the answer directly. Unused for "
             "--state, --generic, and --domain. The System One actor never "
             "sees the advisor's trace and does not think. For --reasoning, "
             "off runs qwen3:8b with no reasoning trace. It evaluates each "
             "legal action on the current observation, then answers "
             "ACTION: U, D, or S.",
    )
    parser.add_argument("--board", choices=["full", "structured"], default="full")
    parser.add_argument(
        "--render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show the pygame Freeway window while the episode runs.",
    )
    parser.add_argument(
        "--log-path",
        default=None,
        dest="log_path",
        help="JSON output path. Refuses to overwrite an existing file.",
    )
    return parser


def parse_args(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.log_path and Path(args.log_path).exists():
        parser.error("log path already exists; choose a new filename")
    if args.reasoning_tokens is None:
        # Thinking off writes the action evaluation, not one letter.
        # Leave an explicit --reasoning-tokens value alone.
        if args.experiment == "reasoning" and args.thinking == "off":
            args.reasoning_tokens = EVALUATION_ACTOR_MAX_TOKENS
        else:
            args.reasoning_tokens = REASONING_ACTOR_MAX_TOKENS
    if args.time_pressure <= 0 or args.observer_tokens <= 0 or args.reasoning_tokens <= 0:
        parser.error("time pressure, observer tokens, and reasoning tokens must be positive")
    if args.qwen_actor and args.experiment != "observer":
        parser.error("--qwen-actor is only valid with --observer")
    if args.guidance and args.experiment != "reasoning":
        parser.error("--guidance is only valid with --reasoning")
    if args.guidance and args.thinking != "on":
        parser.error(
            "--guidance requires thinking on, because the token count includes reasoning"
        )
    if args.guidance and args.time_pressure > args.reasoning_tokens:
        parser.error(
            "--time-pressure token guidance cannot exceed --reasoning-tokens"
        )
    return args


class ExperimentRunner:
    """Own the experiment-specific Freeway loop and write one JSON episode log."""

    def __init__(self, observer, actor, args, advisor=None):
        self.observer = observer
        self.actor = actor
        self.advisor = advisor
        self.args = args
        self._window = None

    def run(self):
        args = self.args
        log_path = self._resolve_log_path()
        reasoning = args.experiment == "reasoning"
        qwen_actor = bool(getattr(args, "qwen_actor", False))
        guidance = reasoning and bool(getattr(args, "guidance", False))
        no_generation = args.experiment == "state" or args.experiment in FIXED_ADVICE_MODES
        no_pressure = args.experiment == "state" or (reasoning and not guidance)
        reasoning_tokens = getattr(args, "reasoning_tokens", REASONING_ACTOR_MAX_TOKENS)
        episode = {
            "environment": "Freeway-v0",
            "requested_seed": args.seed,
            "real_seed": None,
            "settings": {
                "model": args.model,
                "decision_model": getattr(args, "decision_model", DEFAULT_DECISION_MODEL),
                "seed": args.seed,
                "model_seed": args.model_seed,
                "observer_tokens": args.observer_tokens,
                "time_pressure": args.time_pressure,
                "guidance": guidance,
                "token_guidance": args.time_pressure if guidance else None,
                "experiment": args.experiment,
                "context_mode": args.experiment,
                "observation_freshness": OBSERVATION_FRESHNESS,
                "tokenization_method": TOKENIZATION_METHOD,
                "observer_tokens_unused": no_generation or reasoning,
                "time_pressure_unused": no_pressure,
                "thinking": args.thinking,
                "thinking_unused": no_generation,
                "board": args.board,
                "fallback_action": FALLBACK_ACTION,
                "actor_thinking": reasoning and not guidance and args.thinking == "on",
                "actor_evaluates_actions": (
                    reasoning and not guidance and args.thinking == "off"
                ),
                "qwen_actor": qwen_actor,
                "actor_model": (
                    args.model if reasoning or qwen_actor
                    else getattr(args, "decision_model", DEFAULT_DECISION_MODEL)
                ),
                "reasoning_tokens": reasoning_tokens,
                "reasoning_tokens_unused": not reasoning,
                "actor_num_ctx": REASONING_ACTOR_NUM_CTX if reasoning else None,
                "actor_timeout_seconds": (
                    REASONING_ACTOR_TIMEOUT_SECONDS if reasoning else None
                ),
                "render": bool(getattr(args, "render", False)),
                "log_path": str(log_path),
            },
            "model_metadata": None,
            "warmup": None,
            "initial_observation": None,
            "observer_cycles": [],
            "steps": [],
            "summary": None,
        }
        error = None
        env = None
        done = False
        collisions = 0
        self._window = None
        unused_reasoning = ""
        unused_reasoning_tokens = 0
        if reasoning:
            x_label = f"thinking {args.thinking} | reasoning_tokens={reasoning_tokens}"
        else:
            x_label = f"x={args.observer_tokens}"
            if no_generation:
                x_label += " (unused)"
        pressure_label = f"time_pressure={args.time_pressure}"
        if no_pressure:
            pressure_label += " (unused)"
        decision_model = getattr(args, "decision_model", DEFAULT_DECISION_MODEL)
        actor_label = args.model if reasoning or qwen_actor else decision_model
        print(
            f"Starting Freeway episode | mode {args.experiment} | "
            f"actor {actor_label} | {x_label} | {pressure_label}",
            flush=True,
        )
        try:
            # Show the board before the blocking model loads. Warmup still
            # finishes before the first action, so load time stays out of
            # the first decision.
            print("Fetching observer metadata...", flush=True)
            episode["model_metadata"] = post_json("show", {"model": args.model})
            env, real_seed, _ = _make_freeway(args.seed)
            episode["real_seed"] = int(real_seed)
            if getattr(args, "render", False):
                print("Opening Freeway window...", flush=True)
                self._window = _open_freeway_window(
                    f"Freeway | {args.experiment}",
                )
            observation, done = env.reset()
            episode["initial_observation"] = copy.deepcopy(observation)
            self._draw_env(env)
            episode["warmup"] = self._warmup()
            self._draw_env(env)
            if args.experiment == "state" or (reasoning and not guidance):
                collisions, done = self._run_state_loop(
                    env, episode, observation, done,
                )
            else:
                (
                    collisions,
                    done,
                    unused_reasoning,
                    unused_reasoning_tokens,
                    loop_error,
                ) = self._run_reveal_loop(env, episode, observation, done)
                error = loop_error
        except BaseException as exception:
            error = f"{type(exception).__name__}: {exception}"
            raise
        finally:
            turns = int(env.game_turn) if env is not None else 0
            final_score = float(env.reward) if env is not None else None
            episode_ended = bool(done)
            episode["summary"] = {
                "episode_ended": episode_ended,
                "turns": turns,
                "collisions": collisions,
                "final_score": final_score,
                "success": _reached_goal(episode_ended, episode["steps"]),
                "unused_reasoning_tokens": unused_reasoning_tokens,
                "unused_reasoning": unused_reasoning,
                "observer_call_count": len(episode["observer_cycles"]),
                "error": error,
            }
            self._write_log(log_path, episode)
            print("\nEpisode log saved to:", log_path, flush=True)
            if env is not None:
                self._draw_env(env)
            self._close_window()
        if env is not None:
            env.summary()
        return episode

    def _resolve_log_path(self):
        if self.args.log_path:
            log_path = Path(self.args.log_path).resolve()
            if log_path.exists():
                raise FileExistsError(
                    f"log path already exists; choose a new filename: {log_path}"
                )
            log_path.parent.mkdir(parents=True, exist_ok=True)
            return log_path
        log_directory = Path(__file__).resolve().parents[1] / "logs"
        log_directory.mkdir(exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        return log_directory / f"decision_model_{timestamp}.json"

    def _warmup(self):
        # State and the fixed-advice modes do not call the chat model. Loading
        # it first only delays the actor and the window.
        skip_chat = (
            self.args.experiment == "state"
            or self.args.experiment in FIXED_ADVICE_MODES
        )
        if skip_chat:
            print(f"Chat-model warmup skipped ({self.args.experiment} mode).", flush=True)
            payload = None
            response = None
            error = None
            chat_latency = 0.0
        else:
            print(f"Loading {self.args.experiment} model {self.args.model}...", flush=True)
            payload = {
                "model": self.args.model,
                "messages": [{"role": "user", "content": "Return only S."}],
                "think": False,
                "stream": False,
                "keep_alive": "5m",
                "options": {"num_predict": 8},
            }
            started = time.perf_counter()
            try:
                response = post_json("chat", payload)
                error = None
            except Exception as exception:
                response = None
                error = f"{type(exception).__name__}: {exception}"
            chat_latency = time.perf_counter() - started
            print(f"{self.args.experiment} model ready in {chat_latency:.1f}s.", flush=True)
            # The reasoning actor is this chat model. A failed load must not
            # become a logged episode of fallback stays.
            if self.args.experiment == "reasoning" and error is not None:
                raise RuntimeError(error)
        # A missing decision model fails before the first logged action.
        # --reasoning does not use System One; Qwen is already the actor.
        decision_model = getattr(self.args, "decision_model", DEFAULT_DECISION_MODEL)
        skip_decision = self.args.experiment == "reasoning" or bool(
            getattr(self.args, "qwen_actor", False)
        )
        if skip_decision:
            who = "reasoning actor" if self.args.experiment == "reasoning" else "Qwen actor"
            print(f"Decision-model warmup skipped ({who}).", flush=True)
            decision_payload = None
            decision_response = None
            decision_latency = 0.0
        else:
            print(f"Loading decision model {decision_model}...", flush=True)
            decision_payload = systemone_choice_payload(
                decision_model,
                "Warmup.",
                ("U", "D", "S"),
            )
            decision_started = time.perf_counter()
            decision_response = post_json("systemone", decision_payload)
            decision_latency = time.perf_counter() - decision_started
            print(f"Decision model ready in {decision_latency:.1f}s.", flush=True)
        return {
            "request": payload,
            "response": response,
            "error": error,
            "latency_seconds": chat_latency,
            "skipped_observer": skip_chat,
            "decision_model": {
                "request": decision_payload,
                "response": decision_response,
                "error": None,
                "latency_seconds": decision_latency,
                "skipped": skip_decision,
            },
        }

    def _write_log(self, log_path, episode):
        with log_path.open("w", encoding="utf-8") as file:
            json.dump(episode, file, indent=2, default=convert_scalar)

    def _produce_text(self, observation):
        """One advisor answer, observer trace, or copy of the fixed advice.

        The advisor return value is the final answer. Its thinking trace stays
        on `last_result` and is not part of the text revealed to the actor.
        """
        if self.args.experiment in ("observer", "reasoning"):
            if self.observer is None:
                raise RuntimeError(
                    f"{self.args.experiment} experiment requires a reasoning writer"
                )
            return self.observer.think(observation), self.observer.last_result
        if self.advisor is None:
            raise RuntimeError(f"{self.args.experiment} experiment requires an advisor")
        return self.advisor.advise(observation), self.advisor.last_result

    def _run_state_loop(self, env, episode, observation, done):
        # One action per live state, with no token reveal and no second model.
        # --state uses the System One actor. --reasoning uses the Qwen actor,
        # which may think inside act while the environment waits.
        collisions = 0
        while not done:
            context = build_actor_context(
                self.args.experiment, "", observation, board=self.args.board,
            )
            observation, done, collisions = self._act_and_step(
                env,
                episode,
                observation,
                context,
                revealed_token_count=0,
                observer_cycle_id=None,
                collisions=collisions,
            )
        return collisions, done

    def _run_reveal_loop(self, env, episode, observation, done):
        collisions = 0
        unused_reasoning = ""
        unused_reasoning_tokens = 0
        while not done:
            snapshot = copy.deepcopy(observation)
            reasoning, result = self._produce_text(observation)
            token_count = count_reasoning_tokens(reasoning)
            lengths = reveal_prefix_lengths(token_count, self.args.time_pressure)
            prefixes = revealed_reasoning_prefixes(
                reasoning, self.args.time_pressure,
            )
            cycle_id = len(episode["observer_cycles"])
            episode["observer_cycles"].append({
                "id": cycle_id,
                "observation": snapshot,
                "reasoning": reasoning,
                "token_count": token_count,
                "tokenization_method": TOKENIZATION_METHOD,
                "prefix_lengths": lengths,
                "latency_seconds": None if result is None else result.latency_seconds,
                "output_tokens": None if result is None else result.output_tokens,
                "input_tokens": None if result is None else result.input_tokens,
                "error": None if result is None else result.error,
                "generation": generation_result_fields(result),
            })
            print(
                f"{self.args.experiment} cycle {cycle_id} | tokens {token_count} | "
                f"prefixes {len(prefixes)}",
                flush=True,
            )
            # An empty text has been fully revealed. Do not invent act/step
            # cycles, and do not immediately ask for another copy forever.
            unused_reasoning, unused_reasoning_tokens = unused_reasoning_from_trace(
                reasoning, 0,
            )
            if not prefixes:
                empty_reason = {
                    "observer": "empty observer trace produced no reveal steps",
                    "reasoning": "empty reasoning trace produced no reveal steps",
                    "advisor": "empty advisor output produced no reveal steps",
                    "generic": "empty generic advice produced no reveal steps",
                    "domain": "empty domain advice produced no reveal steps",
                }[self.args.experiment]
                return (
                    collisions,
                    done,
                    unused_reasoning,
                    unused_reasoning_tokens,
                    empty_reason,
                )
            for prefix, length in zip(prefixes, lengths):
                unused_reasoning, unused_reasoning_tokens = unused_reasoning_from_trace(
                    reasoning, length,
                )
                context = build_actor_context(
                    self.args.experiment,
                    prefix,
                    observation,
                    board=self.args.board,
                )
                observation, done, collisions = self._act_and_step(
                    env,
                    episode,
                    observation,
                    context,
                    revealed_token_count=length,
                    observer_cycle_id=cycle_id,
                    collisions=collisions,
                )
                if done:
                    break
        return collisions, done, unused_reasoning, unused_reasoning_tokens, None

    def _act_and_step(
        self,
        env,
        episode,
        observation,
        context,
        revealed_token_count,
        observer_cycle_id,
        collisions,
    ):
        action = self.actor.act(context, current_y=_current_player_y(observation))
        source = self.actor.last_action_source or "fallback"
        attempts = actor_attempt_records(self.actor)
        before = copy.deepcopy(observation)
        observation_after, done, score, collided = env.step(action)
        collisions += int(collided)
        episode["steps"].append({
            "turn": int(env.game_turn),
            "revealed_token_count": revealed_token_count,
            "context_mode": self.args.experiment,
            "context": context,
            "action": action,
            "source": source,
            "score": float(score),
            "collision": bool(collided),
            "done": bool(done),
            "observer_cycle_id": observer_cycle_id,
            "observation_before": before,
            "observation_after": copy.deepcopy(observation_after),
            "actor_result": generation_result_fields(self.actor.last_result),
            "actor_attempts": attempts,
        })
        # Retries are the calls after the first. The evaluation actor is the
        # path that records them; other actors leave the list empty.
        retry_note = ""
        if attempts:
            retry_note = f" | retries {len(attempts) - 1}"
        print(
            f"Turn {env.game_turn:3d} | {action} | {source} | "
            f"{format_move_probabilities(self.actor.last_result)} | "
            f"revealed {revealed_token_count} | "
            f"Score {score} | Collision {collided}{retry_note}",
            flush=True,
        )
        self._draw_env(env)
        return observation_after, bool(done), collisions

    def _draw_env(self, env):
        # Live window only. Closing it stops drawing; the episode still logs.
        if self._window is None:
            return
        self._window.draw(env)
        if getattr(self._window, "closed", False):
            self._window = None

    def _close_window(self):
        if self._window is None:
            return
        close = getattr(self._window, "close", None)
        if close is not None:
            close()
        self._window = None


def model_config_for(args):
    """Connection settings for one episode.

    Other modes keep the shared context window and timeout. `--reasoning`
    widens both so one Qwen decision can finish.
    """
    kwargs = {
        "reasoning_model": args.model,
        "decision_model": args.decision_model,
        "seed": args.model_seed,
    }
    if args.experiment == "reasoning":
        kwargs["num_ctx"] = REASONING_ACTOR_NUM_CTX
        kwargs["timeout_seconds"] = REASONING_ACTOR_TIMEOUT_SECONDS
    return ModelConfig(**kwargs)


def create_actor(client, args):
    """System One actor, the reasoning actor, or qwen3:8b on an observer trace.

    `--qwen-actor` keeps thinking off. The revealed prefix is the reasoning
    the move is allowed to use.
    """
    if args.experiment == "reasoning":
        # Guided runs write the trace once, then choose each letter from the
        # revealed chunk. That letter call must not think again.
        if getattr(args, "guidance", False):
            return ReasoningActorAgent(
                client,
                max_tokens=DIRECT_ACTOR_MAX_TOKENS,
                thinking=False,
            )
        # Thinking off is the no-reasoning actor. It evaluates each legal
        # action on this observation. Guidance keeps the letter-only call
        # because the revealed trace is already the reasoning.
        return ReasoningActorAgent(
            client,
            max_tokens=args.reasoning_tokens,
            thinking=args.thinking == "on",
            evaluate_actions=args.thinking == "off",
        )
    if getattr(args, "qwen_actor", False):
        return ReasoningActorAgent(
            client,
            max_tokens=DIRECT_ACTOR_MAX_TOKENS,
            thinking=False,
        )
    return ActorAgent(client)


def create_reasoning_writer(client, args):
    """The one qwen3:8b call whose response `--guidance` reveals in chunks."""
    if args.experiment != "reasoning" or not getattr(args, "guidance", False):
        return None
    return ReasoningActorAgent(
        client,
        max_tokens=args.reasoning_tokens,
        thinking=True,
        token_guidance=args.time_pressure,
        board=args.board,
    )


def main(argv=None):
    args = parse_args(argv)
    client = ModelClient(model_config_for(args))
    thinking = args.thinking == "on"
    observer = create_reasoning_writer(client, args)
    advisor = None
    if args.experiment == "observer":
        observer = ObserverAgent(
            client,
            max_tokens=args.observer_tokens,
            thinking=thinking,
            board=args.board,
        )
    elif args.experiment == "advisor":
        advisor = AdvisorAgent(
            client,
            max_tokens=args.observer_tokens,
            thinking=thinking,
            board=args.board,
        )
    elif args.experiment == "generic":
        advisor = GenericAdvisorAgent()
    elif args.experiment == "domain":
        advisor = DomainKnowledgeAgent()
    actor = create_actor(client, args)
    return ExperimentRunner(observer, actor, args, advisor=advisor).run()


if __name__ == "__main__":
    main()