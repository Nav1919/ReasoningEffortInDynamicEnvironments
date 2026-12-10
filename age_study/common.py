# Share pinned Freeway setup, frozen observation features, and the logical token clock used to
# compare reasoning modes.
# Import make_env, complexity_features, or delay_turns. Inputs include simulator observations,
# seeded action prefixes, and token counts.
# Tests: age_study/tests/test_age_study.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/62).
# Added regression coverage: age_study/tests/test_age_regressions.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/73).

"""Shared pieces of the observation-age study.

One frozen model (qwen3:8b), two reasoning modes:
  fast       = thinking off (native control, not truncation)
  deliberate = thinking on
The prompt is Akash's reasoning-actor prompt, unchanged, so results connect
to the qwen3:8b episodes already in decision_model_experiments/.

Time model (logical clock, no wall-clock):
  R = generated tokens per environment turn (the "update rate" knob).
  A reply of n tokens lands after floor(n / R) turns. While waiting, the
  player holds S (the same default the live runner uses).
  Observation age a = turns the world has already moved since the snapshot
  the model is shown was captured. The player held S during those turns.
Because the model input never depends on R or a, one call per mode per
snapshot covers the whole R x a grid. That is what keeps the study cheap.
"""
import copy
import json
import math

ACTIONS = "UDS"
DIFFICULTY_ENV = {"E": "Freeway-v0", "H": "Freeway-v2"}
GOAL_Y = 9

# Frozen design. Change only before looking at held-out results.
RATES = (4000, 1000, 250)          # tokens per env turn: slow, medium, fast world
RATE_NAMES = {4000: "slow", 1000: "medium", 250: "fast"}
AGES = (0, 2)                     # fresh vs. stale-by-2-turns observation
INTERRUPT_CUTS = (250, 500, 1000, 2000, 4000)  # reasoning tokens kept
HORIZON_AFTER_ACTION = 4          # continuation turns after the latest landing
MAX_DELAY_TURNS = 40              # cap so one runaway trace cannot dominate
SPLITS = {"train": (0, 1, 2, 3), "val": (4,), "test": (5, 6, 7)}  # by env seed


def split_of(seed):
    for name, seeds in SPLITS.items():
        if seed in seeds:
            return name
    raise ValueError(seed)


def make_env(difficulty, seed, prefix=""):
    """Recreate a state by replaying an action prefix (verified deterministic)."""
    import realtimegym
    env, actual, _ = realtimegym.make(DIFFICULTY_ENV[difficulty], seed=seed, render=False)
    env.reset()
    for a in prefix:
        _, done, _, _ = env.step(a)
        if done:
            raise ValueError("prefix ends the episode")
    return env, int(actual)


def player_y(env):
    return GOAL_Y - env.pos


def plain(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def step_outcome(env, action):
    """Apply one action to a copy. Returns (new_env, collided, goal, done)."""
    trial = copy.deepcopy(env)
    old_y = player_y(trial)
    _, done, _, collided = trial.step(action)
    goal = bool(done and action == "U" and old_y == 8)
    return trial, bool(collided), goal, bool(done)


def greedy_safe_action(env):
    """Cheap, non-LLM continuation policy: U if safe next step, else S, else D.

    Uses one-step simulator lookahead. It is identical for every branch, so it
    cannot favour one reasoning mode. It is NOT a deployable agent input.
    """
    for a in "USD":
        _, collided, _, _ = step_outcome(env, a)
        if not collided:
            return a
    return "S"


def advance(env, actions):
    """Step a copy through actions; count collisions; stop at terminal."""
    env = copy.deepcopy(env)
    collisions, goal = 0, False
    for a in actions:
        if env.terminal:
            break
        old_y = player_y(env)
        _, done, _, collided = env.step(a)
        collisions += int(collided)
        if done and a == "U" and old_y == 8:
            goal = True
    return env, collisions, goal


# ---------------------------------------------------------------- features
# Deployable features: computed only from the observation the model is shown.
def _span_covers_zero(head, direction, speed, length, k):
    """Linear projection of a car's span after k moves (ignores wrapping)."""
    h = head + (speed * k if direction == "right" else -speed * k)
    tail = h - length if direction == "right" else h + length
    lo, hi = min(h, tail), max(h, tail)
    return lo <= 0 <= hi


def complexity_features(observation):
    st = observation["state"]
    y = int(st["player_states"])
    cars = [c for c in st["car_states"] if c[1] is not None]

    def lane_threat(lane, k=1):
        if lane < 1 or lane > 8:
            return 0
        return int(any(c[0] == lane and _span_covers_zero(c[1], c[2], c[3], c[4], k)
                       for c in cars))

    near = [c for c in cars if y - 1 <= c[0] <= y + 2 and abs(c[1]) <= 36]
    threats_2 = sum(
        1 for c in cars if y <= c[0] <= y + 2
        and any(_span_covers_zero(c[1], c[2], c[3], c[4], k) for k in (1, 2)))
    up, stay, down = lane_threat(y + 1), lane_threat(y), lane_threat(y - 1)
    return {
        "y": y,
        "dist_to_goal": GOAL_Y - y,
        "threat_up": up,
        "threat_stay": stay,
        "threat_down": down,
        "n_safe_moves_est": 3 - up - stay - down,
        "n_threats_2turns": threats_2,
        "n_cars_near": len(near),
        "max_speed_near": max([c[3] for c in near], default=0),
    }


COMPLEXITY_COLS = ["y", "dist_to_goal", "threat_up", "threat_stay", "threat_down",
                   "n_safe_moves_est", "n_threats_2turns", "n_cars_near", "max_speed_near"]


def timing_features(age, rate, mean_delib_tokens):
    """Age / update-rate features. mean_delib_tokens comes from TRAIN data only."""
    update_rate = 1000.0 / rate            # env turns per 1k generated tokens
    exp_delib_delay = mean_delib_tokens / rate
    return {
        "age_turns": age,
        "update_rate": update_rate,
        "exp_delib_delay": exp_delib_delay,
        "exp_age_at_exec": age + exp_delib_delay,   # combined timing signal
    }


TIMING_COLS = ["age_turns", "update_rate", "exp_delib_delay", "exp_age_at_exec"]


# ---------------------------------------------------------------- prompting
def build_prompt(observation, thinking):
    """Akash's reasoning-actor prompt, unchanged (same board reading)."""
    from decision_model_experiments.experiment_runner import build_actor_context
    from decision_model_experiments.reasoning_actor_agent import build_reasoning_actor_prompt
    context = build_actor_context("reasoning", "", observation)
    return build_reasoning_actor_prompt(
        context, observation["state"]["player_states"], thinking=thinking)


def parse_action(text):
    """Strict: a completed reply that is exactly U, D, or S (case/space-insensitive)."""
    if text is None:
        return None
    t = text.strip().upper().strip(".*` ")
    return t if t in ("U", "D", "S") else None


def delay_turns(tokens, rate):
    return min(MAX_DELAY_TURNS, int(math.floor(tokens / rate)))


def dumps(obj):
    return json.dumps(plain(obj))
