# Schedule and parse plans for predicted landing boards and retain only moves still applicable
# when reasoning finishes.
# Import PlanCache or plan_prompt. Inputs include forecast observations and the token clock, and
# outputs include prompts or timed actions.
# Tests: anticipate/tests/test_planner.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67).
# Tests: anticipate/tests/test_experiment.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/69).

"""Schedule, prompt, parse, and inspect a plan from a future Freeway board.

Import the planner functions for observation-based planning or PlanCache for a
turn-indexed plan. Run python -m unittest -v anticipate.tests.test_planner.
"""

from copy import deepcopy

from age_study.common import build_prompt
from anticipate.forecast import car_span, danger_map, future_cars
from anticipate.reflex import reflex_path

MOVES = {"U": 1, "S": 0, "D": -1}
DEFAULT_SPEED = 1000


def thinking_turns(B, speed):
    """Round a nonnegative token budget up to whole turns at a positive rate."""
    if B < 0 or speed <= 0:
        raise ValueError("Budget must be nonnegative and speed must be positive")
    turns, remainder = divmod(B, speed)
    return int(turns) + bool(remainder)


def should_start(hazard_in, B, speed, margin=1):
    """Start only if a predicted hazard leaves strictly more than the margin."""
    return hazard_in is not None and hazard_in > thinking_turns(B, speed) + margin


def _state_string(cars, y):
    # Mirror pinned freeway.py:156–189, including lane order and the handling
    # of overlapping cars. Only the displayed slow-car head contains phase.
    rows = []
    for lane in range(9, -1, -1):
        lane_cars = []
        for car in cars:
            if car[0] != lane or car[1] is None:
                continue
            _, _, direction, speed, _ = car
            lo, hi = car_span(car)
            head = hi if direction == "right" else lo
            label = f"/{12 // speed}" if speed <= 12 else str(speed // 12)
            lane_cars.append((lo, hi, head, direction, label))

        cells = []
        for x in range(-48, 49, 12):
            cell = "P" if lane == y and x == 0 else ""
            for lo, hi, head, direction, label in lane_cars:
                if x == head:
                    if direction == "left":
                        cell = "<" + label
                    else:
                        cell += label + ">"
                elif lo <= x <= hi:
                    cell += "x"
            cells.append((cell or ".").ljust(4) + " ")
        rows.append("".join(cells) + "\n")
    return "".join(rows)


def landing_state(observation, reflex_path, land_in):
    """Project the observation to a turn reached by the given reflex path."""
    heights = reflex_path["heights"]
    if not 0 <= land_in < len(heights):
        raise ValueError("Landing turn is outside the reflex path")
    landing = deepcopy(observation)
    state = landing["state"]
    if land_in:
        state["car_states"] = future_cars(observation, land_in)[-1]
    state["player_states"] = heights[land_in]
    for part in (landing, state):
        if "game_turn" in part:
            part["game_turn"] += land_in
    if "state_string" in landing:
        landing["state_string"] = _state_string(state["car_states"], heights[land_in])
    return landing


# These are the single-move directives in the pinned actor prompt. Match whole
# lines so the serialized observation and the surrounding board text stay exact.
_SINGLE_MOVE_LINES = {
    "Choose U, D, or S.": "Plan a sequence of moves, one per turn, each U, D, or S.",
    "The final answer must be exactly one letter: U, D, or S.": None,
    "Do not add any other word or punctuation to the final answer.": None,
}


def _quantity(number, noun):
    return f"{number} {noun}" + ("" if number == 1 else "s")


def warning_text(observation, variant):
    """Render the warning for the current board, or an empty string if safe."""
    if variant not in ("A", "B", "C"):
        raise ValueError(f"Unknown prompt variant: {variant}")
    path = reflex_path(observation)
    hazard = path["hazard_in"]
    if hazard is None:
        return ""
    lane = path["heights"][-1]
    if variant == "B":
        return (
            "WARNING\nIf you follow the default rule (U if safe, else S, else D), "
            f"you will be trapped in lane {lane} {_quantity(hazard, 'move')} after this board: "
            "every move crashes there. Choose moves that avoid this."
        )

    # Use the first blocking car in the stable observation order for each
    # destination. The forecast's hazard update is the last one in this list.
    cars = future_cars(observation, hazard)[-1]
    moves = ", ".join(path["moves"]) or "(no moves)"
    lines = [
        "WARNING",
        f"From this board, the default rule (U if safe, else S, else D) would play: {moves}.",
        "On the move after that, every option crashes:",
    ]
    for move in "USD":
        destination = lane + MOVES[move]
        span = next(
            span for car in cars if car[0] == destination
            if (span := car_span(car)) is not None and span[0] <= 0 <= span[1]
        )
        preposition = "in" if move == "S" else "into"
        lines.append(f"- {move} {preposition} lane {destination}: hit by the block spanning {span}")
    lines.append(
        "Choose moves that avoid this. Your escape has to start early: by the time you "
        "reach the trap, no move is safe."
    )
    return "\n".join(lines)


BOARDS = ("landing", "now")


def plan_prompt(landing_obs, B, n_moves, *, land_in=None, variant="A", board="landing"):
    """Preserve the board text and append one variant's planning instructions.

    board="landing" (Think Earlier) says the shown board is the one the plan
    starts on. board="now" (the no-forecast ablation) shows the current board
    and says truthfully that the plan starts land_in turns later, so the model
    must project the traffic itself.
    """
    if board not in BOARDS:
        raise ValueError(f"Unknown board: {board}")
    if land_in is None:
        land_in = thinking_turns(B, DEFAULT_SPEED)
    base = build_prompt(landing_obs, thinking=True)
    board_text = "\n".join(
        adapted for line in base.split("\n")
        if (adapted := _SINGLE_MOVE_LINES.get(line, line)) is not None
    )
    if board == "landing":
        timing = (
            f"The board above is exactly what you will face {_quantity(land_in, 'turn')} from now. "
            "Blocks move the same way no matter what you do."
        )
    else:
        timing = (
            "The board above is the board now. Your first planned move is played "
            f"{_quantity(land_in, 'turn')} from now. Until then you move by the default rule "
            "(U if safe, else S, else D) and the blocks keep moving. "
            "Blocks move the same way no matter what you do."
        )
    sections = [board_text, "FORECAST\n" + timing]
    warning = warning_text(landing_obs, variant)
    if warning:
        sections.append(warning)
    if variant == "C":
        sections.append(
            f'Before the plan, write one line per turn for your next {_quantity(n_moves, "move")}: '
            '"Turn i: blocked lanes near you: ..."'
        )
    start = ("starting with the move you make on this board" if board == "landing"
             else f"starting with the move you make {_quantity(land_in, 'turn')} from now")
    sections.append(
        f"TASK\nYou have about {B} tokens to think. Give your next {_quantity(n_moves, 'move')}, "
        f"{start}.\n"
        f"End with exactly one line: Plan: {' '.join(['X'] * n_moves)}   (each X is U, S, or D)"
    )
    return "\n\n".join(sections)


def parse_plan(text, n_moves):
    """Parse the final Plan line, allowing surrounding Markdown fences."""
    for line in reversed((text or "").splitlines()):
        line = line.strip().removeprefix("```").strip()
        if line.startswith("Plan:"):
            moves = line.removeprefix("Plan:").removesuffix("```").split()
            if len(moves) == 1:
                moves = list(moves[0])
            return moves if len(moves) == n_moves and all(move in MOVES for move in moves) else None
    return None


class PlanCache:
    """Hold an absolute-turn schedule until replaced or cleared on a crash."""

    def __init__(self):
        self._moves = {}

    def store(self, start_turn, moves):
        self._moves = dict(enumerate(moves, start_turn))

    def get(self, turn):
        return self._moves.get(turn)

    def clear(self):
        self._moves.clear()

    def pending(self):
        """Return a copy of the cached schedule for logging."""
        return self._moves.copy()


def plan_safe_by_forecast(landing_obs, moves):
    """Return collision status and the zero-based index of the first crash."""
    y = landing_obs["state"]["player_states"]
    danger = danger_map(landing_obs, len(moves))
    for index, move in enumerate(moves):
        if y == 9:
            break
        y = max(0, min(9, y + MOVES[move]))
        if y != 0 and y != 9 and danger[y][index]:
            return False, index
    return True, None
