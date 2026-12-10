# Centralize the worksheet thinking-mode names and initial generation budget shared by the study
# and DTF clients.
# Import THINKING_VARIANTS and THINKING_BUDGET. These constants are frozen experiment inputs.
# Tests: age_study/worksheet/tests/test_thinking_budget.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66, https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67).

"""Name the worksheet thinking variants and initial budget.
Import THINKING_VARIANTS and THINKING_BUDGET. Inputs: none. Outputs: shared constants.
"""
THINKING_BUDGET = 2000
THINKING_VARIANTS = ("thinking_unbudgeted", "thinking_budget")
