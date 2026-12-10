# Verify freeway_study.py pilot settings, timing and summaries.
# Usage: python -m unittest test_freeway_study -v.
# Uses synthetic records and local fixtures without live inference.
# Testing PR: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/33

# These are local mechanics/logging tests, not measured model episodes.
import copy
import unittest
from types import SimpleNamespace

from freeway_study import (build_situations, dynamics_key, internal_state,
    recreate, simulate, quantile, episode_metrics, live_order)
from run_model_freeway import build_request, parse_action


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.situations = build_situations()

    def test_replay_and_noncosmetic_distinctness(self):
        # Replay from seed and prefix, including hidden car timers and RNG.
        keys = []
        for case in self.situations:
            env, actual = recreate(case['requested_seed'], case['preceding_actions'])
            self.assertEqual(actual, case['actual_seed'])
            self.assertEqual(internal_state(env), case['internal_state'])
            keys.append(dynamics_key(env))
        self.assertEqual(len(keys), 15)
        self.assertEqual(len(set(keys)), 15)
        self.assertEqual(build_situations(), self.situations)

    def test_action_copies_are_independent_including_collision_resets(self):
        for case in self.situations:
            env, _ = recreate(case['requested_seed'], case['preceding_actions'])
            before = internal_state(env)
            # Reverse action order to detect accidental shared mutations.
            for action in 'SDU':
                self.assertEqual(simulate(env, action), case['immediate'][action])
                self.assertEqual(internal_state(env), before)
            if case['category'] == 'waiting_useful':
                sequence = case['waiting_reference']['actions']
                result = simulate(env, sequence)
                self.assertFalse(result['collision'])
                self.assertGreater(result['position_change'], 0)
                self.assertTrue(case['immediate']['U']['collision'])

    def test_shared_sampling_seed_changes_only_sampling(self):
        observation = self.situations[0]['observation']
        args = SimpleNamespace(model='qwen3:4b-q4_K_M', prompt='progress',
            board='full', thinking='off', tick_seconds=1.0, model_seed=0)
        first = build_request(observation, args)
        args.model_seed = 2
        second = build_request(observation, args)
        first['options']['seed'] = 2
        self.assertEqual(first, second)
        for content, reason in [('U', 'length'), ('U because...', 'stop'), ('', 'stop')]:
            self.assertIsNone(parse_action({'message':{'content':content},'done_reason':reason}))

    def test_goal_and_timeout_with_empty_observation(self):
        # A small summary fixture checks terminal interpretation independently
        # of the full controller. It is never included in measured results.
        env, actual = recreate(0, '')
        env.pos = 1  # Explicit synthetic UNIT TEST position y=8.
        before = env.observe()
        after, done, score, collision = env.step('U')
        self.assertEqual(after, {})
        self.assertTrue(done)
        # Remove model decisions so this fixture tests just termination/progress.
        episode = dict(requested_seed=0, real_seed=actual,
            settings={'model_seed':0,'tick_seconds':1.0}, initial_observation=before,
            decisions=[], steps=[dict(turn=1, action='U', action_source='unit_test',
                observation_before=before, observation_after=after, done=done,
                collision=collision, scheduler_lag_seconds=.02)],
            summary=dict(success=True, turns=1, elapsed_seconds=1.02,
                         collisions=0, final_score=score))
        metrics = episode_metrics(episode)
        self.assertTrue(metrics['success'])
        self.assertEqual(metrics['maximum_position'], 9)
        # Empty terminal observation alone is not evidence of reaching the goal.
        episode['steps'][0]['action'] = 'S'
        episode['summary']['success'] = False
        metrics = episode_metrics(episode)
        self.assertFalse(metrics['success'])
        self.assertEqual(metrics['maximum_position'], 8)

    def test_latency_convention_and_matched_order(self):
        self.assertEqual(quantile([1,2,3,4,5], .9), 4.6)
        self.assertIsNone(quantile([], .5))
        order = live_order()
        self.assertEqual(len(order), 15)
        self.assertEqual(set(order), {(s,t) for s in range(5) for t in [1,2,4]})

    def test_summary_separates_inference_wait_and_tick_alignment(self):
        # This artificial timing fixture uses real environment transitions.
        # A 1.6-second request sees turn zero, misses the first one-second
        # tick, then acts at the second tick. Its age is one completed turn
        # but two seconds; reporting latency as observation age would be wrong.
        env, actual = recreate(0, '')
        initial = copy.deepcopy(env.observe())
        steps = []
        for turn, action in enumerate('SU', start=1):
            before = copy.deepcopy(env.observe())
            after, done, score, collision = env.step(action)
            steps.append(dict(turn=turn, action=action,
                action_source='waiting_default' if turn == 1 else 'model',
                decision_id=None if turn == 1 else 0,
                observation_before=before, observation_after=after,
                done=done, collision=collision, scheduler_lag_seconds=.01))
        decision = dict(response={'message':{'content':'U'},'done_reason':'stop'},
            valid_action=True, parsed_action='U', status='applied',
            observed_turn=0, latency_seconds=1.6, observation_age_turns=1,
            observation_age_seconds=2.0, ticks_during_request=1)
        episode = dict(requested_seed=0, real_seed=actual,
            settings={'model_seed':0,'tick_seconds':1.0},
            initial_observation=initial, steps=steps, decisions=[decision],
            summary=dict(success=False, turns=2, elapsed_seconds=2.01,
                collisions=sum(s['collision'] for s in steps), final_score=score))
        metrics = episode_metrics(episode)
        self.assertEqual(metrics['latency']['median'], 1.6)
        self.assertEqual(metrics['observation_age_turns']['median'], 1)
        self.assertEqual(metrics['observation_age_seconds']['median'], 2.0)
        self.assertEqual(metrics['waiting_steps'], 1)
        self.assertEqual(metrics['model_steps'], 1)
        self.assertEqual(metrics['ticks_during_requests'], 1)


if __name__ == '__main__':
    unittest.main()
