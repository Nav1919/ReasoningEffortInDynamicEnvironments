import unittest
from unittest.mock import patch

from adaptive_gpt import collect_case, POLICIES


class AdaptiveTests(unittest.TestCase):
    def run_case(self, route='high', seed=0):
        attempts = []
        def qwen(request):
            return {'done': True, 'done_reason': 'stop', 'message': {'content': route}}
        def gpt(request):
            return {'status': 'completed', 'model': 'test-gpt', 'usage': {'output_tokens': 20},
                    'output': [{'type': 'message', 'role': 'assistant',
                                'content': [{'type': 'output_text', 'text': 'U'}]}]}
        with patch('adaptive_gpt.board_prompt', return_value='public board'):
            result = collect_case({'id': 'dev', 'seed': seed, 'split': 'train'},
                                  model='test-gpt', max_output_tokens=2048, age=2,
                                  seconds_per_turn=1, qwen=qwen, gpt=gpt,
                                  record_attempt=lambda label, record: attempts.append((label, record)))
        return result, attempts

    def test_matched_requests(self):
        result, attempts = self.run_case()
        self.assertEqual([x['policy'] for x in result['policies']], list(POLICIES))
        self.assertEqual([x['effort'] for x in result['policies']], ['low', 'medium', 'high', 'high'])
        self.assertEqual(len(attempts), 5)
        requests = [r['request'] for _, r in attempts[1:]]
        self.assertEqual(len({r['input'] for r in requests}), 1)
        self.assertEqual(len({r['model'] for r in requests}), 1)
        self.assertEqual(len({r['max_output_tokens'] for r in requests}), 1)
        self.assertGreaterEqual(result['policies'][-1]['elapsed_seconds'], result['router']['elapsed_seconds'])

    def test_invalid_route_no_fallback(self):
        result, attempts = self.run_case('maybe high')
        self.assertEqual(result['policies'][-1]['status'], 'unscored')
        self.assertEqual(len(attempts), 4)

    def test_heldout_rejected(self):
        with self.assertRaises(ValueError):
            self.run_case(seed=5)


if __name__ == '__main__':
    unittest.main()
