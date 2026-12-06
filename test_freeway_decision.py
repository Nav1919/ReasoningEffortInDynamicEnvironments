"""Decision contract boundaries; no model calls or synthetic result claims."""
import json,unittest
from freeway_decision import parse
from run_model_freeway import parse_action


class DecisionContract(unittest.TestCase):
    def response(self,action='S'):
        return {'message':{'content':json.dumps({'up_next_cells':[0,3,-4],
            'stay_next_cells':[-4,-3],'down_next_cells':[-4,-5,-6,-7],'action':action})},'done_reason':'stop'}
    def test_explicit_opt_in_and_no_automatic_correction(self):
        r=self.response()
        self.assertIsNone(parse_action(r))
        self.assertEqual(parse_action(r,contract='assess_then_act_v1'),'S')
        # Even an inconsistent action is retained as the model's action.
        self.assertEqual(parse_action(self.response('U'),contract='assess_then_act_v1'),'U')
    def test_malformed_truncated_or_ambiguous_is_invalid(self):
        base=json.loads(self.response()['message']['content'])
        for mutation in ({'up_next_cells':[True]},{'action':'S or U'}, {'unexpected':1}):
            value={**base,**mutation};self.assertIsNone(parse(json.dumps(value)))
        self.assertIsNone(parse('{"action":"U","action":"S"}'))
        r=self.response();r['done_reason']='length'
        self.assertIsNone(parse_action(r,contract='assess_then_act_v1'))

if __name__=='__main__':unittest.main()
