"""Synthetic calibration input corruption checks; no model calls."""
import json,pathlib,tempfile,unittest
from calibrate_freeway_clock import calibrate


class ClockCalibration(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.temp.name)
        for mode,action,tokens in [('quick','U',2),('deliberate','S',4002)]:
            row={'seed':0,'prefix':'UUU','mode':mode,'status':'completed','parsed_action':action,
                'elapsed_seconds':0.1,'request':{'model':'SYNTHETIC','messages':[{'role':'user','content':'SYNTHETIC'}],
                    'think':mode=='deliberate','options':{'seed':7}},
                'response':{'model':'SYNTHETIC','eval_count':tokens,'done_reason':'stop','message':{'content':action}}}
            (self.root/f'static-0-{mode}.json').write_text(json.dumps(row))
    def tearDown(self):self.temp.cleanup()
    def test_fixed_grid_no_generation_and_no_input_changes(self):
        before={p.name:p.read_bytes() for p in self.root.iterdir()}
        report=calibrate(self.root)
        self.assertEqual(report['new_model_calls'],0)
        self.assertEqual(len(report['rows']),6)
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.root.iterdir()})
    def test_heldout_missing_tokens_and_mismatched_controls_refused(self):
        path=self.root/'static-0-quick.json';original=json.loads(path.read_text())
        for field in ('seed','tokens','controls','truncated'):
            row=json.loads(json.dumps(original))
            if field=='seed':row['seed']=5
            if field=='tokens':row['response']['eval_count']=None
            if field=='controls':row['request']['options']['seed']=9
            if field=='truncated':row['response']['done_reason']='length'
            path.write_text(json.dumps(row))
            with self.subTest(field=field),self.assertRaises(ValueError):calibrate(self.root)
            path.write_text(json.dumps(original))

if __name__=='__main__':unittest.main()
