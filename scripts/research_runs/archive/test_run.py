"""Local supervisor accounting checks; no Docker or model calls."""
import importlib.util,pathlib,sqlite3,tempfile,unittest
spec=importlib.util.spec_from_file_location('local_runner',pathlib.Path(__file__).with_name('run.py'))
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)

class Accounting(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.old=runner.ROOT;runner.ROOT=pathlib.Path(self.temp.name)
        self.c=runner.database(runner.ROOT)
    def tearDown(self):self.c.close();runner.ROOT=self.old;self.temp.cleanup()
    def test_vps_reservation_is_not_refunded(self):
        runner.reserve(self.c,'dev-first','a'*64,1200)
        runner.reserve(self.c,'dev-second','b'*64,1200)
        with self.assertRaisesRegex(ValueError,'allowance'):runner.reserve(self.c,'dev-third','c'*64,1)
    def test_duplicate_and_restart_cannot_regenerate(self):
        runner.reserve(self.c,'dev-first','a'*64,1200)
        self.c.close();self.c=runner.database(runner.ROOT)
        for run_id,digest in [('dev-first','b'*64),('dev-second','a'*64)]:
            with self.assertRaises(sqlite3.IntegrityError):runner.reserve(self.c,run_id,digest,1200)
        self.assertEqual(self.c.execute('select count(*) from runs').fetchone()[0],1)

if __name__=='__main__':unittest.main()
