"""Offline checks using recorded board responses, including failure paths."""
import unittest
import run

class Checks(unittest.TestCase):
    def setUp(self):
        self.log=run.ROOT/'evidence/bench.log'
        self.a,self.b=[line.split(' ',1)[1] for line in self.log.read_text().splitlines()[5:7]]

    def test_capture(self):
        rows=run.audit(self.log)
        self.assertEqual([r['mode'] for r in rows],['int8',*run.NAMES])
        self.assertEqual(rows[0]['kind'],'120s')
        self.assertTrue(all(r['kind']=='short' for r in rows[1:]))

    def test_reject(self):
        for key,value in [('status','cancel'),('elapsed_us','119000000'),('samples','228000'),
                          ('pcm_crc','deadbeef'),('max_tail_us','66000'),('invokes','0')]:
            with self.subTest(field=key):
                broken=self.b.replace(key+'='+run.fields(self.b)[key],key+'='+value)
                with self.assertRaises(ValueError):
                    run.check(self.a,broken)

    def test_schedule(self):
        seq=list(run.schedule(list(range(7)),3))
        self.assertEqual(seq[:7],seq[7:14][::-1])
        self.assertEqual(sorted(seq[14:]),list(range(7)))

if __name__=='__main__':
    unittest.main()
