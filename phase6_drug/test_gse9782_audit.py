import gzip, tempfile, unittest
from pathlib import Path
from gse9782_audit import parse,audit
class AuditTests(unittest.TestCase):
    def fixture(self,p,platform='GPL96',response='PR',end=True):
        lines=['!Sample_title\t"MPR1"','!Sample_geo_accession\t"GSM1"','!Sample_characteristics_ch1\t"studyCode = 39"','!Sample_characteristics_ch1\t"treatment = PS341"',f'!Sample_characteristics_ch1\t"PGx_Response = {response}"','!Sample_characteristics_ch1\t"PGx_Responder = R"','!series_matrix_table_begin','"ID_REF"\t"GSM1"','"100_at"\t123.4']
        if end: lines.append('!series_matrix_table_end')
        with gzip.open(p,'wt') as f:f.write('\n'.join(lines)+'\n')
        return parse(p,platform)[0]
    def test_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.fixture(Path(d)/'a.gz'); b=self.fixture(Path(d)/'b.gz','GPL97'); rows,counts=audit(a+b)
            self.assertEqual(len(rows),1); self.assertEqual(counts[0]['unique_sample_titles'],1); self.assertEqual(rows[0]['review_flags'],'')
    def test_conflict(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.fixture(Path(d)/'a.gz'); b=self.fixture(Path(d)/'b.gz','GPL97','PD'); rows,counts=audit(a+b)
            self.assertIn('conflicting_pgx_response',rows[0]['review_flags']); self.assertEqual(counts,[])
    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): self.fixture(Path(d)/'a.gz',end=False)
if __name__=='__main__': unittest.main()
