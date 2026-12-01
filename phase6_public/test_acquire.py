import gzip,tempfile,unittest
from pathlib import Path
from acquire import root,sample_metadata,preview,validate
class Tests(unittest.TestCase):
 def test_root(self): self.assertTrue(root('GSE160572').endswith('/GSE160nnn/GSE160572'))
 def test_samples(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'a.gz'
   with gzip.open(p,'wt') as f: f.write('^SERIES = GSE1\n^SAMPLE = GSM1\n!Sample_title = WT\n!Sample_characteristics_ch1 = cell line: A\n^SAMPLE = GSM2\n!Sample_title = Resistant\n')
   validate(p); r=sample_metadata(p);self.assertEqual([x['gsm'] for x in r],['GSM1','GSM2']);self.assertEqual(r[0]['fields']['!Sample_title'],['WT'])
 def test_preview(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'a.gz'
   with gzip.open(p,'wt') as f:f.write('!Series_title = X\n!series_matrix_table_begin\nID_REF\tGSM1\nA\t1\nB\t2\n')
   self.assertEqual(preview(p),['ID_REF\tGSM1','A\t1','B\t2'])
 def test_truncation(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'a.gz';p.write_bytes(gzip.compress(b'hello')[:-4])
   with self.assertRaises(EOFError):validate(p)
if __name__=='__main__': unittest.main()
