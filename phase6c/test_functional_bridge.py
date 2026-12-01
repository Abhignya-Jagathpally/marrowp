import unittest
import numpy as np
import pandas as pd
from functional_bridge import frozen_scores,validate_table,infer,inventory
class Tests(unittest.TestCase):
 def test_rank(self):
  s={'genes':['A','B','C'],'coefficients':[1,0,-1],'intercept':0}; e=pd.DataFrame({'x':[10,0,0],'y':[0,0,10]},index=s['genes']); x,z=frozen_scores(e,s); np.testing.assert_allclose(x,[.375,-.375]); self.assertEqual(list(z),[2,2]); self.assertRaises(ValueError,frozen_scores,e.drop('B'),s)
 def test_patient(self):
  t=pd.DataFrame({'sample_id':['s1','s2'],'patient_id':['p','p'],'drug':['bortezomib']*2,'response_auc':[.1,.2],'source':['x']*2,'approved':['yes']*2}); self.assertRaises(ValueError,validate_table,t); t.loc[1,'patient_id']='q'; np.testing.assert_allclose(validate_table(t),[.1,.2])
 def test_permutation(self):
  x=np.arange(10); r=infer(x,x,nperm=999,nboot=100); self.assertAlmostEqual(r['spearman'],1); self.assertLess(r['p_one_sided_permutation'],.05); self.assertRaises(ValueError,infer,x,np.ones(10),nperm=10,nboot=10)
 def test_inventory(self):
  class Fake:
   def getChildren(self,p,includeTypes): return [{'id':'syn2','name':'folder','type':'folder'}] if p=='syn1' else [{'id':'syn3','name':'a.csv','type':'file'}]
  self.assertEqual(len(inventory(Fake(),['syn1'])),2)
if __name__=='__main__': unittest.main()
