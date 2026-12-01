import unittest
import pandas as pd
from bridge import FrozenScorer,evaluate,load_program
class Tests(unittest.TestCase):
    def test_lock(self):
        g,w=load_program(); self.assertEqual((len(g),len(w)),(292,9))
    def test_rank(self):
        s=FrozenScorer(['a','b','c'],pd.Series({'a':1,'b':-1})); r,_=s.score(pd.DataFrame({'x':[3,1,2]},index=['a','b','c']));self.assertAlmostEqual(r.score.iloc[0],.25)
    def test_missing(self):
        with self.assertRaises(ValueError): FrozenScorer(['a','b'],pd.Series({'a':1})).score(pd.DataFrame({'x':[1]},index=['a']))
    def test_duplicate_patient(self):
        s=pd.DataFrame({'sample_id':['a','b'],'score':[0,1]}); r=pd.DataFrame({'sample_id':['a','b'],'patient_id':['x','x'],'include':['true']*2,'outcome':['0','1'],'source':['paper']*2,'reviewer':['reviewer']*2,'reason':['']*2})
        with self.assertRaisesRegex(ValueError,'One verified'): evaluate(s,r,'clinical')
    def test_functional(self):
        ids=list('abcdef');s=pd.DataFrame({'sample_id':ids,'score':range(6)});r=pd.DataFrame({'sample_id':ids,'patient_id':ids,'include':['true']*6,'outcome':[str(i/5) for i in range(6)],'source':['paper']*6,'reviewer':['r']*6,'reason':['']*6}); z,_=evaluate(s,r,'functional',99,20);self.assertAlmostEqual(z['estimate'],1)
if __name__=='__main__':unittest.main()
