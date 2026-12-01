import unittest
import pandas as pd
from paired_program import PairedProgram
class Tests(unittest.TestCase):
 def setUp(self):
  self.p=PairedProgram(['A','B','C']);self.m=pd.DataFrame({'a':[1,3,2],'b':[3,1,2],'c':[1,3,2],'d':[3,1,2]},index=['A','B','C']);self.r=pd.DataFrame({'sample':list('abcd'),'study':['X']*4,'lineage':['L1','L1','L2','L2'],'condition':['WT','BTZ_R']*2,'approved':['true']*4,'source':['review']*4})
 def test_program(self):
  e=self.p.contrasts(self.m,self.r);self.assertEqual(self.p.discover(e)['weights'],{'A':1,'B':-1});v=e.rename(index={'L1':'L3','L2':'L4'});self.assertTrue((self.p.validate(v,self.p.discover(e)).mean_signed_rank_gain==.5).all())
 def test_missing(self):
  with self.assertRaises(ValueError):self.p.contrasts(self.m.drop('A'),self.r)
 def test_overlap(self):
  e=self.p.contrasts(self.m,self.r)
  with self.assertRaises(ValueError):self.p.validate(e,self.p.discover(e))
 def test_review(self):
  self.r.loc[0,'approved']='false'
  with self.assertRaises(ValueError):self.p.contrasts(self.m,self.r)
