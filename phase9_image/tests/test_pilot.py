import sys,tempfile,json,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pilot import PilotWindows,WatershedNuclei,ImagePilot,ReviewAudit,match_points
import numpy as np,pandas as pd

CFG=dict(seed=7,window_um=32,halo_um=8,per_stratum=1,match_um=3,pilot_slides=['dev'],watershed=dict(sigma_um=.7,min_area_um2=4,min_peak_um=2.5,foreground_threshold=.15))
class TestPilot(unittest.TestCase):
    def test_windows_deterministic(self):
        x=np.random.default_rng(3).random((128,128));a=PilotWindows(CFG).select(x,1);b=PilotWindows(CFG).select(x,1);self.assertEqual(a,b);self.assertEqual(len(a[0]),4)
    def test_nuclei(self):
        y,x=np.indices((64,64)); z=(((x-20)**2+(y-20)**2<36)|((x-42)**2+(y-42)**2<36)).astype(float);self.assertEqual(WatershedNuclei(CFG['watershed']).predict(z,1).max(),2)
    def test_match_one_to_one(self):
        self.assertEqual(match_points(np.array([[0.,0.],[1,0]]),np.array([[0.,0.]]),3),1)
        self.assertEqual(match_points(np.empty((0,2)),np.array([[0.,0.]]),3),0)
        self.assertEqual(match_points(np.array([[0.,0.]]),np.array([[100.,0.]]),3),0)
    def test_pilot_and_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp);y,x=np.indices((128,128));z=((x%16-8)**2+(y%16-8)**2<16).astype(np.float32);np.save(t/'image.npy',z);(t/'manifest.json').write_text(json.dumps([dict(slide='dev',image='image.npy',pixel_um=1,origin_um=[0,0],matrix='MUST_NOT_OPEN',cells='MUST_NOT_OPEN')]))
            out=t/'pilot';ImagePilot(CFG,'watershed').run(t/'manifest.json',out);w=pd.read_csv(out/'windows.csv');p=pd.read_csv(out/'predicted_points.csv');self.assertEqual(len(w),4);self.assertGreater(len(p),0)
            review=pd.read_csv(out/'review_template.csv');review['reviewer']='fixture';review['reviewed']=True;review['disposition']='include';review['n_manual']=review.window_id.map(p.groupby('window_id').size()).fillna(0).astype(int);review.to_csv(t/'review.csv',index=False);p[['window_id','point_id','x_px','y_px']].to_csv(t/'manual.csv',index=False);ReviewAudit().run(out,t/'review.csv',t/'manual.csv',t/'reviewed');self.assertEqual(pd.read_csv(t/'reviewed/slide_metrics.csv').f1.iloc[0],1)
            review['reviewed']=False;review.to_csv(t/'review.csv',index=False)
            with self.assertRaises(ValueError): ReviewAudit().run(out,t/'review.csv',t/'manual.csv',t/'invalid')
if __name__=='__main__':unittest.main()
