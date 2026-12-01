import unittest
import torch
from marrow.multiscale.contrastive import PairedAlignment


class TestAlignment(unittest.TestCase):
    def test_gradients_and_image_only(self):
        torch.manual_seed(7)
        model = PairedAlignment(8,5,12,3)
        x,y = torch.randn(6,3,8),torch.randn(6,3,5)
        p = torch.tensor([0,0,1,1,2,2])
        loss = model(x,y,p)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(model.context(x).shape,(6,36))
        self.assertTrue(all(torch.isfinite(v.grad).all() for v in model.parameters()))

    def test_single_patient_rejected(self):
        model = PairedAlignment(8,5,12,3)
        with self.assertRaises(ValueError):
            model(torch.randn(3,3,8),torch.randn(3,3,5),torch.zeros(3,dtype=torch.long))
