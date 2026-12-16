"""Run with python -m unittest -v."""
import unittest
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from pipeline import (local_stats, Settings, pipeline, read, cleanup, flatten,
                      auto_window,clahe,homomorphic,gray_image,sauvola)
from evaluate import scores
from dataset import sample

class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.a = np.random.default_rng(7).integers(0,256,(33,57),dtype=np.uint8)

    def test_integrals_match_direct_windows(self):
        for n in (3,15,41):
            m,s = local_stats(self.a,n)
            z = np.pad(self.a,n//2,mode="reflect")
            for y,x in [(0,0),(3,7),(32,56),(16,13)]:
                patch = z[y:y+n,x:x+n]
                self.assertAlmostEqual(m[y,x],patch.mean())
                self.assertAlmostEqual(s[y,x],patch.std())

    def test_flat_page_no_text(self):
        for v in (0,100,255):
            stages,info = pipeline(np.full((63,101),v,'uint8'))
            self.assertEqual(info["components"],0)
            self.assertTrue((stages["final"]==255).all())

    def test_connected_area(self):
        a = np.eye(4,dtype=bool)
        a[3,0] = True
        mask,info = cleanup(a,Settings())
        self.assertEqual(mask.sum(),4)
        self.assertEqual(info["removed"],1)

    def test_closing_envelope(self):
        bg,_ = flatten(self.a,9)
        np.testing.assert_array_equal(bg,ndi.grey_closing(self.a,size=(9,9)))
        self.assertTrue((bg>=self.a).all())

    def test_clahe_single_tile(self):
        a = np.arange(256,dtype='uint8').reshape(16,16)
        expected = np.rint((a.astype(float)+1)*255/256).astype('uint8')
        np.testing.assert_array_equal(clahe(a,16,1.5),expected)

    def test_identity_frequency_gain(self):
        np.testing.assert_array_equal(homomorphic(self.a,Settings(low=1,high=1)),self.a)

    def test_binary_and_size(self):
        st,info = pipeline(self.a)
        self.assertTrue(all(v.shape==self.a.shape for v in st.values()))
        self.assertTrue(set(np.unique(st["final"])) <= {0,255})
        self.assertEqual(info["window"]%2,1)

    def test_known_metrics(self):
        r = scores(np.array([1,1,0],bool),np.array([0,1,1],bool))
        self.assertAlmostEqual(r["f1"],.5)
        self.assertAlmostEqual(r["iou"],1/3)

    def test_invalid_parameter(self):
        for kw in [dict(median=2),dict(window=4),dict(k=-.1),dict(tile=0)]:
            with self.assertRaises(ValueError):
                Settings(**kw)

    def test_long_side(self):
        self.assertEqual(gray_image(self.a,Settings(limit=40)).shape,(23,40))

    def test_shadow_regression(self):
        a,_,truth = sample(6)
        st,_ = pipeline(a)
        self.assertGreater(scores(st['final']==0,truth)['f1'],.75)
        self.assertLess(scores(st['otsu']==0,truth)['f1'],.5)

if __name__=="__main__":
    unittest.main()
