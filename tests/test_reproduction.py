"""Small checks requiring no provider files or model weights."""
import unittest
import numpy as np
import pandas as pd
from dataset.paper import DATA,origins
from exp.paper import summarize

class Reproduction(unittest.TestCase):
    def test_table(self):
        sites=pd.read_csv(DATA/'sites.csv')
        self.assertEqual(len(sites),216)
        table=summarize(sites)
        self.assertEqual(len(table),96)
        self.assertLess(table.max_abs_delta.max(),1e-10)

    def test_gaps(self):
        d=dict(cal=96,p=np.zeros(500),ok=np.ones(500,bool),time=np.arange(500))
        d['time'][220:]+=96
        d['ok'][340]=False
        starts=origins(d,16)
        self.assertFalse(((starts-96<220)&(starts+15>=220)).any())
        self.assertFalse(((starts-96<=340)&(starts+15>=340)).any())
        self.assertIn(96,starts)
