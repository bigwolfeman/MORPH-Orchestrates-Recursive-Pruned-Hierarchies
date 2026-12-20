"""Numerical checks for exclusion of whole matched blocks and prompt resampling."""
from pathlib import Path
import unittest
from omegaconf import OmegaConf
from .measure import summarize


class TimingSummary(unittest.TestCase):
    def setUp(self):
        self.cfg = OmegaConf.load(Path(__file__).with_name("timing.yaml"))
        self.cfg.outputs = [256]
        self.names = ["flat14", "twice_learned"]
        self.records = []
        for i in range(12):
            for j in range(3):
                for arm,k in enumerate(self.names):
                    v = (10 if arm == 0 else 8) + i + j
                    self.records.append(dict(key=k,prompt=i,n=256,rep=j,stamp=100*i+10*j+4*arm,
                                             wall_ms=v,first_ms=v,decode_ms=v,device_ms=v,
                                             cache_bytes=v,ms_per_token=v))

    def test_paired_unit(self):
        got = summarize(self.cfg,self.names,self.records,[0])["256"]
        self.assertEqual(got["retained"],35)
        self.assertEqual(got["ms_per_token"]["flat_minus_twice_learned"],[2.,2.,2.])
        self.assertAlmostEqual(got["ms_per_token"]["mean"]["flat14"],16.5+0.5/12)

    def test_insufficient_and_duplicate(self):
        pauses = [100*i+10*j for i in range(5) for j in range(3)]
        got = summarize(self.cfg,self.names,self.records,pauses)["256"]
        self.assertEqual(got["prompts"],list(range(5,12)))
        self.assertFalse(got["valid"])
        with self.assertRaisesRegex(ValueError,"incomplete timing"):
            summarize(self.cfg,self.names,self.records+[self.records[0]])
