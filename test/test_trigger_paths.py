#!/usr/bin/env python3
"""AnaProd/anaTupleDef.py store_trigger_paths: the HLT paths of triggers.yaml stored in the anaTuple.
A path a data file lacks is stored as false; a path an MC file lacks stops the production (signals
pass no trigger preselection, so nothing else would notice). Needs ROOT: run inside the analysis
environment (source env.sh).
"""

import os
import sys
import unittest

import pytest

pytestmark = pytest.mark.needs_root

ana_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ana_path not in sys.path:
    sys.path.insert(0, ana_path)
os.environ.setdefault("ANALYSIS_PATH", ana_path)

import ROOT  # noqa: E402

from AnaProd.anaTupleDef import store_trigger_paths  # noqa: E402

TRIGGERS = {
    "singleMu": {"path": ["HLT_IsoMu24"]},
    "singleEle": {
        "path": ["HLT_Ele30"],
        "path_MC": ["HLT_Ele30_MC"],
        "path_data": ["HLT_Ele30_data"],
    },
    "again": {"path": ["HLT_IsoMu24"]},
}


def frame(*present):
    df = ROOT.RDataFrame(2)
    for path in present:
        df = df.Define(path, "true")
    return df


class StoreTriggerPaths(unittest.TestCase):
    def test_data_missing_path_is_false(self):
        df, paths = store_trigger_paths(frame("HLT_IsoMu24"), TRIGGERS, True)
        self.assertEqual(paths, ["HLT_IsoMu24", "HLT_Ele30", "HLT_Ele30_data"])
        values = df.AsNumpy(paths)
        self.assertTrue(all(values["HLT_IsoMu24"]))
        self.assertFalse(any(values["HLT_Ele30"]))
        self.assertFalse(any(values["HLT_Ele30_data"]))
        self.assertFalse(df.HasColumn("HLT_Ele30_MC"))

    def test_mc_missing_path_raises(self):
        # `path` is the form every triggers.yaml of the analysis uses.
        with self.assertRaisesRegex(RuntimeError, "HLT_IsoMu24 is not in the input"):
            store_trigger_paths(frame("HLT_Ele30", "HLT_Ele30_MC"), TRIGGERS, False)
        with self.assertRaisesRegex(RuntimeError, "HLT_Ele30_MC is not in the input"):
            store_trigger_paths(frame("HLT_IsoMu24", "HLT_Ele30"), TRIGGERS, False)

    def test_mc_complete(self):
        df, paths = store_trigger_paths(
            frame("HLT_IsoMu24", "HLT_Ele30", "HLT_Ele30_MC"), TRIGGERS, False
        )
        self.assertEqual(paths, ["HLT_IsoMu24", "HLT_Ele30", "HLT_Ele30_MC"])
        self.assertFalse(df.HasColumn("HLT_Ele30_data"))


if __name__ == "__main__":
    unittest.main()
