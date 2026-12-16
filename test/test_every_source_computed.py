#!/usr/bin/env python3
"""AnaProd/anaTupleDef.py check_every_source_computed: the anaTuple stores the NanoAOD inputs, so a
shape source of weights.yaml that is not computed downstream would get a tree without its shift.
Needs ROOT: run inside the analysis environment (source env.sh).
"""

import os
import sys
import types
import unittest

import pytest

pytestmark = pytest.mark.needs_root

ana_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ana_path not in sys.path:
    sys.path.insert(0, ana_path)
os.environ.setdefault("ANALYSIS_PATH", ana_path)

from AnaProd.anaTupleDef import check_every_source_computed  # noqa: E402

WEIGHTS = {"shape": {"JER": {}, "JMS": {}}}


def setup(compute):
    return types.SimpleNamespace(
        global_params={"kinematic_variations": {"compute": compute, "store": "consumed"}},
        weights_config=WEIGHTS,
    )


class EverySourceComputed(unittest.TestCase):
    def test_all_computed(self):
        check_every_source_computed(setup(["Central", "JER", "JMS"]))

    def test_missing_source_refused(self):
        with self.assertRaisesRegex(RuntimeError, r"\['JMS'\]"):
            check_every_source_computed(setup(["Central", "JER"]))

    def test_central_stored_refused(self):
        with self.assertRaisesRegex(RuntimeError, r"\['Central'\]"):
            check_every_source_computed(setup(["JER", "JMS"]))


if __name__ == "__main__":
    unittest.main()
