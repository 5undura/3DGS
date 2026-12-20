"""Fail CI when more tests are skipped than expected (a missing dependency silently skips whole files).

usage: python scripts/skip_cap.py junit.xml MAX_SKIPPED [MIN_PASSED]

A module-level importorskip counts as ONE skip for a whole file in junit, so MIN_PASSED is the guard that catches a
dependency silently dropping a file of tests (review 12-18).
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET


def main(argv: list[str]) -> int:
    path, cap = argv[0], int(argv[1])
    min_passed = int(argv[2]) if len(argv) > 2 else 0
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    skipped = sum(int(s.get("skipped", 0)) for s in suites)
    bad = sum(int(s.get("failures", 0)) + int(s.get("errors", 0)) for s in suites)
    passed = sum(int(s.get("tests", 0)) for s in suites) - skipped - bad
    print(f"skipped {skipped} (cap {cap}), passed {passed} (min {min_passed})")
    if skipped > cap or passed < min_passed:
        for case in root.iter("testcase"):
            sk = case.find("skipped")
            if sk is not None:
                print(f"  {case.get('classname')}::{case.get('name')}: {sk.get('message', '')}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
