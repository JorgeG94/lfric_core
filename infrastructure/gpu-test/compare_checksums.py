#!/usr/bin/env python3
##############################################################################
# (c) Crown copyright 2026 Met Office. All rights reserved.
# The file LICENCE, distributed with this code, contains details of the terms
# under which the code may be used.
##############################################################################
"""
Compares two LFRic checksum files, allowing for rounding.

A GPU adds numbers up in a different order from a CPU and may fuse multiply
and add, so the last few digits can differ.
"""
import math
import struct
import sys

# Used if no other tolerance follows the two files on the command line.
TOLERANCE = 1.0e-12


def read(path):
    """
    :param path: checksum file, with lines like "... name = 41EA5A1D7DA77EB3".
    :returns: the 64-bit real value for each name.
    """
    values = {}
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            name, _, digits = line.rpartition("=")
            values[name.strip()] = struct.unpack(
                ">d", bytes.fromhex(digits.strip().zfill(16)))[0]
    return values


def main():
    """ Prints each difference and fails if any is too large. """
    expected, found = read(sys.argv[1]), read(sys.argv[2])
    tolerance = float(sys.argv[3]) if len(sys.argv) > 3 else TOLERANCE
    passed = bool(expected) and expected.keys() == found.keys()
    for name in expected.keys() & found.keys():
        first, second = expected[name], found[name]
        difference = abs(second - first) / abs(first) if first else abs(second)
        # Written so that NaN fails.
        passed = passed and math.isfinite(first) and difference <= tolerance
        print(f"{name}: CPU {first!r}, GPU {second!r}, "
              f"relative difference {difference:.1e}")
    print("PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)


main()
