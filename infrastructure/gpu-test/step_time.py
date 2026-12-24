##############################################################################
# (c) Crown copyright 2026 Met Office. All rights reserved.
# The file LICENCE, distributed with this code, contains details of the terms
# under which the code may be used.
##############################################################################
"""
Prints the time that simple_diffusion takes for one time step, from the times
that LFRic puts at the start of each line of its log.
"""
import datetime
import re
import statistics
import sys

# The first steps still copy tables to the GPU.
SKIP = 10


def main():
    """ Reads the log file named on the command line. """
    starts = []
    with open(sys.argv[1], encoding="utf-8") as log:
        for line in log:
            if "Calculating diffusion" in line:
                stamp = re.match(r"\d{14}\.\d{3}", line)[0]
                starts.append(
                    datetime.datetime.strptime(stamp, "%Y%m%d%H%M%S.%f"))
    if len(starts) < SKIP + 11:
        sys.exit("too few time steps")
    starts = starts[SKIP:]
    steps = len(starts) - 1
    # The clock has a resolution of 1 ms, so use the mean over many steps, and
    # those of tenths of the run to show how steady it is.
    size = steps // 10
    means = [(starts[i + size] - starts[i]).total_seconds() * 1000 / size
             for i in range(0, size * 10, size)]
    mean = (starts[-1] - starts[0]).total_seconds() * 1000 / steps
    print(f"{mean:9.3f} ms per time step "
          f"(median of tenths {statistics.median(means):.3f}, "
          f"range {min(means):.3f} to {max(means):.3f})")


main()
