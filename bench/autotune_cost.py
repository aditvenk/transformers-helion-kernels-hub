"""First-use cost of runtime autotuning, per model, from the logs of runs with HELION_HUB_LOG=1:
the kernel shapes autotuned and the seconds each took (``[helion-hub] autotuned <kernel> at
<effort> in <s>s``).  Logs are split into runs by bench/run_matrix.sh's ``=== <model> <mode>
effort=<effort>`` lines.

  python bench/autotune_cost.py results/matrix_quick.log [more logs] > results/autotune_cost.json
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict

RUN = re.compile(r"^=== (\S+) helion effort=(\w+)")
TUNED = re.compile(r"\[helion-hub\] autotuned (\S+) at (\w+) in ([0-9.]+)s")


def main() -> None:
    cost = defaultdict(lambda: {"shapes": 0, "seconds": 0.0, "by_kernel": defaultdict(lambda: [0, 0.0])})
    for path in sys.argv[1:]:
        model = None
        for line in open(path, errors="replace"):
            if m := RUN.match(line):
                model = m.group(1) if m.group(2) != "none" else None
            elif model and (m := TUNED.search(line)):
                c = cost[model]
                c["shapes"] += 1
                c["seconds"] += float(m.group(3))
                c["by_kernel"][m.group(1)][0] += 1
                c["by_kernel"][m.group(1)][1] += float(m.group(3))
    print(json.dumps({k: {"shapes": v["shapes"], "seconds": round(v["seconds"], 1),
                          "by_kernel": {n: {"shapes": a, "seconds": round(b, 1)} for n, (a, b) in v["by_kernel"].items()}}
                      for k, v in cost.items()}, indent=1))


if __name__ == "__main__":
    main()
