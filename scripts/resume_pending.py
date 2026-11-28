"""Finish jobs that were submitted but whose results were never saved (no resubmission).

  python scripts/resume_pending.py            # data/raw/pending and data/raw/pilot/pending
  python scripts/resume_pending.py iqm_garnet # only these devices (leave jobs another
                                              # process is still waiting on alone)
"""

from __future__ import annotations

import json
import sys
import warnings

from qbench.backends import REPO_ROOT, get_adapter, load_devices
from qbench.circuits import load_config
from qbench.run import RAW_DIR, resume_pending

warnings.filterwarnings("ignore", category=DeprecationWarning)


def main(devices: list[str]) -> int:
    exp, devs = load_config(REPO_ROOT / "config" / "experiment.yaml"), load_devices()
    pending = sorted(RAW_DIR.rglob("pending/*.json"))
    if not pending:
        print("no pending jobs")
    for path in pending:
        device = json.loads(path.read_text())["device_id"]
        if devices and device not in devices:
            continue
        out = resume_pending(get_adapter(device, devs, exp), path)
        print(f"{path.name} -> {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
