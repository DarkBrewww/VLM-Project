"""RQ1 runner (SPEC R1.1, R1.4): scripts/run_pope.py with all seven conditions by default.

A thin wrapper over run_pope.main: --conditions defaults to the `rq1` preset (original, gray, blur_low,
blur_high, shuffle4, random_image, no_image) and --out to results/<model>/rq1/rows.csv; every other option,
the outputs (rows.csv, rows.meta.json, rows.log), resume behaviour and exit codes are run_pope's.

    .venv/Scripts/python scripts/run_rq1.py --model qwen --manifest pope_full_9000
    .venv/Scripts/python scripts/run_rq1.py --model qwen --manifest pope_analysis_1500 --limit 10 \\
        --out checks/qwen_rq1_10/rows.csv
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_pope  # noqa: E402

SCRIPT = "scripts/run_rq1.py"
RQ1_CONDITIONS = "rq1"
RQ1_EXPERIMENT = "rq1"


def main(argv: Sequence[str] | None = None, **kwargs: Any) -> int:
    """run_pope.main with the RQ1 defaults; kwargs (loader, dataset, pool_manifest) are passed through."""
    return run_pope.main(argv, script=SCRIPT, default_conditions=RQ1_CONDITIONS, experiment=RQ1_EXPERIMENT,
                         **kwargs)


if __name__ == "__main__":
    sys.exit(main())
