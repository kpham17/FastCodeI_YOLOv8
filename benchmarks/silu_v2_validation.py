"""Run the unchanged P0/P1 comparisons to completion and collect numerical failures."""

import re
import sys
from pathlib import Path


def main():
    mode = sys.argv.pop(1) if len(sys.argv) > 1 else ""
    if mode not in {"p0", "p1"}:
        raise SystemExit("usage: silu_v2_validation.py {p0|p1} <reference arguments>")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    if mode == "p0":
        import yolov8s_p0_reference as reference

        compare_name, failure = "compare", r" exceeded atol=[^,]+, rtol=\S+$"
    else:
        import yolov8s_p1_reference as reference

        compare_name, failure = "_compare", r" failed atol=[^,]+, rtol=\S+$"
    compare = getattr(reference, compare_name)
    failures = []

    def collect(*args, **kwargs):
        try:
            compare(*args, **kwargs)
        except ValueError as error:
            if not re.search(failure, str(error)):
                raise
            failures.append(str(error))

    setattr(reference, compare_name, collect)
    reference.main()
    print(f"Completed {mode.upper()} validation, failed tensor comparisons={len(failures)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
