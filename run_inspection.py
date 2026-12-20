"""Inspect cached model outputs without modifying training checkpoints or the selected model."""

import argparse
import re
from pathlib import Path

from organsep.multi_config import read
from run_contours import open_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["branches", "thresholds"])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--tag", default="edges01")
    p.add_argument("--local", type=Path, default=Path("./inspection_cache"))
    p.add_argument("--semantic", type=Path)
    p.add_argument("--labels", default="heart")
    p.add_argument("--all-labels", action="store_true")
    p.add_argument("--all-steps", action="store_true")
    a = p.parse_args()
    if not re.fullmatch(r"[\w-]+", a.tag):
        p.error("Enter a simple tag")
    run = a.run.resolve()
    root = run / "results" / "inspection" / a.tag
    if a.command == "branches":
        from organsep.branch_views import report

        info = read(run / "results" / "last_inference.json")
        folder = run / "results" / "inference" / Path(info["path"]).name
        if info != read(folder / "inference.json"):
            raise ValueError("Inconsistent last prediction metadata")
        labels = [q.strip() for q in a.labels.split(",") if q.strip()]
        c = open_run(run, a.local, semantic=a.semantic) if a.all_steps else None
        return report(run, folder, root, labels, a.all_labels, c)
    from organsep.support_study import study

    study(open_run(run, a.local, semantic=a.semantic), root)


if __name__ == "__main__":
    main()
