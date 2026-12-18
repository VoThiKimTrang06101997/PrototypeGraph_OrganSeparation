"""Command-line entry point for the multi-structure PrototypeGraph experiment."""

import argparse
from pathlib import Path

from organsep.multi_config import VARIANTS, config, read
from organsep.multi_data import prepare, render


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=[
            "prepare",
            "render",
            "teacher",
            "cache",
            "student",
            "diffusion",
            "select",
            "test",
            "infer",
            "ablations",
            "compare",
            "all",
        ],
    )
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--variant", choices=sorted(VARIANTS), default="full")
    p.add_argument("--split", choices=["val", "test", "unseen"], default="val")
    p.add_argument("--index", default=0, type=int)
    p.add_argument(
        "--input",
        type=Path,
        help="Optional NPZ containing calibrated mixed line integrals",
    )
    p.add_argument(
        "--stop-after",
        type=int,
        help="Stop training after N committed steps for a recovery test",
    )
    a = p.parse_args()
    c = config(read(a.config))
    print(f"{a.stage} | {c.k} layers | {c.device} | {c.run}", flush=True)
    if a.stage == "prepare":
        return prepare(c)
    if a.stage == "render":
        return render(c)
    from organsep.multi_eval import compare, select_model, test
    from organsep.multi_train import cache_teacher, train
    from organsep.multi_visual import infer

    if a.stage in ("teacher", "student", "diffusion"):
        return train(c, a.stage, a.variant, a.stop_after)
    if a.stage == "cache":
        return cache_teacher(c)
    if a.stage == "select":
        return select_model(c)
    if a.stage == "test":
        return test(c)
    if a.stage == "compare":
        return compare(c)
    if a.stage == "infer":
        return infer(c, a.split, a.index, a.input)
    if a.stage == "all":
        prepare(c)
        render(c)
        train(c, "teacher")
        cache_teacher(c)
        train(c, "student")
        train(c, "diffusion")
        select_model(c)
        infer(c, "val", 0, None)
        test(c)
    if a.stage in ("all", "ablations"):
        for name in c.variants:
            if name == "no_clip" and not c.clip:
                continue
            if name == "no_vision" and c.backbone == "cnn":
                continue
            train(c, "student", name)
            test(c, name)
        compare(c)


if __name__ == "__main__":
    main()
