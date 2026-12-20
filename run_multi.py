"""MultiOrgan117 experiment entry point. Use --config with an immutable run directory."""

import argparse
from pathlib import Path

from organsep.multi_config import VARIANTS, config, read
from organsep.multi_data import prepare, render
from organsep.multi_latent import PARENTS
from organsep.multi_plan import experiment_plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=[
            "plan",
            "prepare",
            "render",
            "audit",
            "teacher",
            "cache",
            "student",
            *PARENTS,
            "select",
            "test",
            "calibrate",
            "infer",
            "ablations",
            "compare",
            "robustness",
            "external",
            "prompt-study",
            "geometry",
            "profile",
            "ensemble",
            "all",
        ],
    )
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--variant", choices=sorted(VARIANTS | set(PARENTS)), default=None)
    p.add_argument(
        "--input",
        type=Path,
        help="Mixed NPZ for infer, external study CSV or planar points CSV",
    )
    p.add_argument(
        "--prompts",
        type=Path,
        help="Optional detector point/region/verified absence JSON",
    )
    p.add_argument("--split", choices=["val", "test", "unseen"], default="val")
    p.add_argument("--index", type=int, default=0)
    p.add_argument(
        "--stop-after",
        type=int,
        help="End this training invocation after N committed steps",
    )
    a = p.parse_args()
    c = config(read(a.config))
    stage = a.stage
    print(f"{stage} | {c.k} layers | {c.device} | {c.run}", flush=True)
    if stage == "plan":
        return experiment_plan(c)
    if stage == "prepare":
        return prepare(c)
    if stage == "render":
        return render(c)
    from organsep.multi_benchmark import (
        audit,
        external,
        homography,
        profile,
        robustness,
    )
    from organsep.multi_calibration import calibrate, ensemble
    from organsep.multi_eval import compare, locked, select_model, test
    from organsep.multi_train import cache_teacher, train
    from organsep.multi_visual import infer

    if stage in ("teacher", "student", *PARENTS):
        if stage == "student" and a.variant in PARENTS:
            p.error("Use a generative stage by name")
        return train(c, stage, a.variant or "full", a.stop_after)
    if stage == "cache":
        return cache_teacher(c)
    if stage == "select":
        return select_model(c)
    if stage == "test":
        return test(c, a.variant)
    if stage == "compare":
        return compare(c)
    if stage == "calibrate":
        return calibrate(c, a.variant)
    if stage == "audit":
        return audit(c)
    if stage == "profile":
        return profile(c, a.variant or locked(c))
    if stage == "ensemble":
        return ensemble(c)
    if stage == "robustness":
        return robustness(c)
    if stage == "prompt-study":
        from organsep.multi_benchmark import prompt_study

        if not a.input:
            p.error("Provide views with user cues in a JSON list")
        return prompt_study(c, a.input, a.variant or "full")
    if stage in ("geometry", "external"):
        if not a.input:
            p.error("Provide a CSV file via --input")
        return (external if stage == "external" else homography)(c, a.input)
    if stage == "infer":
        return infer(c, a.split, a.index, a.input, a.prompts)
    if stage == "all":
        prepare(c)
        audit(c)
        render(c)
        train(c, "teacher")
        cache_teacher(c)
        train(c, "student")
        train(c, "diffusion")
        if c.latent:
            train(c, "latent")
        select_model(c)
        calibrate(c)
        infer(c, "val", 0, None)
        test(c)
    if stage in ("all", "ablations"):
        locked(c)
        for row in experiment_plan(c):
            name = row["name"]
            if not row["requested"] or name == "full":
                continue
            if row["reuse"]:
                print("Identical configuration", name, "see", row["reuse"])
                continue
            train(c, "student", name)
            test(c, name)
            if name in ("B7", "F3", "F4", "KD0", "KD6"):
                calibrate(c, name)
            if name == "B9" and c.latent:
                train(c, "B11")
                test(c, "B11")
        compare(c)


if __name__ == "__main__":
    main()
