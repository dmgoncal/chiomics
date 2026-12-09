"""Glycosylation experiments of thesis Chapter 8 (CPTAC PDAC).

  e0       data characterisation and glyco representations
  e1       redundancy: how much glycosylation the routine omics predict
  e2       augmentation and attribution for outcome (OS, pN+, LVI)
  e3       paired tumour-vs-normal candidate screen
  e4       frozen pan-CPTAC XVAE as context
  figures  chapter figures from the e1-e4 tables

  python -m experiments.glyco.run --stage e1 --n-jobs 8

e3 reads the e1 and e2 tables, e4 the e1 and e2 splits; figures needs e1-e4.
"""

from __future__ import annotations

import argparse
from pathlib import Path

STAGES = ("e0", "e1", "e2", "e3", "e4", "figures")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--out-dir", default=None, help="Output root (default <outputs>/glyco)")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--limit-features", type=int, default=None,
                        help="e1: keep the first N features per representation (quick check)")
    parser.add_argument("--smoke", action="store_true",
                        help="e2/e4: two splits only (e4 also trains the backbone for 2 epochs)")
    parser.add_argument("--fetch-annotation", action="store_true",
                        help="e3: download the UniProt subcellular-location table if missing")
    args = parser.parse_args(argv)

    from chiomics.common.constants import base_output_dir

    out_root = Path(args.out_dir or Path(base_output_dir) / "glyco")
    if args.stage == "e0":
        from experiments.glyco import e0_characterize

        e0_characterize.run(out_root)
    elif args.stage == "e1":
        from experiments.glyco import e1_redundancy

        e1_redundancy.run(out_root, n_jobs=args.n_jobs, limit_features=args.limit_features)
    elif args.stage == "e2":
        from experiments.glyco import e2_augmentation

        e2_augmentation.run(out_root, n_jobs=args.n_jobs, smoke=args.smoke)
    elif args.stage == "e3":
        from experiments.glyco import e3_candidates

        e3_candidates.run(out_root, fetch_annotation=args.fetch_annotation)
    elif args.stage == "e4":
        from experiments.glyco import e4_frozen

        e4_frozen.run(out_root, n_jobs=args.n_jobs if args.n_jobs > 0 else 4, smoke=args.smoke)
    else:
        from experiments.glyco import figures

        figures.run(out_root)
    print(f"{args.stage} written to {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
