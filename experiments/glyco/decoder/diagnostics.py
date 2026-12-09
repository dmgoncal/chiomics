#!/usr/bin/env python3
"""Relative-abundance experiments of the factorized decoder (Chapter 8).

Six decoder configurations, the decoder given the lookup value as an input
(``aux_mean_prior``) and the classical sanity check, all on the same held-out
PDAC patients:

  baseline_ckpt_total     checkpoint on the total validation loss
  ckpt_value_r2           checkpoint on validation value R²
  aux_mean_prior          training-set (site, glycan) mean as a decoder input
  fusion_additive         additive fusion
  lr_3e4                  learning rate 3e-4
  no_context_recon        no context reconstruction loss
  low_detection_weight    detection weight 0.25
  sanity                  ridge and gradient boosting (``sanity.py``)

  python -m experiments.glyco.decoder.diagnostics
  python -m experiments.glyco.decoder.diagnostics --only sanity
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time


from experiments.glyco.decoder.config import DECODER_DIR

logger = logging.getLogger(__name__)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

ABLATIONS = {
    "sanity": {
        "script": "experiments.glyco.decoder.sanity",
        "args": ["--cohorts", "pdac", "--run-name", "diag_sanity"],
        "desc": "sklearn Ridge/GBM sanity check (no GlycoXVAE)",
    },
    "baseline_ckpt_total": {
        "script": "experiments.glyco.decoder.fit",
        "args": [
            "--cohorts", "pdac",
            "--run-name", "diag_baseline_ckpt_total",
            "--checkpoint-metric", "total",
            "--context-variational", "false",
        ],
        "desc": "Current defaults; checkpoint on combined val loss",
    },
    "ckpt_value_r2": {
        "script": "experiments.glyco.decoder.fit",
        "args": [
            "--cohorts", "pdac",
            "--run-name", "diag_ckpt_value_r2",
            "--checkpoint-metric", "value_r2",
            "--context-variational", "false",
        ],
        "desc": "Same arch; checkpoint / early-stop on val value R²",
    },
    "aux_mean_prior": {
        "script": "experiments.glyco.decoder.fit",
        "args": [
            "--cohorts", "pdac",
            "--run-name", "diag_aux_mean_prior",
            "--use-site-glycan-mean-prior", "true",
            "--checkpoint-metric", "value_r2",
            "--context-variational", "false",
        ],
        "desc": "Decoder gets fold-safe per-(site,glycan) mean prior",
    },
    "fusion_additive": {
        "script": "experiments.glyco.decoder.fit",
        "args": [
            "--cohorts", "pdac",
            "--run-name", "diag_fusion_additive",
            "--fusion-type", "additive",
            "--checkpoint-metric", "value_r2",
            "--context-variational", "false",
        ],
        "desc": "Additive fusion",
    },
    "lr_3e4": {
        "script": "experiments.glyco.decoder.fit",
        "args": [
            "--cohorts", "pdac",
            "--run-name", "diag_lr_3e4",
            "--learning-rate", "3e-4",
            "--checkpoint-metric", "value_r2",
            "--context-variational", "false",
        ],
        "desc": "Learning rate 3e-4 (default 4.3e-5)",
    },
    "no_context_recon": {
        "script": "experiments.glyco.decoder.fit",
        "args": [
            "--cohorts", "pdac",
            "--run-name", "diag_no_context_recon",
            "--context-recon-weight", "0",
            "--checkpoint-metric", "value_r2",
            "--context-variational", "false",
        ],
        "desc": "Disable context reconstruction loss",
    },
    "low_detection_weight": {
        "script": "experiments.glyco.decoder.fit",
        "args": [
            "--cohorts", "pdac",
            "--run-name", "diag_low_detection_weight",
            "--detection-weight", "0.25",
            "--checkpoint-metric", "value_r2",
            "--context-variational", "false",
        ],
        "desc": "Lower detection weight so value head is not drowned early",
    },
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run Gate 1 value-R² diagnostic ablations.")
    p.add_argument(
        "--only",
        type=str,
        default=None,
        help=f"Comma-separated subset of {{{','.join(ABLATIONS)}}}. Default: all.",
    )
    p.add_argument(
        "--extra",
        type=str,
        nargs=argparse.REMAINDER,
        default=[],
        help="Extra arguments passed to every fit run.",
    )
    p.add_argument("--results-dir", type=str, default=os.path.join(DECODER_DIR, "diag"))
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip a run if its results JSON already exists.",
    )
    return p.parse_args(argv)


def _run_one(name: str, cfg: dict, extra: list, results_dir: str) -> dict:
    run_name = None
    args = list(cfg["args"])
    for i, a in enumerate(args):
        if a == "--run-name" and i + 1 < len(args):
            run_name = args[i + 1]
            break
    # Always pin results into the diagnostics output dir (may differ from
    # GLYCO_RESULTS_DIR when that path is root-owned / not writable).
    args.extend(["--results-dir", results_dir])
    out_json = os.path.join(results_dir, f"{run_name}.json") if run_name else None

    cmd = [sys.executable, "-m", cfg["script"], *args]
    if extra and cfg["script"].endswith(".fit"):
        cleaned = [a for a in extra if a != "--"]
        cmd.extend(cleaned)
    logger.info("=== %s: %s ===", name, cfg["desc"])
    logger.info("CMD: %s", " ".join(cmd))
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=REPO_ROOT)
    elapsed = time.time() - t0
    summary = {
        "name": name,
        "desc": cfg["desc"],
        "exit_code": proc.returncode,
        "elapsed_sec": elapsed,
        "results_path": out_json,
    }
    if proc.returncode == 0 and out_json and os.path.exists(out_json):
        with open(out_json) as f:
            payload = json.load(f)
        if "verdict" in payload:
            summary["verdict"] = payload["verdict"]
            summary["test_value_r2"] = payload["verdict"].get("best_sklearn_r2")
            summary["baseline_mean_r2"] = payload["verdict"].get("per_site_glycan_mean_r2")
        else:
            test = payload.get("test", {})
            summary["test_value_r2"] = test.get("value_r2")
            summary["test_detection_auc"] = test.get("detection_auc")
            summary["history_summary"] = payload.get("history_summary")
    return summary


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args(argv)
    selected = list(ABLATIONS)
    if args.only:
        selected = [s.strip() for s in args.only.split(",") if s.strip()]
        unknown = [s for s in selected if s not in ABLATIONS]
        if unknown:
            raise SystemExit(f"Unknown ablation(s): {unknown}. Choose from {list(ABLATIONS)}")

    os.makedirs(args.results_dir, exist_ok=True)
    summaries = []
    for name in selected:
        cfg = ABLATIONS[name]
        run_name = None
        for i, a in enumerate(cfg["args"]):
            if a == "--run-name" and i + 1 < len(cfg["args"]):
                run_name = cfg["args"][i + 1]
                break
        out_json = os.path.join(args.results_dir, f"{run_name}.json") if run_name else None
        if args.skip_existing and out_json and os.path.exists(out_json):
            logger.info("Skipping %s (exists: %s)", name, out_json)
            with open(out_json) as f:
                payload = json.load(f)
            summaries.append({
                "name": name,
                "desc": cfg["desc"],
                "exit_code": 0,
                "skipped": True,
                "results_path": out_json,
                "test_value_r2": (
                    payload.get("verdict", {}).get("best_sklearn_r2")
                    if "verdict" in payload
                    else payload.get("test", {}).get("value_r2")
                ),
                "test_detection_auc": payload.get("test", {}).get("detection_auc"),
                "history_summary": payload.get("history_summary"),
                "verdict": payload.get("verdict"),
            })
            continue
        summaries.append(_run_one(name, cfg, args.extra, args.results_dir))

    summary_path = os.path.join(args.results_dir, "diag_gate1_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summaries, f, indent=2, default=str)
    logger.info("Wrote summary to %s", summary_path)

    print("\n=== Gate 1 diagnostic summary ===")
    print(f"{'name':<24} {'det_auc':>8} {'value_r2':>10} {'status':>8}")
    for s in summaries:
        det = s.get("test_detection_auc")
        r2 = s.get("test_value_r2")
        status = "skip" if s.get("skipped") else ("ok" if s.get("exit_code") == 0 else "FAIL")
        det_s = f"{det:.3f}" if isinstance(det, float) else "—"
        r2_s = f"{r2:.4f}" if isinstance(r2, float) else "—"
        print(f"{s['name']:<24} {det_s:>8} {r2_s:>10} {status:>8}")
        if s.get("verdict"):
            print(f"  -> {s['verdict'].get('interpretation', '')}")
        hs = s.get("history_summary") or {}
        if hs:
            print(
                f"  history: best_total_ep={hs.get('best_total_epoch')} "
                f"r2@total={hs.get('value_r2_at_best_total')} | "
                f"best_r2_ep={hs.get('best_value_r2_epoch')} "
                f"best_r2={hs.get('best_value_r2')}"
            )


if __name__ == "__main__":
    main()
