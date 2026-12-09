#!/usr/bin/env python3
"""Detection experiments of the factorized decoder (Chapter 8).

Runs the full and feature-only models on held-out PDAC patients (``*_gate1``)
and on PDAC-to-ovarian transfer (``*_gate2``), the prevalence references and,
for the full models, the shuffled-context null, then writes a summary.

  python -m experiments.glyco.decoder.detection
  python -m experiments.glyco.decoder.detection --only full_gate1,feature_only_gate1
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import date

from experiments.glyco.decoder.config import DECODER_DIR


logger = logging.getLogger(__name__)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

# Margin a model must clear to beat a reference (AUC/AP).
BEAT_MARGIN = 0.03

ABLATIONS = {
    "full_gate1": {
        "script": "experiments.glyco.decoder.fit",
        "args": [
            "--cohorts", "pdac",
            "--run-name", "detect_full_gate1",
            "--detection-only", "true",
            "--checkpoint-metric", "detection_ap",
            "--context-variational", "false",
        ],
        "baselines": True,
        "shuffle": True,
        "desc": "Full model, PDAC Gate 1, detection-only",
    },
    "feature_only_gate1": {
        "script": "experiments.glyco.decoder.fit",
        "args": [
            "--cohorts", "pdac",
            "--run-name", "detect_feature_only_gate1",
            "--detection-only", "true",
            "--checkpoint-metric", "detection_ap",
            "--ablate-context", "true",
            "--ablate-gene-abundance", "true",
            "--context-recon-weight", "0",
            "--context-variational", "false",
        ],
        "baselines": True,
        "shuffle": False,
        "desc": "Feature-only (no patient context), PDAC Gate 1",
    },
    "full_gate2": {
        "script": "experiments.glyco.decoder.fit",
        "args": [
            "--cohorts", "pdac",
            "--transfer-eval-cohort", "ov",
            "--run-name", "detect_full_gate2",
            "--detection-only", "true",
            "--checkpoint-metric", "detection_ap",
            "--context-variational", "false",
        ],
        "baselines": True,
        "shuffle": True,
        "shuffle_eval_group": "transfer",
        "desc": "Full model, PDAC→OV Gate 2 transfer, detection-only",
    },
    "feature_only_gate2": {
        "script": "experiments.glyco.decoder.fit",
        "args": [
            "--cohorts", "pdac",
            "--transfer-eval-cohort", "ov",
            "--run-name", "detect_feature_only_gate2",
            "--detection-only", "true",
            "--checkpoint-metric", "detection_ap",
            "--ablate-context", "true",
            "--ablate-gene-abundance", "true",
            "--context-recon-weight", "0",
            "--context-variational", "false",
        ],
        "baselines": True,
        "shuffle": False,
        "desc": "Feature-only, PDAC→OV Gate 2 transfer",
    },
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run the detection experiments of the factorized decoder.")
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
    p.add_argument(
        "--results-dir",
        type=str,
        default=os.path.join(DECODER_DIR, "diag"),
    )
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--n-shuffles", type=int, default=20)
    p.add_argument(
        "--skip-conclusion",
        action="store_true",
        help="Skip writing DETECTION_GATE_CONCLUSION.md (summary JSON still written).",
    )
    return p.parse_args(argv)


def _run_name_from_args(args_list):
    for i, a in enumerate(args_list):
        if a == "--run-name" and i + 1 < len(args_list):
            return args_list[i + 1]
    return None


def _run_cmd(cmd: list) -> int:
    logger.info("CMD: %s", " ".join(cmd))
    return subprocess.run(cmd, cwd=REPO_ROOT).returncode


def _load_json(path: str):
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _run_one(name: str, cfg: dict, extra: list, results_dir: str, n_shuffles: int) -> dict:
    run_name = _run_name_from_args(cfg["args"])
    args = list(cfg["args"]) + ["--results-dir", results_dir]
    out_json = os.path.join(results_dir, f"{run_name}.json") if run_name else None

    cmd = [sys.executable, "-m", cfg["script"], *args]
    if extra:
        cleaned = [a for a in extra if a != "--"]
        cmd.extend(cleaned)

    logger.info("=== %s: %s ===", name, cfg["desc"])
    t0 = time.time()
    exit_code = _run_cmd(cmd)
    summary = {
        "name": name,
        "desc": cfg["desc"],
        "exit_code": exit_code,
        "elapsed_sec": time.time() - t0,
        "results_path": out_json,
        "run_name": run_name,
    }
    if exit_code != 0:
        return summary

    payload = _load_json(out_json) or {}
    test = payload.get("test", {})
    transfer = payload.get("transfer", {})
    summary["test_detection_auc"] = test.get("detection_auc")
    summary["test_detection_ap"] = test.get("detection_ap")
    summary["transfer_detection_auc"] = transfer.get("detection_auc")
    summary["transfer_detection_ap"] = transfer.get("detection_ap")

    if cfg.get("baselines") and run_name:
        base_args = [
            sys.executable, "-m", "experiments.glyco.decoder.references",
            "--results-dir", results_dir,
            "--run-name", run_name,
        ]
        # Reconstruct cohorts / transfer from the fit arguments.
        if "--cohorts" in cfg["args"]:
            i = cfg["args"].index("--cohorts")
            base_args.extend(["--cohorts", cfg["args"][i + 1]])
            # Collect remaining cohort tokens until next flag.
            j = i + 2
            while j < len(cfg["args"]) and not cfg["args"][j].startswith("--"):
                base_args.append(cfg["args"][j])
                j += 1
        if "--transfer-eval-cohort" in cfg["args"]:
            i = cfg["args"].index("--transfer-eval-cohort")
            base_args.extend(["--transfer-eval-cohort", cfg["args"][i + 1]])
        base_code = _run_cmd(base_args)
        summary["baselines_exit_code"] = base_code
        base_payload = _load_json(os.path.join(results_dir, f"{run_name}_baselines.json")) or {}
        summary["detection_baselines"] = base_payload.get("detection", {})

    if cfg.get("shuffle") and run_name:
        shuffle_args = [
            sys.executable, "-m", "experiments.glyco.decoder.shuffle",
            "--results-dir", results_dir,
            "--run-name", run_name,
            "--n-shuffles", str(n_shuffles),
        ]
        if "--cohorts" in cfg["args"]:
            i = cfg["args"].index("--cohorts")
            shuffle_args.extend(["--cohorts", cfg["args"][i + 1]])
            j = i + 2
            while j < len(cfg["args"]) and not cfg["args"][j].startswith("--"):
                shuffle_args.append(cfg["args"][j])
                j += 1
        if "--transfer-eval-cohort" in cfg["args"]:
            i = cfg["args"].index("--transfer-eval-cohort")
            shuffle_args.extend(["--transfer-eval-cohort", cfg["args"][i + 1]])
        eval_group = cfg.get("shuffle_eval_group", "test")
        shuffle_args.extend(["--eval-group", eval_group])
        shuffle_code = _run_cmd(shuffle_args)
        summary["shuffle_exit_code"] = shuffle_code
        summary["context_shuffle"] = _load_json(
            os.path.join(results_dir, f"{run_name}_context_shuffle.json")
        )

    return summary


def _beats(a, b, margin=BEAT_MARGIN) -> bool:
    if a is None or b is None:
        return False
    try:
        return float(a) > float(b) + margin
    except (TypeError, ValueError):
        return False


def _verdict(summaries: list) -> dict:
    by_name = {s["name"]: s for s in summaries}
    full1 = by_name.get("full_gate1", {})
    feat1 = by_name.get("feature_only_gate1", {})
    full2 = by_name.get("full_gate2", {})

    pair_prev = (
        (full1.get("detection_baselines") or {})
        .get("test", {})
        .get("pair_prevalence", {})
    )
    pair_auc = pair_prev.get("auc")
    pair_ap = pair_prev.get("ap")

    full_auc = full1.get("test_detection_auc")
    full_ap = full1.get("test_detection_ap")
    feat_auc = feat1.get("test_detection_auc")
    feat_ap = feat1.get("test_detection_ap")

    shuffle = full1.get("context_shuffle") or {}
    shuffle_auc = (shuffle.get("shuffled") or {}).get("detection_auc_mean")
    shuffle_p = (shuffle.get("p_value") or {}).get("detection_auc")

    transfer_auc = full2.get("transfer_detection_auc")
    transfer_ap = full2.get("transfer_detection_ap")

    beats_pair = _beats(full_auc, pair_auc) or _beats(full_ap, pair_ap)
    beats_feature = _beats(full_auc, feat_auc) or _beats(full_ap, feat_ap)
    beats_shuffle = (
        shuffle_auc is not None
        and full_auc is not None
        and (_beats(full_auc, shuffle_auc) or (shuffle_p is not None and shuffle_p <= 0.05))
    )
    transfer_holds = (
        transfer_auc is not None
        and full_auc is not None
        and float(transfer_auc) >= float(full_auc) - 0.05
    )

    if beats_pair and beats_feature and beats_shuffle and transfer_holds:
        outcome = "A"
        interpretation = (
            "Outcome A: full model beats pair prevalence, feature-only, and "
            "context shuffling, and Gate 2 transfer holds. Multi-omic patient "
            "context predicts glycopeptide observability beyond intrinsic "
            "site–glycan detection propensity."
        )
    elif beats_pair and not beats_feature:
        outcome = "B"
        interpretation = (
            "Outcome B: feature-only (intrinsic) model carries essentially "
            "all of the detection signal; patient context adds little. Result "
            "is primarily an intrinsic glycopeptide detectability model."
        )
    elif not beats_pair:
        outcome = "C"
        interpretation = (
            "Outcome C: site–glycan prevalence matches (or exceeds) the neural "
            "model. AUC/AP mostly reflects stable dataset missingness; a "
            "lookup table is the honest summary."
        )
    elif beats_pair and beats_feature and not transfer_holds:
        outcome = "D_proxy"
        interpretation = (
            "Outcome D (proxy): within-PDAC detection looks real, but "
            "PDAC→OV transfer collapses. Cannot cleanly separate "
            "'biology that does not cross cancers' from 'technical workflow "
            "overfitting' without batch/plex metadata — treat as a caveat, "
            "not a resolved QC finding."
        )
    else:
        outcome = "mixed"
        interpretation = (
            "Mixed / inconclusive under the documented thresholds. Inspect "
            "the evidence table before claiming A/B/C/D."
        )

    return {
        "outcome": outcome,
        "interpretation": interpretation,
        "beat_margin": BEAT_MARGIN,
        "checks": {
            "beats_pair_prevalence": beats_pair,
            "beats_feature_only": beats_feature,
            "beats_context_shuffle": beats_shuffle,
            "transfer_holds": transfer_holds,
        },
        "numbers": {
            "full_gate1_auc": full_auc,
            "full_gate1_ap": full_ap,
            "feature_only_gate1_auc": feat_auc,
            "feature_only_gate1_ap": feat_ap,
            "pair_prevalence_auc": pair_auc,
            "pair_prevalence_ap": pair_ap,
            "shuffle_auc_mean": shuffle_auc,
            "shuffle_p_auc": shuffle_p,
            "full_gate2_transfer_auc": transfer_auc,
            "full_gate2_transfer_ap": transfer_ap,
        },
    }


def _write_conclusion(path: str, summaries: list, verdict: dict) -> None:
    lines = [
        "# Detection-gate conclusion: Outcomes A/B/C/D",
        "",
        f"**Date:** {date.today().isoformat()}  ",
        "**Protocol:** detection-only GlycoXVAE; PDAC held-out patients (Gate 1) "
        "and PDAC→OV zero-shot transfer (Gate 2, Outcome-D proxy).  ",
        f"**Artifacts:** `{os.path.dirname(path)}/detect_*.json`, "
        "`detection_gate_summary.json`.",
        "",
        "## Verdict",
        "",
        f"**{verdict['outcome']}.** {verdict['interpretation']}",
        "",
        f"Beat margin used below: AUC/AP delta > {verdict['beat_margin']}.",
        "",
        "## Evidence table",
        "",
        "| Run | Det AUC | Det AP | Notes |",
        "|-----|--------:|-------:|-------|",
    ]
    for s in summaries:
        auc = s.get("test_detection_auc")
        ap = s.get("test_detection_ap")
        auc_s = f"{auc:.3f}" if isinstance(auc, float) else "—"
        ap_s = f"{ap:.3f}" if isinstance(ap, float) else "—"
        note = s.get("desc", "")
        if s.get("transfer_detection_auc") is not None:
            note += f"; transfer AUC={s['transfer_detection_auc']:.3f}"
        pair = (s.get("detection_baselines") or {}).get("test", {}).get("pair_prevalence")
        if pair and s["name"].startswith("full"):
            note += f"; pair-prev AUC={pair.get('auc', float('nan')):.3f}"
        shuffle = s.get("context_shuffle") or {}
        if shuffle.get("shuffled"):
            note += (
                f"; shuffle AUC={shuffle['shuffled'].get('detection_auc_mean', float('nan')):.3f}"
                f" (p={shuffle.get('p_value', {}).get('detection_auc', float('nan')):.3f})"
            )
        status = "ok" if s.get("exit_code") == 0 else "FAIL"
        lines.append(f"| `{s['name']}` ({status}) | {auc_s} | {ap_s} | {note} |")

    checks = verdict.get("checks", {})
    lines.extend([
        "",
        "## Decision checks",
        "",
        f"- Beats pair prevalence: **{checks.get('beats_pair_prevalence')}**",
        f"- Beats feature-only: **{checks.get('beats_feature_only')}**",
        f"- Beats context shuffle: **{checks.get('beats_context_shuffle')}**",
        f"- Gate 2 transfer holds (proxy for Outcome D): **{checks.get('transfer_holds')}**",
        "",
        "## Outcome D caveat",
        "",
        "No TMT plex / MS-run / batch metadata is available in the current "
        "data layer (`sample_table` only has `sample_id`/`cohort`/`tissue`). "
        "PDAC→OV transfer is used as a *proxy* for technical-batch holdout. "
        "If transfer collapses, this suite cannot cleanly distinguish "
        "cancer-biology non-transfer from workflow overfitting.",
        "",
        "## How to reproduce",
        "",
        "```bash",
        "python -m experiments.glyco.decoder.detection",
        "```",
        "",
    ])
    with open(path, "w") as f:
        f.write("\n".join(lines))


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
        run_name = _run_name_from_args(cfg["args"])
        out_json = os.path.join(args.results_dir, f"{run_name}.json") if run_name else None
        if args.skip_existing and out_json and os.path.exists(out_json):
            logger.info("Skipping train for %s (exists: %s); refreshing side artifacts if needed", name, out_json)
            payload = _load_json(out_json) or {}
            summary = {
                "name": name,
                "desc": cfg["desc"],
                "exit_code": 0,
                "skipped": True,
                "results_path": out_json,
                "run_name": run_name,
                "test_detection_auc": payload.get("test", {}).get("detection_auc"),
                "test_detection_ap": payload.get("test", {}).get("detection_ap"),
                "transfer_detection_auc": payload.get("transfer", {}).get("detection_auc"),
                "transfer_detection_ap": payload.get("transfer", {}).get("detection_ap"),
            }
            base_path = os.path.join(args.results_dir, f"{run_name}_baselines.json")
            if cfg.get("baselines") and not os.path.exists(base_path):
                # Missing references: rerun this configuration.
                summaries.append(_run_one(name, cfg, args.extra, args.results_dir, args.n_shuffles))
                continue
            summary["detection_baselines"] = (_load_json(base_path) or {}).get("detection", {})
            shuffle_path = os.path.join(args.results_dir, f"{run_name}_context_shuffle.json")
            if cfg.get("shuffle") and not os.path.exists(shuffle_path):
                summaries.append(_run_one(name, cfg, args.extra, args.results_dir, args.n_shuffles))
                continue
            if cfg.get("shuffle"):
                summary["context_shuffle"] = _load_json(shuffle_path)
            summaries.append(summary)
            continue
        summaries.append(_run_one(name, cfg, args.extra, args.results_dir, args.n_shuffles))

    verdict = _verdict(summaries)
    summary_path = os.path.join(args.results_dir, "detection_gate_summary.json")
    with open(summary_path, "w") as f:
        json.dump({"summaries": summaries, "verdict": verdict}, f, indent=2, default=str)
    logger.info("Wrote summary to %s", summary_path)

    if not args.skip_conclusion:
        conclusion_path = os.path.join(args.results_dir, "DETECTION_GATE_CONCLUSION.md")
        _write_conclusion(conclusion_path, summaries, verdict)
        logger.info("Wrote %s", conclusion_path)

    print("\n=== Detection-gate summary ===")
    print(f"{'name':<24} {'det_auc':>8} {'det_ap':>8} {'status':>8}")
    for s in summaries:
        auc = s.get("test_detection_auc")
        ap = s.get("test_detection_ap")
        status = "skip" if s.get("skipped") else ("ok" if s.get("exit_code") == 0 else "FAIL")
        auc_s = f"{auc:.3f}" if isinstance(auc, float) else "—"
        ap_s = f"{ap:.3f}" if isinstance(ap, float) else "—"
        print(f"{s['name']:<24} {auc_s:>8} {ap_s:>8} {status:>8}")
    print(f"\nVerdict [{verdict['outcome']}]: {verdict['interpretation']}")


if __name__ == "__main__":
    main()
