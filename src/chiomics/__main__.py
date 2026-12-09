"""Train and evaluate an XVAE from the command line (every option is a flag).

  python -m chiomics -p coadread kirc -l rnaseq mirna rppa -o status_h --cv_splits 5

Results are appended to ``<outputs>/results/xvae_benchmark.csv``. With more than one
visible GPU the run spawns one DistributedDataParallel worker per device.
"""

from datetime import datetime
import logging
import os
import socket
import uuid

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.multiprocessing as mp

from chiomics.common.distributed import (
    broadcast_object,
    cleanup_runtime,
    setup_runtime,
    should_use_ddp,
)
from chiomics.common.utils import (
    aggregate_fold_metrics,
    build_crash_payload,
    build_run_specs,
    initialize_run_results,
    save_results,
)
from chiomics.data.utils import load_multi_project_data
from chiomics.learning.utils import run_cv_training


logger = logging.getLogger(__name__)


def _generate_run_id():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{timestamp}_{uuid.uuid4().hex[:8]}"


def _get_or_create_run_id():
    run_id = os.environ.get("CHIOMICS_RUN_ID")
    if not run_id:
        run_id = _generate_run_id()
        os.environ["CHIOMICS_RUN_ID"] = run_id
    return run_id


def _find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return sock.getsockname()[1]


def _resolve_requested_gpu_count(args):
    if not torch.cuda.is_available():
        return 0

    visible_gpus = torch.cuda.device_count()
    if args.devices is None:
        return visible_gpus
    if args.devices < 1:
        raise ValueError("--devices must be >= 1 when provided.")
    if args.devices > visible_gpus:
        raise ValueError(
            f"Requested {args.devices} device(s), but only {visible_gpus} CUDA device(s) are visible."
        )
    return args.devices


def _should_self_spawn_ddp(args):
    if os.environ.get("WORLD_SIZE"):
        return False
    if not should_use_ddp(args.parallelism):
        return False
    return _resolve_requested_gpu_count(args) > 1


def _ddp_worker(local_rank, world_size, args):
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    _run_training(args)


def _run_training(args):
    runtime = setup_runtime(
        parallelism=args.parallelism,
        ddp_backend=args.ddp_backend,
    )

    run_specs = build_run_specs(args, runtime)

    unique_run_id = broadcast_object(
        _get_or_create_run_id() if runtime.is_main_process else None,
        src=0,
    )
    parameters_list, run_results = initialize_run_results(unique_run_id, run_specs)

    try:
        device = runtime.device

        if runtime.is_main_process:
            logger.info(
                "Runtime initialized with parallelism=%s, world_size=%s, device=%s",
                runtime.parallelism,
                runtime.world_size,
                device,
            )

        if device.type == "cuda":
            _ = torch.zeros(1, device=device)

        outcome_list = list(args.outcome)
        if getattr(args, "task_type", "") == "survival":
            time_col = getattr(args, "survival_time_col", "overall_survival")
            if time_col not in outcome_list:
                outcome_list.append(time_col)

        data_aligned = load_multi_project_data(args.projects,
                                               args.layers,
                                               outcome_list,
                                               args.missing_values)

        holdout_path = getattr(args, "holdout_ids", None)
        if holdout_path:
            from chiomics.data.utils import filter_samples_by_ids, load_holdout_ids

            exclude_ids = load_holdout_ids(holdout_path)
            n_before = len(
                next(
                    v for k, v in data_aligned.items()
                    if k not in ("targets", "target", "survival_time")
                )
            )
            data_aligned = filter_samples_by_ids(data_aligned, exclude_ids=exclude_ids)
            n_after = len(
                next(
                    v for k, v in data_aligned.items()
                    if k not in ("targets", "target", "survival_time")
                )
            )
            if runtime.is_main_process:
                logger.info(
                    "Excluded %d/%d hold-out samples from development pool "
                    "(%s; pool %d -> %d).",
                    n_before - n_after,
                    len(exclude_ids),
                    holdout_path,
                    n_before,
                    n_after,
                )

        data_aligned['target'] = data_aligned['targets'][args.outcome[0]]  # event / class label

        if getattr(args, "task_type", "") == "survival":
            time_col = getattr(args, "survival_time_col", "overall_survival")
            data_aligned["survival_time"] = data_aligned["targets"][time_col]
            if runtime.is_main_process:
                logger.info(
                    "Survival task: time=%s event=%s",
                    time_col,
                    args.outcome[0],
                )

        cv_splits = max(int(args.cv_splits), 1)
        fold_results = run_cv_training(
            runtime=runtime,
            data_aligned=data_aligned,
            args=args,
            device=device,
            unique_run_id=unique_run_id,
            cv_splits=cv_splits,
        )

        if runtime.is_main_process:
            if cv_splits > 1:
                run_results.update(aggregate_fold_metrics(fold_results))
                run_results["folds_completed"] = len(fold_results)
            elif fold_results:
                run_results.update(fold_results[0])
            run_results['_status'] = 'completed'

    except Exception as e:
        if runtime.is_main_process:
            run_results.update(build_crash_payload(e))
        logger.exception("Run crashed (id=%s, rank=%s)", unique_run_id, runtime.rank)
        raise
    finally:
        if runtime.is_main_process:
            try:
                save_results(run_results, "xvae_benchmark.csv", parameters_list)
            except Exception as save_error:
                logging.error("Failed to save results after crash: %s", save_error)
        cleanup_runtime()


def main(args):
    if _should_self_spawn_ddp(args):
        world_size = _resolve_requested_gpu_count(args)
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(_find_free_port()))
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("CHIOMICS_RUN_ID", _generate_run_id())
        mp.spawn(_ddp_worker, nprocs=world_size, args=(world_size, args), join=True)
        return

    _get_or_create_run_id()
    _run_training(args)


if __name__ == "__main__":
    from chiomics.common.config import parse_args, setup_logger
    from chiomics.common.constants import SILENCED_PACKAGES

    setup_logger()
    for noisy in SILENCED_PACKAGES:
        logging.getLogger(noisy).setLevel(logging.CRITICAL)

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        logging.info("Multiprocessing start method already set.")

    try:
        torch.multiprocessing.set_sharing_strategy('file_system')
    except Exception as e:
        logging.warning(f"Could not set sharing strategy: {e}")

    args = parse_args()
    main(args)
