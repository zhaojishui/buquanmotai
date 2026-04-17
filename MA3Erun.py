import json
import logging
import os
from datetime import datetime
from pathlib import Path

from config import get_config_regression
from Utility.utils import assign_gpu, setup_seed
from _run import _run

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:2"
logger = logging.getLogger("MMSA")


def _set_logger(log_dir, model_name, dataset_name, verbose_level):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_file_path = Path(log_dir) / f"{model_name}-{dataset_name}.log"
    logger = logging.getLogger("MMSA")
    logger.handlers = []
    logger.setLevel(logging.DEBUG)

    fh = logging.FileHandler(log_file_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(name)s [%(levelname)s] - %(message)s"))
    logger.addHandler(fh)

    stream_level = {0: logging.ERROR, 1: logging.INFO, 2: logging.DEBUG}
    ch = logging.StreamHandler()
    ch.setLevel(stream_level.get(verbose_level, logging.INFO))
    ch.setFormatter(logging.Formatter("%(name)s - %(message)s"))
    logger.addHandler(ch)
    return logger


def DLF_run(
    model_name,
    dataset_name,
    config_file="",
    seeds=None,
    is_tune=False,
    feature_T="",
    feature_A="",
    feature_V="",
    model_save_dir="",
    result_save_dir="",
    log_dir="",
    gpu_ids=None,
    num_workers=1,
    verbose_level=1,
    mode="train",
    is_training=True,
):
    model_name = model_name.upper()
    dataset_name = dataset_name.lower()

    if seeds is None:
        seeds = [1111]
    if gpu_ids is None:
        gpu_ids = [0]

    if config_file:
        config_path = Path(config_file)
    else:
        config_path = Path(__file__).parent / "config" / "config.json"
    if not config_path.is_file():
        raise ValueError(f"Config file {str(config_path)} not found.")

    model_save_dir = Path(model_save_dir) if model_save_dir else Path.home() / "MMSA" / "saved_models"
    result_save_dir = Path(result_save_dir) if result_save_dir else Path.home() / "MMSA" / "results"
    log_dir = Path(log_dir) if log_dir else Path.home() / "MMSA" / "logs"
    model_save_dir.mkdir(parents=True, exist_ok=True)
    result_save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    _set_logger(log_dir, model_name, dataset_name, verbose_level)
    args = get_config_regression(model_name, dataset_name, config_path)
    args.is_training = is_training
    args.mode = mode
    args.model_save_path = str(model_save_dir / f"{args.model_name}-{args.dataset_name}.pth")
    args.device = assign_gpu(gpu_ids)
    args.train_mode = "regression"
    args.feature_T = feature_T
    args.feature_A = feature_A
    args.feature_V = feature_V
    args.result_save_dir = str(result_save_dir)

    model_results = []
    for idx, seed in enumerate(seeds):
        setup_seed(seed)
        args.cur_seed = idx + 1
        args.seed = seed
        logger.info(f"Run seed={seed}, device={args.device}, mode={args.mode}")
        result = _run(args, num_workers=num_workers)
        model_results.append(result)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = result_save_dir / f"{model_name}_{dataset_name}_{timestamp}.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(model_results, f, ensure_ascii=False, indent=2)
    logger.info(f"Results saved to {result_file}")
    return model_results
