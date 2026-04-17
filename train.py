import argparse

from MA3Erun import DLF_run


def build_parser():
    parser = argparse.ArgumentParser(description="Train/Test M3AE + ALMT")
    parser.add_argument("--model_name", default="DLF")
    parser.add_argument("--dataset_name", default="mosi")
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--is_training", action="store_true")
    parser.add_argument("--model_save_dir", default="MOSIxunlianjieguo")
    parser.add_argument("--result_save_dir", default="result")
    parser.add_argument("--log_dir", default="log")
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--num_workers", type=int, default=1)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    DLF_run(
        model_name=args.model_name,
        dataset_name=args.dataset_name,
        seeds=[args.seed],
        model_save_dir=args.model_save_dir,
        result_save_dir=args.result_save_dir,
        log_dir=args.log_dir,
        mode=args.mode,
        is_training=args.is_training or args.mode == "train",
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
