import json
import os
from pathlib import Path
from types import SimpleNamespace


class AttrDict(SimpleNamespace):
    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        setattr(self, key, value)


def get_config_regression(model_name, dataset_name, config_file=""):
    if config_file == "":
        config_file = Path(__file__).parent / "config" / "config.json"
    with open(config_file, "r", encoding="utf-8") as f:
        config_all = json.load(f)

    model_common_args = config_all[model_name]["commonParams"]
    model_dataset_args = config_all[model_name]["datasetParams"][dataset_name]
    dataset_args = config_all["datasetCommonParams"][dataset_name]
    dataset_args = (
        dataset_args["aligned"]
        if (model_common_args["need_data_aligned"] and "aligned" in dataset_args)
        else dataset_args["unaligned"]
    )

    config = {
        "model_name": model_name,
        "dataset_name": dataset_name,
    }
    config.update(dataset_args)
    config.update(model_common_args)
    config.update(model_dataset_args)

    feature_dims = config["feature_dims"]
    config["text_input_dim"] = feature_dims[0]
    config["audio_input_dim"] = feature_dims[1]
    config["vision_input_dim"] = feature_dims[2]

    config["featurePath"] = os.path.join(
        config_all["datasetCommonParams"]["dataset_root_dir"], config["featurePath"]
    )

    defaults = config_all.get("defaultParams", {})
    fallback_defaults = {
        "batch_size": 64,
        "num_workers": 4,
        "epochs": 50,
        "hidden_dim": 256,
        "num_heads": 8,
        "ff_dim": 512,
        "num_layers": 4,
        "almt_layers": 2,
        "dropout": 0.1,
        "max_text_len": 64,
        "max_audio_len": 128,
        "max_vision_len": 128,
        "use_cls_token": True,
        "task_type": "regression",
        "output_dim": 1,
        "text_mask_ratio": 0.15,
        "audio_mask_ratio": 0.2,
        "vision_mask_ratio": 0.2,
        "task_weight": 1.0,
        "text_recon_weight": 1.0,
        "audio_recon_weight": 1.0,
        "vision_recon_weight": 1.0,
        "missing_rate_eval_test": 0.0,
        "seed": 1111,
    }
    merged_defaults = dict(fallback_defaults)
    merged_defaults.update(defaults)
    merged_defaults.setdefault("pretrained", config.get("pretrained", "bert-base-uncased"))
    for key, value in merged_defaults.items():
        config.setdefault(key, value)

    return AttrDict(**config)
