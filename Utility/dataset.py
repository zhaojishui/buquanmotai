import pickle
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

__all__ = ["MMDataLoader"]


class MMDataset(Dataset):
    def __init__(self, args, mode: str = "train"):
        self.args = args
        self.mode = mode
        self.train_mode = "regression"
        self.dataset_name = args.dataset_name
        self.data_path = args.featurePath
        self.missing_rate_eval_test = float(args.missing_rate_eval_test)
        self.missing_seed = int(args.seed)
        self._load_data()

    def _load_data(self):
        with open(self.data_path, "rb") as f:
            data = pickle.load(f)
        split_data = data[self.mode]

        self.text = split_data["text_bert"].astype(np.float32)
        self.audio = split_data["audio"].astype(np.float32)
        self.vision = split_data["vision"].astype(np.float32)
        self.audio[self.audio == -np.inf] = 0

        self.raw_text = split_data["raw_text"]
        self.ids = split_data["id"]
        self.audio_lengths = split_data["audio_lengths"]
        self.vision_lengths = split_data["vision_lengths"]

        label_key = f"{self.train_mode}_labels"
        self.labels = split_data[label_key].astype(np.float32)

        self._prepare_missing_modalities()

    def _build_text_lengths(self, text_mask: np.ndarray) -> np.ndarray:
        lengths = text_mask.sum(axis=1).astype(np.int64)
        lengths[lengths <= 0] = 1
        return lengths

    def _sample_missing_rate(self, num_samples: int) -> Dict[str, np.ndarray]:
        if self.mode == "train":
            rates = {
                "text": np.random.uniform(0.0, 0.5, size=(num_samples, 1)),
                "audio": np.random.uniform(0.0, 0.5, size=(num_samples, 1)),
                "vision": np.random.uniform(0.0, 0.5, size=(num_samples, 1)),
            }
        else:
            base_rate = self.missing_rate_eval_test * np.ones((num_samples, 1), dtype=np.float32)
            rates = {"text": base_rate, "audio": base_rate, "vision": base_rate}
        return rates

    @staticmethod
    def _generate_observed_mask(valid_mask: np.ndarray, missing_rate: np.ndarray, seed: int) -> np.ndarray:
        np.random.seed(seed)
        keep_prob = 1.0 - missing_rate
        observed = (np.random.uniform(size=valid_mask.shape) < keep_prob.repeat(valid_mask.shape[1], axis=1)).astype(
            np.int64
        )
        observed = observed * valid_mask.astype(np.int64)
        return observed

    def _prepare_missing_modalities(self):
        num_samples = len(self.labels)
        rates = self._sample_missing_rate(num_samples)

        text_ids = self.text[:, 0, :]
        text_mask = self.text[:, 1, :].astype(np.int64)
        text_segment = self.text[:, 2, :]
        self.text_lengths = self._build_text_lengths(text_mask)
        text_observed = self._generate_observed_mask(text_mask, rates["text"], self.missing_seed)
        text_observed[:, 0] = 1
        unk_id = 100
        text_ids_m = text_ids * text_observed + unk_id * (text_mask - text_observed)
        self.text_m = np.stack([text_ids_m, text_mask, text_segment], axis=1).astype(np.float32)
        self.text_valid_mask = text_mask.astype(bool)
        self.text_missing_mask = (text_observed == 0) & self.text_valid_mask

        audio_valid = np.array(
            [[1] * length + [0] * (self.audio.shape[1] - length) for length in self.audio_lengths], dtype=np.int64
        )
        audio_observed = self._generate_observed_mask(audio_valid, rates["audio"], self.missing_seed)
        self.audio_m = (self.audio * audio_observed[:, :, None]).astype(np.float32)
        self.audio_valid_mask = audio_valid.astype(bool)
        self.audio_missing_mask = (audio_observed == 0) & self.audio_valid_mask

        vision_valid = np.array(
            [[1] * length + [0] * (self.vision.shape[1] - length) for length in self.vision_lengths], dtype=np.int64
        )
        vision_observed = self._generate_observed_mask(vision_valid, rates["vision"], self.missing_seed)
        self.vision_m = (self.vision * vision_observed[:, :, None]).astype(np.float32)
        self.vision_valid_mask = vision_valid.astype(bool)
        self.vision_missing_mask = (vision_observed == 0) & self.vision_valid_mask

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "text": torch.tensor(self.text[index], dtype=torch.float32),
            "audio": torch.tensor(self.audio[index], dtype=torch.float32),
            "vision": torch.tensor(self.vision[index], dtype=torch.float32),
            "text_m": torch.tensor(self.text_m[index], dtype=torch.float32),
            "audio_m": torch.tensor(self.audio_m[index], dtype=torch.float32),
            "vision_m": torch.tensor(self.vision_m[index], dtype=torch.float32),
            "text_mask": torch.tensor(self.text_valid_mask[index], dtype=torch.bool),
            "audio_mask": torch.tensor(self.audio_valid_mask[index], dtype=torch.bool),
            "vision_mask": torch.tensor(self.vision_valid_mask[index], dtype=torch.bool),
            "text_missing_mask": torch.tensor(self.text_missing_mask[index], dtype=torch.bool),
            "audio_missing_mask": torch.tensor(self.audio_missing_mask[index], dtype=torch.bool),
            "vision_missing_mask": torch.tensor(self.vision_missing_mask[index], dtype=torch.bool),
            "text_length": torch.tensor(self.text_lengths[index], dtype=torch.long),
            "audio_length": torch.tensor(self.audio_lengths[index], dtype=torch.long),
            "vision_length": torch.tensor(self.vision_lengths[index], dtype=torch.long),
            "index": index,
            "id": self.ids[index],
            "labels": {"M": torch.tensor(self.labels[index].reshape(-1), dtype=torch.float32)},
        }


def MMDataLoader(args, num_workers=4):
    datasets = {
        "train": MMDataset(args, mode="train"),
        "valid": MMDataset(args, mode="valid"),
        "test": MMDataset(args, mode="test"),
    }
    return {
        split: DataLoader(
            datasets[split],
            batch_size=args.batch_size,
            num_workers=num_workers if num_workers is not None else args.num_workers,
            shuffle=split == "train",
        )
        for split in datasets
    }
