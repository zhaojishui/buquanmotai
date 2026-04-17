import copy
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from Utility.utils import dict_to_str
from metricsTop import MetricsTop

logger = logging.getLogger("MMSA")


class MA3ETrainer:
    def __init__(self, args):
        self.args = args
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)
        self.use_amp = args.device.type == "cuda"
        self.autocast_device = "cuda" if self.use_amp else "cpu"

    def _move_batch(self, batch_data):
        device = self.args.device
        return {
            "text": batch_data["text"].to(device),
            "audio": batch_data["audio"].to(device),
            "vision": batch_data["vision"].to(device),
            "text_m": batch_data["text_m"].to(device),
            "audio_m": batch_data["audio_m"].to(device),
            "vision_m": batch_data["vision_m"].to(device),
            "text_length": batch_data["text_length"].to(device),
            "audio_length": batch_data["audio_length"].to(device),
            "vision_length": batch_data["vision_length"].to(device),
            "text_missing_mask": batch_data["text_missing_mask"].to(device),
            "audio_missing_mask": batch_data["audio_missing_mask"].to(device),
            "vision_missing_mask": batch_data["vision_missing_mask"].to(device),
            "labels": batch_data["labels"]["M"].to(device).view(-1, 1),
        }

    def _forward_loss(self, model, batch_data, do_random_mask=True):
        outputs = model(
            text=batch_data["text_m"],
            audio=batch_data["audio_m"],
            vision=batch_data["vision_m"],
            text_full=batch_data["text"],
            audio_full=batch_data["audio"],
            vision_full=batch_data["vision"],
            text_lengths=batch_data["text_length"],
            audio_lengths=batch_data["audio_length"],
            vision_lengths=batch_data["vision_length"],
            text_missing_mask=batch_data["text_missing_mask"],
            audio_missing_mask=batch_data["audio_missing_mask"],
            vision_missing_mask=batch_data["vision_missing_mask"],
            labels=batch_data["labels"],
            do_random_mask=do_random_mask,
        )
        return outputs

    def _plot_history(self, history):
        if not history["train"]:
            return
        all_keys = sorted(set(history["train"][0].keys()) | set(history["valid"][0].keys()))
        output_dir = Path(self.args.result_save_dir) / "curves"
        output_dir.mkdir(parents=True, exist_ok=True)
        for metric in all_keys:
            train_vals = [ep.get(metric, None) for ep in history["train"]]
            val_vals = [ep.get(metric, None) for ep in history["valid"]]
            if all(v is None for v in train_vals) or all(v is None for v in val_vals):
                continue
            epochs = list(range(1, len(history["train"]) + 1))
            plt.figure(figsize=(8, 5))
            plt.plot(epochs, train_vals, label=f"Train {metric}")
            plt.plot(epochs, val_vals, label=f"Val {metric}")
            plt.xlabel("Epoch")
            plt.ylabel(metric)
            plt.title(f"{self.args.model_name}-{self.args.dataset_name}: {metric}")
            plt.grid(True, alpha=0.3)
            plt.legend()
            save_path = output_dir / f"{self.args.dataset_name}_seed{self.args.seed}_{metric}.png"
            plt.tight_layout()
            plt.savefig(save_path, dpi=200)
            plt.close()

    def do_train(self, model, dataloader):
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
        )
        scheduler = ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=max(1, self.args.patience // 2)
        )
        scaler = torch.amp.GradScaler(self.autocast_device, enabled=self.use_amp)

        best_valid = float("inf")
        best_epoch = 0
        best_state_dict = copy.deepcopy(model.state_dict())
        history = {"train": [], "valid": []}

        for epoch in range(self.args.epochs):
            model.train()
            total_train_loss = 0.0
            y_pred, y_true = [], []

            progress = tqdm(dataloader["train"], desc=f"Epoch {epoch + 1}/{self.args.epochs}")
            for raw_batch in progress:
                batch = self._move_batch(raw_batch)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type=self.autocast_device, enabled=self.use_amp):
                    outputs = self._forward_loss(model, batch, do_random_mask=True)
                    loss = outputs["loss"]

                scaler.scale(loss).backward()
                if self.args.grad_clip and self.args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), self.args.grad_clip)
                scaler.step(optimizer)
                scaler.update()

                total_train_loss += float(loss.item())
                y_pred.append(outputs["pred"].detach().cpu())
                y_true.append(batch["labels"].detach().cpu())
                progress.set_postfix(loss=f"{float(loss.item()):.4f}")

            avg_train_loss = total_train_loss / max(1, len(dataloader["train"]))
            pred = torch.cat(y_pred)
            true = torch.cat(y_true)
            train_results = self.metrics(pred, true)
            train_results["Loss"] = round(avg_train_loss, 4)
            history["train"].append(train_results.copy())
            logger.info(
                f"Epoch {epoch + 1} TRAIN - ({self.args.model_name}) "
                f"{dict_to_str(train_results)}"
            )

            valid_results = self.do_test(model, dataloader["valid"], mode="VAL")
            history["valid"].append(valid_results.copy())
            scheduler.step(valid_results["Loss"])

            if valid_results["Loss"] < best_valid:
                best_valid = valid_results["Loss"]
                best_epoch = epoch + 1
                best_state_dict = copy.deepcopy(model.state_dict())

            if (epoch + 1) - best_epoch >= self.args.early_stop:
                logger.info(
                    f"Early stopping at epoch {epoch + 1}, best epoch {best_epoch}, "
                    f"best val loss {best_valid:.4f}"
                )
                break

        Path(self.args.model_save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state_dict, self.args.model_save_path)
        model.load_state_dict(best_state_dict)
        test_results = self.do_test(model, dataloader["test"], mode="TEST")
        self._plot_history(history)
        logger.info(
            f"Best epoch {best_epoch}, saved to {self.args.model_save_path}, "
            f"test {dict_to_str(test_results)}"
        )
        return test_results

    def do_test(self, model, dataloader, mode="VAL"):
        model.eval()
        y_pred, y_true = [], []
        eval_loss = 0.0
        with torch.no_grad():
            for raw_batch in dataloader:
                batch = self._move_batch(raw_batch)
                # In evaluation/testing we only feed missing-modal inputs to the model.
                outputs = self._forward_loss(model, batch, do_random_mask=False)
                # Eval/Test loss uses only prediction task loss (equivalent to recon weights = 0).
                loss = outputs["task_loss"]
                eval_loss += float(loss.item())
                y_pred.append(outputs["pred"].detach().cpu())
                y_true.append(batch["labels"].detach().cpu())

        avg_loss = eval_loss / max(1, len(dataloader))
        pred = torch.cat(y_pred)
        true = torch.cat(y_true)
        eval_results = self.metrics(pred, true)
        eval_results["Loss"] = round(avg_loss, 4)
        logger.info(f"{mode} - ({self.args.model_name}) {dict_to_str(eval_results)}")
        return eval_results
