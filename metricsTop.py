import numpy as np
from sklearn.metrics import accuracy_score, f1_score

__all__ = ["MetricsTop"]


class MetricsTop:
    def __init__(self, train_mode):
        if train_mode == "regression":
            self.metrics_dict = {
                "MOSI": self.__eval_regression,
                "MOSEI": self.__eval_regression,
            }
        else:
            self.metrics_dict = {
                "MOSI": self.__eval_classification,
                "MOSEI": self.__eval_classification,
            }

    @staticmethod
    def __multiclass_acc(y_pred, y_true):
        return np.sum(np.round(y_pred) == np.round(y_true)) / float(len(y_true))

    def __eval_regression(self, y_pred, y_true):
        preds = y_pred.view(-1).cpu().detach().numpy()
        truth = y_true.view(-1).cpu().detach().numpy()

        preds_a7 = np.clip(preds, a_min=-3.0, a_max=3.0)
        truth_a7 = np.clip(truth, a_min=-3.0, a_max=3.0)
        preds_a5 = np.clip(preds, a_min=-2.0, a_max=2.0)
        truth_a5 = np.clip(truth, a_min=-2.0, a_max=2.0)

        mae = float(np.mean(np.abs(preds - truth)))
        corr = float(np.corrcoef(preds, truth)[0][1]) if np.std(preds) > 0 and np.std(truth) > 0 else 0.0
        mult_acc_7 = self.__multiclass_acc(preds_a7, truth_a7)
        mult_acc_5 = self.__multiclass_acc(preds_a5, truth_a5)

        has0_truth = (truth >= 0).astype(np.int64)
        has0_pred = (preds >= 0).astype(np.int64)
        has0_acc_2 = accuracy_score(has0_truth, has0_pred)
        has0_f1 = f1_score(has0_truth, has0_pred, average="weighted", zero_division=0)

        non0_idx = np.where(truth != 0)[0]
        if len(non0_idx) > 0:
            non0_truth = (truth[non0_idx] > 0).astype(np.int64)
            non0_pred = (preds[non0_idx] > 0).astype(np.int64)
            non0_acc_2 = accuracy_score(non0_truth, non0_pred)
            non0_f1 = f1_score(non0_truth, non0_pred, average="weighted", zero_division=0)
        else:
            non0_acc_2 = 0.0
            non0_f1 = 0.0

        return {
            "Has0_acc_2": round(float(has0_acc_2), 4),
            "Non0_acc_2": round(float(non0_acc_2), 4),
            "Has0_F1_score": round(float(has0_f1), 4),
            "Non0_F1_score": round(float(non0_f1), 4),
            "Mult_acc_5": round(float(mult_acc_5), 4),
            "Mult_acc_7": round(float(mult_acc_7), 4),
            "Corr": round(float(corr), 4),
            "MAE": round(float(mae), 4),
        }

    def __eval_classification(self, y_pred, y_true):
        pred = y_pred.cpu().detach().numpy()
        true = y_true.cpu().detach().numpy().reshape(-1)
        pred_cls = np.argmax(pred, axis=1)
        acc = accuracy_score(true, pred_cls)
        f1 = f1_score(true, pred_cls, average="weighted", zero_division=0)
        return {
            "Has0_acc_2": round(float(acc), 4),
            "Non0_acc_2": round(float(acc), 4),
            "Has0_F1_score": round(float(f1), 4),
            "Non0_F1_score": round(float(f1), 4),
            "Mult_acc_5": round(float(acc), 4),
            "Mult_acc_7": round(float(acc), 4),
            "Corr": 0.0,
            "MAE": 0.0,
        }

    def getMetics(self, dataset_name):
        return self.metrics_dict[dataset_name.upper()]
