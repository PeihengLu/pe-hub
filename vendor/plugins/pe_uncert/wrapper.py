"""PE Ensemble wrapper around vendored crispAIPE.

``predict`` returns the Dirichlet mean of the edited outcome, one float per row.
Training honors ``epochs`` from the caller (the validation harness passes 1).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from pe_common.model_interface import BasePEModel
from pe_common.training import EarlyStopping, regression_metrics, run_supervised_training_loop

_PLUGIN_DIR = Path(__file__).resolve().parent
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))

from pe_uncert_models.models.crispAIPE import crispAIPE  # noqa: E402

ARTIFACT_NAME = "model.pt"
WEIGHT_FORMAT = "pe_uncert_weights"
LABEL_COLUMN = "edited_percentage"
_VOCAB = {"A": 0, "G": 1, "C": 2, "T": 3, "N": 4}
_LOCATION_COLUMNS = (
    "protospacer_location",
    "pbs_location",
    "rt_initial_location",
    "rt_mutated_location",
)


def _one_hot(sequence: str) -> np.ndarray:
    encoded = np.zeros((len(sequence), len(_VOCAB)), dtype=np.float32)
    for index, char in enumerate(sequence):
        encoded[index, _VOCAB.get(char, _VOCAB["N"])] = 1.0
    return encoded


def _mask(location: str, length: int) -> np.ndarray:
    mask = np.zeros(length, dtype=np.float32)
    start_text, end_text = str(location).strip("[]").split(",")
    start = max(0, min(length - 1, int(start_text)))
    end = max(0, min(length - 1, int(end_text)))
    if end < start:
        end = start
    mask[start : end + 1] = 1.0
    return mask


class PeUncertWrapper(BasePEModel):
    @classmethod
    def tunable_parameters(cls) -> List[Any]:
        from pe_common.tunable import tunable_categorical

        return [
            tunable_categorical(
                "batch_size",
                "Batch size",
                default_choices=(32, 64, 128),
                allowed_choices=(16, 32, 64, 128, 256),
                description="Mini-batch size during training",
            ),
            tunable_categorical(
                "dropout",
                "Dropout",
                default_choices=(0.0, 0.1, 0.2),
                allowed_choices=(0.0, 0.05, 0.1, 0.2, 0.3, 0.4),
                description="Dropout probability",
            ),
        ]

    def __init__(self, device=None, **kwargs):
        super().__init__(model_name="pe_uncert", device=device)
        self.model = None

    def _hparams(self, hyperparameters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        hp = hyperparameters or {}
        return {
            "input_dim": 5,
            "sequence_length": 99,
            "embedding_dim": int(hp.get("embedding_dim", 8)),
            "nhead": int(hp.get("nhead", 2)),
            "num_encoder_layers": int(hp.get("num_encoder_layers", 2)),
            "dim_feedforward": int(hp.get("dim_feedforward", 32)),
            "dropout": float(hp.get("dropout", 0.0)),
            "lr": float(hp.get("lr", 6e-4)),
            "batch_size": int(hp.get("batch_size", 32)),
        }

    def _build(self, hyperparameters: Optional[Dict[str, Any]] = None) -> None:
        self.model = crispAIPE(self._hparams(hyperparameters))
        self.model.to(self.device)

    def _numpy_pack(self, frame: pd.DataFrame) -> Dict[str, Any]:
        sequences = frame["initial_sequence"].astype(str).tolist()
        length = len(sequences[0]) if sequences else 99
        if sequences:
            initial = np.stack([_one_hot(seq) for seq in sequences])
            mutated = np.stack(
                [_one_hot(seq) for seq in frame["mutated_sequence"].astype(str).tolist()]
            )
            locations = [
                np.stack([_mask(value, length) for value in frame[column].tolist()])
                for column in _LOCATION_COLUMNS
            ]
        else:
            initial = np.zeros((0, length, 5), dtype=np.float32)
            mutated = np.zeros((0, length, 5), dtype=np.float32)
            locations = [np.zeros((0, length), dtype=np.float32) for _ in _LOCATION_COLUMNS]

        def column(name: str) -> np.ndarray:
            return pd.to_numeric(frame[name], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

        return {
            "initial": initial,
            "mutated": mutated,
            "total_read_count": column("total_read_count"),
            "edited": column("edited_percentage"),
            "unedited": column("unedited_percentage"),
            "indel": column("indel_percentage"),
            "locations": locations,
        }

    def _batch_tensors(self, pack: Dict[str, Any], start: int, end: int) -> Tuple[torch.Tensor, ...]:
        def tensor(array: np.ndarray) -> torch.Tensor:
            return torch.tensor(array[start:end], dtype=torch.float32, device=self.device)

        return (
            tensor(pack["initial"]),
            tensor(pack["mutated"]),
            tensor(pack["total_read_count"]),
            tensor(pack["edited"]),
            tensor(pack["unedited"]),
            tensor(pack["indel"]),
            *(tensor(mask) for mask in pack["locations"]),
        )

    def _tensors(self, frame: pd.DataFrame) -> Tuple[torch.Tensor, ...]:
        pack = self._numpy_pack(frame)
        return self._batch_tensors(pack, 0, len(pack["edited"]))

    def load_model(self, model_path: str) -> None:
        path = Path(model_path)
        if path.is_dir():
            path = path / ARTIFACT_NAME
        if not path.is_file():
            raise FileNotFoundError(path)
        if self.model is None:
            self._build()
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.is_trained = True

    def prepare_data(self, df: pd.DataFrame, **kwargs) -> Tuple[torch.Tensor, ...]:
        return self._tensors(df)

    def _edited_fraction(self, batch: Sequence[torch.Tensor]) -> List[float]:
        if self.model is None:
            self._build()
        assert self.model is not None
        self.model.eval()
        with torch.no_grad():
            _representation, alpha = self.model(batch)
            alpha = alpha.clamp(min=1e-6)
            edited = alpha[:, 0] / alpha.sum(dim=1)
        return [float(value) for value in edited.detach().cpu().tolist()]

    def predict(self, data: Any, batch_size: int = 32) -> List[float]:
        if isinstance(data, pd.DataFrame):
            return self._predict_frame(data, batch_size=batch_size)
        if len(data[0]) == 0:
            return []
        return self._edited_fraction(data)

    def _predict_frame(self, frame: pd.DataFrame, batch_size: int = 32) -> List[float]:
        pack = self._numpy_pack(frame)
        count = len(pack["edited"])
        if count == 0:
            return []
        if self.model is None:
            self._build()
        assert self.model is not None
        self.model.eval()
        predictions: List[float] = []
        step = max(1, int(batch_size))
        for start in range(0, count, step):
            batch = self._batch_tensors(pack, start, min(start + step, count))
            predictions.extend(self._edited_fraction(batch))
        return predictions

    def _train_val_frames(
        self, frame: pd.DataFrame
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        if "split" not in frame.columns:
            return frame.reset_index(drop=True), None
        labels = frame["split"].astype(str)
        train_frame = frame.loc[labels == "train"].reset_index(drop=True)
        val_frame = frame.loc[labels == "val"].reset_index(drop=True)
        if train_frame.empty:
            train_frame = frame.loc[labels != "test"].reset_index(drop=True)
        if train_frame.empty:
            train_frame = frame.reset_index(drop=True)
        return train_frame, (val_frame if not val_frame.empty else None)

    def _batch_spans(self, count: int, batch_size: int) -> List[Tuple[int, int]]:
        """Mini-batches. A trailing batch of one row is dropped so BatchNorm can train."""
        if count <= 0:
            return []
        step = max(1, int(batch_size))
        usable = count
        if count >= 2 and count % step == 1:
            usable = count - 1
        spans: List[Tuple[int, int]] = []
        for start in range(0, usable, step):
            end = min(start + step, usable)
            if end - start < 2 and count >= 2:
                continue
            spans.append((start, end))
        return spans or [(0, count)]

    def train(
        self,
        train_data: pd.DataFrame,
        val_data: Optional[pd.DataFrame] = None,
        hyperparameters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        hp = hyperparameters or {}
        epochs = max(1, int(hp.get("epochs", 1)))
        batch_size = max(1, int(hp.get("batch_size", 32)))
        if hp.get("load_pretrained"):
            self.load_weights_by_name(str(hp["weights"]))
        if self.model is None or not hp.get("load_pretrained"):
            self._build(hp)
        assert self.model is not None

        train_frame, split_val = self._train_val_frames(train_data)
        if val_data is not None and not val_data.empty:
            split_val = val_data.reset_index(drop=True)
        train_pack = self._numpy_pack(train_frame)
        val_pack = self._numpy_pack(split_val) if split_val is not None else None
        spans = self._batch_spans(len(train_pack["edited"]), batch_size)
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(hp.get("lr", 6e-4)),
            weight_decay=float(hp.get("weight_decay", 0.0)),
        )
        progress_log = hp.get("_job_progress_log")
        cancel_check = hp.get("_job_cancel_check")
        patience = hp.get("early_stopping_patience")
        early_stopping = (
            EarlyStopping(patience=max(1, int(patience)))
            if split_val is not None and patience is not None
            else None
        )

        def train_epoch(_epoch: int) -> float:
            if callable(cancel_check):
                cancel_check()
            self.model.train()
            order = np.random.permutation(len(train_pack["edited"]))
            shuffled = {key: value[order] if key != "locations" else [loc[order] for loc in value]
                        for key, value in train_pack.items()}
            losses: List[float] = []
            for start, end in spans:
                if callable(cancel_check):
                    cancel_check()
                batch = self._batch_tensors(shuffled, start, end)
                optimizer.zero_grad()
                predictions = self.model(batch)
                targets = batch[2], batch[3], batch[4], batch[5]
                loss, _logs = self.model.loss_function(predictions, targets)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            return float(np.mean(losses)) if losses else 0.0

        def validate_epoch(_epoch: int) -> Dict[str, float]:
            if val_pack is None:
                return {"val_loss": 0.0}
            self.model.eval()
            edited: List[float] = []
            losses: List[float] = []
            count = len(val_pack["edited"])
            with torch.no_grad():
                for start in range(0, count, max(1, batch_size)):
                    end = min(start + batch_size, count)
                    batch = self._batch_tensors(val_pack, start, end)
                    predictions = self.model(batch)
                    targets = batch[2], batch[3], batch[4], batch[5]
                    loss, _logs = self.model.loss_function(predictions, targets)
                    losses.append(float(loss.detach().cpu()))
                    edited.extend(self._edited_fraction(batch))
            metrics = regression_metrics(val_pack["edited"].tolist(), edited)
            spearman = float(metrics["spearman"])
            # Early stopping minimizes val_loss. Negating Spearman keeps the
            # checkpoint that Optuna will rank highest.
            val_loss = -spearman if spearman == spearman else float("inf")
            return {
                "val_loss": val_loss,
                "val_spearman": spearman,
                "val_nll": float(np.mean(losses)) if losses else float("inf"),
            }

        loop = run_supervised_training_loop(
            self.model,
            num_epochs=epochs,
            train_epoch_fn=train_epoch,
            validate_epoch_fn=validate_epoch,
            early_stopping=early_stopping,
            on_epoch_end=(
                (lambda row: progress_log(
                    f"epoch {int(row['epoch']) + 1}/{epochs} "
                    f"train_loss={row['train_loss']:.4f} "
                    f"val_spearman={row.get('val_spearman', float('nan')):.4f}"
                ))
                if callable(progress_log)
                else None
            ),
        )
        self.is_trained = True
        result: Dict[str, Any] = {
            "epochs": int(loop["n_epochs_ran"]),
            "loss": float(loop["history"][-1]["train_loss"]) if loop["history"] else 0.0,
            "best_epoch": int(loop["best_epoch"]),
        }
        if split_val is not None and loop["history"]:
            best_epoch = int(loop["best_epoch"])
            best = loop["history"][best_epoch if best_epoch >= 0 else -1]
            result["val_spearman"] = float(best.get("val_spearman", float("nan")))
            result["val_nll"] = float(best.get("val_nll", float("nan")))
        return result

    def evaluate(self, test_data: pd.DataFrame, weights: str) -> Dict[str, float]:
        self.load_weights_by_name(weights)
        predictions = self.predict(test_data, batch_size=32)
        y_true = test_data[LABEL_COLUMN].astype(float).tolist()
        return regression_metrics(y_true, predictions)

    def save_model(self, model_path: str) -> None:
        if self.model is None:
            self._build()
        assert self.model is not None
        path = Path(model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def save_to_registry(self, dest_dir) -> str:
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        self.save_model(str(dest / ARTIFACT_NAME))
        return WEIGHT_FORMAT

    def load_weights_by_name(self, name: str) -> None:
        from pe_ensemble.models import weights_registry

        entry_dir = weights_registry.resolve_dir("pe_uncert", name)
        self.load_model(str(entry_dir / ARTIFACT_NAME))

    @staticmethod
    def list_available_weights() -> List[str]:
        from pe_ensemble.models import weights_registry

        return weights_registry.list_weight_ids("pe_uncert")
