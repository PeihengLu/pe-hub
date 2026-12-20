import sys
import os
import hashlib
import json
from pathlib import Path
from typing import Callable, List, Dict, Any, Optional, Tuple, cast
import pandas as pd
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset

import lightning.pytorch as pl  # type: ignore[reportMissingImports]

from pe_common.plugins import load_module_from_file
from pe_ensemble.models.vendor_path import resolve_vendor_models_path
from pe_ensemble.models import weights_registry
from pe_common.model_interface import BasePEModel
from pe_common.tunable import TunableParamSpec, tunable_categorical, tunable_float
from pe_ensemble.training.optimizers import build_torch_optimizer
from pe_common.constants import DEVICE, DATA_ROOT
from pe_common.sequence_utils import (
    reverse_complement,
    sanitize_dna_sequence,
)
from pe_common.training import (
    apply_fine_tune_freezing,
    build_lr_scheduler,
    dataloader_kwargs,
    first_hyperparam,
    fit_lightning_module,
    LightningTrainerConfig,
    pearson_spearman,
    regression_metrics,
    resolve_training_seed,
    seed_training_run,
)
from pe_common.splits import resolve_train_val_from_splits

from pe_ensemble.training.progress_log import log_training_best, make_epoch_logger, take_job_training_callbacks
from pe_ensemble.models.hparams import (
    iter_cv_training_folds,
    normalize_oped_hyperparameters,
    require_evaluate_weights,
    resolve_pretrained_weight_id,
)

_adapter = load_module_from_file(
    "pe_ensemble_plugin_oped_adapter",
    Path(__file__).resolve().parent / "adapter.py",
)


class _OPEDEncodedDataset(Dataset):
    def __init__(self, encoded_df: pd.DataFrame) -> None:
        feature_columns = [
            "Target",
            "PBS",
            "RT",
            "Target_o2",
            "PBS_o2",
            "RT_o2",
            "Target_o3",
            "PBS_o3",
            "RT_o3",
        ]
        self.features: List[np.ndarray] = [
            np.asarray(list(encoded_df[col]), dtype=np.int64) for col in feature_columns
        ]
        self.targets = encoded_df["Efficiency"].astype(float).to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, idx: int) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
        features = tuple(
            torch.tensor(feature[idx], dtype=torch.long) for feature in self.features
        )
        target = torch.tensor(self.targets[idx], dtype=torch.float32)
        return features, target


class _OPEDLightningRegressor(pl.LightningModule):
    def __init__(self, model: torch.nn.Module, hparams: Dict[str, Any]) -> None:
        super().__init__()
        self.model = model
        self.hparams_map = dict(hparams)
        self.criterion = torch.nn.MSELoss()

    def forward(self, inputs: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        pred, _ = self.model(inputs)
        return pred.squeeze(-1)

    def training_step(self, batch: Tuple[Tuple[torch.Tensor, ...], torch.Tensor], _batch_idx: int) -> torch.Tensor:
        inputs, target = batch
        pred = self.forward(inputs)
        loss = self.criterion(pred, target)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=False,
                 batch_size=target.shape[0])
        return loss

    def validation_step(
        self, batch: Tuple[Tuple[torch.Tensor, ...], torch.Tensor], _batch_idx: int
    ) -> torch.Tensor:
        inputs, target = batch
        pred = self.forward(inputs)
        loss = self.criterion(pred, target)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True,
                 batch_size=target.shape[0])
        return loss

    def configure_optimizers(self) -> Any:
        optimizer = build_torch_optimizer(
            self.model.parameters(),
            self.hparams_map,
            default_lr=3e-4,
            default_weight_decay=0.0,
        )
        scheduler = build_lr_scheduler(
            optimizer,
            scheduler_name=self.hparams_map.get("scheduler", "step"),
            scheduler_kwargs=self.hparams_map.get("scheduler_kwargs", {"step_size": 10, "gamma": 0.95}),
            max_epochs=int(first_hyperparam(self.hparams_map, "epoch_num", "epochs", default=100)),
        )
        if scheduler is None:
            return optimizer
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}

class OPEDModelWrapper(BasePEModel):
    """Wrapper for OPED (Order-based Prediction of Editing outcomes and Deletion) model"""

    @classmethod
    def build_architecture(cls, values: Any) -> Dict[str, Any]:
        def _has(k: str) -> bool:
            if not hasattr(values, "get") or k not in values:
                return False
            v = values[k]
            return v is not None and (not isinstance(v, str) or bool(v.strip()))

        out: Dict[str, Any] = {}
        if _has("embedding_size"):
            out["embedding_size"] = int(values["embedding_size"])
        if _has("ffn_dim"):
            out["hidden_size"] = [int(values["ffn_dim"])] * 3
        if _has("encoder_layers"):
            out["num_encoder_layers"] = [int(values["encoder_layers"])] * 3
        if _has("nhead"):
            out["nhead"] = int(values["nhead"])
        if _has("dropout"):
            out["drop_out"] = float(values["dropout"])
        return out

    @classmethod
    def architecture_from_cli(cls, args: Any) -> Dict[str, Any]:
        values: Dict[str, Any] = {}
        if getattr(args, "oped_embedding_size", None) is not None:
            values["embedding_size"] = args.oped_embedding_size
        if getattr(args, "oped_ffn_dim", None) is not None:
            values["ffn_dim"] = args.oped_ffn_dim
        if getattr(args, "oped_encoder_layers", None) is not None:
            values["encoder_layers"] = args.oped_encoder_layers
        if getattr(args, "oped_nhead", None) is not None:
            values["nhead"] = args.oped_nhead
        if getattr(args, "oped_dropout", None) is not None:
            values["dropout"] = args.oped_dropout
        return cls.build_architecture(values)

    @classmethod
    def tunable_parameters(cls) -> List[TunableParamSpec]:
        return [
            tunable_categorical(
                "batch_size",
                "Batch size",
                default_choices=(64, 128, 256),
                allowed_choices=(16, 32, 64, 128, 256, 512),
                description="Mini-batch size during training",
            ),
            tunable_categorical(
                "embedding_size",
                "Embedding size",
                default_choices=(32, 64, 128),
                allowed_choices=(16, 32, 64, 128, 256),
                description="Transformer token embedding dimension",
            ),
            tunable_categorical(
                "ffn_dim",
                "FFN dim",
                default_choices=(1024, 2048),
                allowed_choices=(256, 512, 1024, 2048, 4096),
                description="Feed-forward hidden width per branch",
            ),
            tunable_categorical(
                "encoder_layers",
                "Encoder layers",
                default_choices=(4, 6),
                allowed_choices=(2, 3, 4, 6, 8),
                description="Number of transformer encoder layers per branch",
            ),
            tunable_categorical(
                "nhead",
                "Attention heads",
                default_choices=(4, 8),
                allowed_choices=(2, 4, 8, 16),
                description="Number of multi-head attention heads (must divide embedding size)",
            ),
            tunable_float(
                "dropout",
                "Dropout",
                default_low=0.05,
                default_high=0.3,
                min_limit=0.0,
                max_limit=0.6,
                step=0.01,
                description="Dropout probability across transformer layers",
            ),
        ]

    # OPED ships its trained weights inside the vendor submodule. We load the
    # state_dict variant (decoupled from the PyTorch version), never the legacy
    # full-pickle artifacts which embed the original module paths.
    DEFAULT_WEIGHTS_RELPATH = (
        "oped",
        "pegRNA_PredictingCodes",
        "Model_Trained",
        "pegRNA_Model_Merged_saved.order3_decoder_weights.pt",
    )
    # Per-order k-mer vocab sizes (order1/2/3). The trained embeddings have
    # ntokens+1 rows (the +1 is the padding index), i.e. [5, 17, 65].
    MODEL_NTOKENS = [4, 16, 64]

    def __init__(self, device: torch.device = torch.device(DEVICE)):
        super().__init__('OPED', device)
        self.model_dir = None

    DEFAULT_WEIGHT_ID = "pegRNA_Model_Merged_saved.order3_decoder_weights"

    @staticmethod
    def list_available_weights() -> List[str]:
        """List registered OPED weight set IDs."""
        return weights_registry.list_weight_ids("oped")

    def load_weights_by_name(self, name: str) -> None:
        """Load a registered OPED weight set by ID, file path, or entry directory."""
        candidate = Path(name).expanduser()
        if candidate.is_file():
            self.load_model(str(candidate))
            return
        if candidate.is_dir():
            weights_file = candidate / "weights.pt"
            if weights_file.is_file():
                self.load_model(str(weights_file))
                return

        try:
            entry_dir = weights_registry.resolve_dir("oped", name)
            self.load_model(str(entry_dir / "weights.pt"))
            return
        except ValueError:
            pass

        model_root = resolve_vendor_models_path(
            "oped", "pegRNA_PredictingCodes", "Model_Trained"
        )
        target = model_root / (name if name.endswith(".pt") else f"{name}.pt")
        if target.is_file():
            self.load_model(str(target))
            return
        raise ValueError(
            f"Unknown OPED weights '{name}'. Available: {self.list_available_weights()}"
        )

    def _resolve_weights_path(self, model_path: Optional[str]) -> str:
        """Resolve a usable OPED state_dict path.

        Accepts an explicit file, a directory (searched for the weights file),
        or None (uses the bundled default inside vendor/models).
        """
        if model_path is None:
            try:
                entry_dir = weights_registry.resolve_dir("oped", self.DEFAULT_WEIGHT_ID)
                return str(entry_dir / "weights.pt")
            except ValueError:
                return str(resolve_vendor_models_path(*self.DEFAULT_WEIGHTS_RELPATH))

        candidate = Path(model_path).expanduser()
        if candidate.is_dir():
            if (candidate / "weights.pt").is_file():
                return str(candidate / "weights.pt")
            # Prefer the canonical state_dict file name if present, else the
            # first *_weights.pt in the directory.
            preferred = candidate / self.DEFAULT_WEIGHTS_RELPATH[-1]
            if preferred.is_file():
                return str(preferred)
            weight_files = sorted(candidate.glob("*_weights.pt"))
            if weight_files:
                return str(weight_files[0])
            raise FileNotFoundError(
                f"No OPED state_dict (*_weights.pt) found in directory {candidate}."
            )
        return str(candidate)

    def _load_state_dict(self, weights_path: str) -> Dict[str, torch.Tensor]:
        """Load an OPED state_dict, rejecting legacy full-pickle artifacts."""
        try:
            obj = torch.load(weights_path, map_location=self.device, weights_only=True)
        except Exception as exc:  # noqa: BLE001 - surface a clear, actionable error
            raise ValueError(
                f"Failed to load OPED weights as a state_dict from '{weights_path}'. "
                "OPED's legacy full-pickle files (e.g. '*.order3_decoder.pt' and "
                "'*_torch2.pt') are not compatible across PyTorch versions and must "
                "not be loaded directly. Convert them once with "
                "`python -m pe_ensemble.models.convert_oped_weights <pickle> <out_weights.pt>` "
                "and load the resulting state_dict instead."
            ) from exc

        if not isinstance(obj, dict) or not all(torch.is_tensor(v) for v in obj.values()):
            raise ValueError(
                f"File '{weights_path}' is not an OPED state_dict. Expected a dict of "
                "tensors; got a full pickled model. Convert it with "
                "`python -m pe_ensemble.models.convert_oped_weights` first."
            )
        return obj

    @staticmethod
    def _build_kmer_vocab(k: int) -> Dict[str, int]:
        if k <= 0:
            raise ValueError("k must be positive")

        vocab: Dict[str, int] = {}
        kmers = [""]
        alphabet = "ACGT"
        for _ in range(k):
            kmers = [prefix + base for prefix in kmers for base in alphabet]
        for idx, kmer in enumerate(kmers, start=1):
            vocab[kmer] = idx
        return vocab

    @staticmethod
    def _encode_kmers_with_padding(
        sequence: str, k: int, vocab: Dict[str, int], padded_len: int
    ) -> List[int]:
        padded_len = max(0, int(padded_len))
        sequence = sanitize_dna_sequence(sequence)
        if len(sequence) < k:
            return [0] * padded_len

        encoded = [vocab[sequence[i : i + k]] for i in range(0, len(sequence) - k + 1)]
        if len(encoded) < padded_len:
            encoded.extend([0] * (padded_len - len(encoded)))
        return encoded

    # Cas9 nick is 3 bp before the PAM (spacer index 17). DeepPE HT uses
    # 4 bp upstream → nick 21; longer endogenous targets keep the same
    # spacer-relative nick. Prefer substring match over a fixed index so
    # variable-length targets (full WT context) orient correctly.
    _OPED_NICK_INDEX = 21
    # Bump when tokenisation / orientation changes so ``use_cache`` pickles
    # from an older encoder are not reused.
    _ENCODING_REVISION = 5

    @staticmethod
    def _oped_nick_index(target_len: int) -> int:
        """Fallback nick index when PBS is not found as a target substring."""
        length = int(target_len)
        if length >= 350:
            return 165 + 17
        if length >= 200:
            # Shared endo PE-core window: spacer at offset 90 → nick 107.
            return 90 + 17
        return 4 + 17

    @staticmethod
    def _orient_pbs_rt_to_genomic(target: str, pbs: str, rt: str) -> Tuple[str, str]:
        """Return PBS/RT in the genomic binding-region orientation.

        The merged order-3 decoder was trained on DeepPE Library 1, where the
        column named ``3' extension sequence of pegRNA`` is already genomic
        (PBS equals the nick window on Target) and is encoded without RC.

        PE-DB ``format=oped`` follows that convention. Vendor ClinVar / Perl
        outputs store pegRNA-sense PBS/RT (RC of the nick window); those are
        flipped here so inference matches training.

        Prefer the nick-window match (avoids false hits on repetitive flanks),
        then an exact Target substring match. When both orientations appear,
        keep the match whose end is closest to the expected nick.
        """
        if not pbs or not target:
            return pbs, rt
        rc_pbs = reverse_complement(pbs)
        nick = OPEDModelWrapper._oped_nick_index(len(target))
        if len(target) >= nick and len(pbs) > 0:
            start = max(0, nick - len(pbs))
            genomic_pbs = target[start:nick]
            if genomic_pbs == pbs:
                return pbs, rt
            if rc_pbs and genomic_pbs == rc_pbs:
                return rc_pbs, reverse_complement(rt)

        pbs_end = target.find(pbs) + len(pbs) if pbs in target else None
        rc_end = (
            target.find(rc_pbs) + len(rc_pbs)
            if rc_pbs and rc_pbs in target
            else None
        )
        if pbs_end is not None and rc_end is None:
            return pbs, rt
        if rc_end is not None and pbs_end is None:
            return rc_pbs, reverse_complement(rt)
        if pbs_end is not None and rc_end is not None:
            if abs(rc_end - nick) < abs(pbs_end - nick):
                return rc_pbs, reverse_complement(rt)
            return pbs, rt
        return pbs, rt

    @staticmethod
    def _to_oped_numeric_df(df_oped: pd.DataFrame) -> pd.DataFrame:
        """Convert OPED sequences to encoded numeric format.

        PBS/RT are encoded in genomic binding-region orientation (DeepPE HT /
        PE-DB). PegRNA-sense vendor files are reverse-complemented first.

        Args:
            df_oped (pd.DataFrame): OPED sequences data

        Returns:
            pd.DataFrame: OPED sequences data in encoded numeric format
        """
        if df_oped.empty:
            empty_columns = pd.Index(
                [
                    "Target",
                    "PBS",
                    "RT",
                    "Target_o2",
                    "PBS_o2",
                    "RT_o2",
                    "Target_o3",
                    "PBS_o3",
                    "RT_o3",
                ]
            )
            return pd.DataFrame(
                columns=empty_columns
            )

        char2id = OPEDModelWrapper._build_kmer_vocab(1)
        char2id_o2 = OPEDModelWrapper._build_kmer_vocab(2)
        char2id_o3 = OPEDModelWrapper._build_kmer_vocab(3)

        target_series = df_oped["Target(47bp)"].astype(str).map(sanitize_dna_sequence)
        pbs_series = df_oped["PBS"].astype(str).map(sanitize_dna_sequence)
        rt_series = df_oped["RT"].astype(str).map(sanitize_dna_sequence)

        target_lengths = target_series.map(len).to_numpy(dtype=int)
        pbs_lengths = pbs_series.map(len).to_numpy(dtype=int)
        rt_lengths = rt_series.map(len).to_numpy(dtype=int)

        max_target_len = int(max(int(np.max(target_lengths)), 47))
        max_pbs_len = int(max(int(np.max(pbs_lengths)), 1))
        max_rt_len = int(max(int(np.max(rt_lengths)), 1))

        records = []
        for target, pbs, rt in zip(target_series, pbs_series, rt_series):
            target = sanitize_dna_sequence(target)
            pbs, rt = OPEDModelWrapper._orient_pbs_rt_to_genomic(target, pbs, rt)
            pbs = sanitize_dna_sequence(pbs)
            rt = sanitize_dna_sequence(rt)

            record = {
                "Target": OPEDModelWrapper._encode_kmers_with_padding(
                    target, 1, char2id, max_target_len
                ),
                "PBS": OPEDModelWrapper._encode_kmers_with_padding(
                    pbs, 1, char2id, max_pbs_len
                ),
                "RT": OPEDModelWrapper._encode_kmers_with_padding(
                    rt, 1, char2id, max_rt_len
                ),
                "Target_o2": OPEDModelWrapper._encode_kmers_with_padding(
                    target, 2, char2id_o2, max_target_len - 1
                ),
                "PBS_o2": OPEDModelWrapper._encode_kmers_with_padding(
                    pbs, 2, char2id_o2, max_pbs_len - 1
                ),
                "RT_o2": OPEDModelWrapper._encode_kmers_with_padding(
                    rt, 2, char2id_o2, max_rt_len - 1
                ),
                "Target_o3": OPEDModelWrapper._encode_kmers_with_padding(
                    target, 3, char2id_o3, max_target_len - 2
                ),
                "PBS_o3": OPEDModelWrapper._encode_kmers_with_padding(
                    pbs, 3, char2id_o3, max_pbs_len - 2
                ),
                "RT_o3": OPEDModelWrapper._encode_kmers_with_padding(
                    rt, 3, char2id_o3, max_rt_len - 2
                ),
            }
            records.append(record)

        return pd.DataFrame(records)

    @staticmethod
    def _build_cache_path(
        df: pd.DataFrame,
        target_len: int,
    ) -> Path:
        cache_dir = Path(DATA_ROOT) / "formatted" / "oped"
        cache_dir.mkdir(parents=True, exist_ok=True)

        params = (
            f"target_len={target_len}|encoding_rev={OPEDModelWrapper._ENCODING_REVISION}"
        )
        df_json = df.to_json(
            orient="split",
            date_format="iso",
            date_unit="ns",
            default_handler=str,
        )
        if df_json is None:
            df_json = ""
        df_signature = df_json.encode("utf-8")
        payload = params.encode("utf-8") + b"|" + df_signature
        stem = hashlib.sha256(payload).hexdigest()
        return cache_dir / f"{stem}.pkl"
    
    # Vendored pretrained decoder checkpoint hyperparameters (inferred from
    # ``pegRNA_Model_Merged_saved.order3_decoder_weights``).
    VENDOR_DECODER_HPARAMS = {
        "ntokens": [4, 16, 64],
        "embedding_size": 64,
        "hidden_size": [2048, 2048, 2048],
        "hidden_size_fully": [1024, 2048, 2048, 1024, 1024, 256],
        "output_size": 1,
        "nhead": 64,
        "num_encoder_layers": [1, 1, 1],
        "dropout": 0.1,
        "other_size": 0,
    }

    @staticmethod
    def _infer_architecture_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Infer OPED class + constructor kwargs from a portable state_dict."""
        is_encoder_decoder = any(key.startswith("encoder_decoder.") for key in state_dict)
        prefix = "encoder_decoder" if is_encoder_decoder else "encoder"

        embed_keys = sorted(
            key for key in state_dict if key.startswith("embedding.") and key.endswith(".weight")
        )
        if not embed_keys:
            raise ValueError("OPED state_dict is missing embedding weights")
        ntokens = [int(state_dict[key].shape[0]) - 1 for key in embed_keys]
        embedding_size = int(state_dict[embed_keys[0]].shape[1])

        # Per sequence type (Target/PBS/RT), take max depth across k-mer orders.
        n_seq = 3
        n_orders = len(ntokens)
        num_encoder_layers: List[int] = []
        hidden_size: List[int] = []
        for seq_i in range(n_seq):
            max_layers = 1
            ffn_dim = 2048
            for order_j in range(n_orders):
                mod = order_j * n_seq + seq_i
                layer_ids = [
                    int(key.split(".")[3])
                    for key in state_dict
                    if key.startswith(f"{prefix}.{mod}.layers.")
                ]
                if layer_ids:
                    max_layers = max(max_layers, max(layer_ids) + 1)
                linear1 = state_dict.get(f"{prefix}.{mod}.layers.0.linear1.weight")
                if linear1 is not None:
                    ffn_dim = int(linear1.shape[0])
            num_encoder_layers.append(max_layers)
            hidden_size.append(ffn_dim)

        # Fully-connected Sequential uses Linear at indices 0,3,6,...
        fc_out_sizes: List[int] = []
        idx = 0
        while f"fully_connected_layers.{idx}.weight" in state_dict:
            fc_out_sizes.append(int(state_dict[f"fully_connected_layers.{idx}.weight"].shape[0]))
            idx += 3
        if "fully_connected_layers.weight" in state_dict:
            hidden_size_fully = None
            output_size = int(state_dict["fully_connected_layers.weight"].shape[0])
        elif len(fc_out_sizes) <= 1:
            hidden_size_fully = None
            output_size = int(fc_out_sizes[0]) if fc_out_sizes else 1
        else:
            hidden_size_fully = fc_out_sizes[:-1]
            output_size = int(fc_out_sizes[-1])

        # Head count is not stored in the state_dict. The published merged
        # encoder-decoder order-3 checkpoint was scored (and loaded by vendor
        # ``load_model``) with nhead=64 at embedding_size=64 — Liu Fig. 2a
        # (r=0.769 / R=0.798 / MAE=4.28). PE-hub trains the encoder-only
        # Order-3 class with nhead=8; keep that default for non-decoder
        # checkpoints. Using 8 heads on the vendor decoder drops HT-test
        # Pearson from 0.769 to 0.734.
        if is_encoder_decoder and embedding_size == 64:
            nhead = 64
        else:
            nhead = 8
        if embedding_size % nhead != 0:
            for candidate in (8, 4, 2, 1):
                if embedding_size % candidate == 0:
                    nhead = candidate
                    break

        return {
            "kind": "encoder_decoder" if is_encoder_decoder else "encoder",
            "kwargs": {
                "ntokens": ntokens,
                "embedding_size": embedding_size,
                "hidden_size": hidden_size,
                "hidden_size_fully": hidden_size_fully,
                "output_size": output_size,
                "nhead": nhead,
                "num_encoder_layers": num_encoder_layers,
                "dropout": 0.1,
                "other_size": 0,
            },
        }

    def load_model(self, model_path: Optional[str] = None) -> None:
        """
        Load pre-trained OPED model from a state_dict.

        Args:
            model_path: Path to an OPED state_dict file (``*_weights.pt``) or a
                directory containing one. When ``None``, the weights bundled in
                ``vendor/models`` are used.

        Notes:
            Only state_dict files are supported. OPED's legacy full-pickle
            artifacts are version-fragile and are explicitly rejected; convert
            them once with ``pe_ensemble.models.convert_oped_weights``.

            Architecture is inferred from the checkpoint. The vendored
            ``order3_decoder`` weights are an encoder–decoder Order-3 model, not
            the encoder-only class.
        """
        (
            TransformerEncoderModelOrder3,
            TransformerEncoderDecoderModelOrder3,
        ) = _adapter.get_oped_model_classes()

        weights_path = self._resolve_weights_path(model_path)
        self.model_dir = os.path.dirname(weights_path)

        state_dict = self._load_state_dict(weights_path)
        arch = self._infer_architecture_from_state_dict(state_dict)
        metadata_path = Path(str(weights_path) + ".architecture.json")
        if metadata_path.is_file():
            # Head count/dropout cannot be recovered from tensor shapes. Keep
            # legacy vendor inference only for checkpoints without metadata.
            arch = json.loads(metadata_path.read_text())
        model_cls = (
            TransformerEncoderDecoderModelOrder3
            if arch["kind"] == "encoder_decoder"
            else TransformerEncoderModelOrder3
        )
        self.model = model_cls(**arch["kwargs"])
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        self.is_trained = True

    @classmethod
    def _architecture_for_model(cls, model: torch.nn.Module) -> Dict[str, Any]:
        arch = cls._infer_architecture_from_state_dict(model.state_dict())
        arch["kwargs"].update(
            nhead=int(model.nhead), dropout=float(model.dropout),
            other_size=int(model.other_size), softmax_bool=bool(model.softmax_bool),
        )
        return arch
    
    # OPED native sequence columns (output of PE-DB's oped converter).
    OPED_REQUIRED_COLUMNS = {"Target(47bp)", "PBS", "RT"}

    # model handles data loading and batching
    def prepare_data(self, df: pd.DataFrame, **kwargs) -> Any:
        """
        Prepare data for OPED model input by tokenizing native OPED sequences.

        Args:
            df: Native OPED dataframe with columns ``Target(47bp)``, ``PBS``,
                ``RT`` (and optionally ``Efficiency``). Fetch model-format data
                from PE-DB (``GET /api/filter?...&format=oped``). Train/test
                assignments come from PE-DB ``split`` columns, not this method.
            **kwargs:
                - target_len (int): target sequence length (default 47)
                - use_cache (bool): if True, reuse encoded data from cache

        Returns:
            Encoded OPED dataframe
        """
        target_len = int(kwargs.get("target_len", 47))
        use_cache = bool(kwargs.get("use_cache", False))

        cache_path = self._build_cache_path(
            df=df,
            target_len=target_len,
        )
        if use_cache and cache_path.exists():
            cached_obj = pd.read_pickle(cache_path)
            if not isinstance(cached_obj, pd.DataFrame):
                raise ValueError(
                    f"Invalid OPED cache format at {cache_path}. Expected DataFrame."
                )
            encoded_full = cached_obj
        else:
            if not self.OPED_REQUIRED_COLUMNS.issubset(df.columns):
                missing = sorted(self.OPED_REQUIRED_COLUMNS.difference(df.columns))
                raise ValueError(
                    "OPED expects native sequence columns; missing: "
                    f"{missing}. Fetch model-format data from PE-DB "
                    "(GET /api/filter?...&format=oped)."
                )
            if df.empty:
                raise ValueError("No valid rows after OPED data preparation.")

            # Tokenize the native OPED sequences. _to_oped_numeric_df returns a
            # fresh RangeIndex frame, so all attached columns use positional
            # alignment via to_numpy().
            encoded_full = self._to_oped_numeric_df(df)
            if "Efficiency" in df.columns:
                efficiency = pd.to_numeric(df["Efficiency"], errors="coerce")
                n_missing = int(efficiency.isna().sum())
                if n_missing:
                    raise ValueError(
                        f"{n_missing} row(s) have a missing/non-numeric 'Efficiency' "
                        "label. Filter these rows out upstream rather than training on "
                        "them; imputing them as 0 would teach the model that unmeasured "
                        "edits are inefficient."
                    )
                encoded_full["Efficiency"] = efficiency.to_numpy()
            else:
                # Prediction-only frames carry no label; keep the column so the
                # vendor batch builders find a consistent schema.
                encoded_full["Efficiency"] = np.zeros(len(df), dtype=float)
            for meta_col in ("split", "split_source", "original_fold"):
                if meta_col in df.columns:
                    encoded_full[meta_col] = df[meta_col].to_numpy()
            if use_cache:
                pd.to_pickle(encoded_full, cache_path)

        return encoded_full

    def prepare_training_frame(
        self,
        df: pd.DataFrame,
        *,
        progress_log: Optional[Callable[[str], None]] = None,
    ) -> Any:
        if progress_log is not None:
            progress_log(f"Tokenizing {len(df)} OPED sequences for training...")
        encoded = self.prepare_data(df)
        if progress_log is not None:
            progress_log(f"Encoded {len(encoded)} rows; starting training loop")
        return encoded

    def prepare_evaluation_frame(self, df: pd.DataFrame) -> Any:
        return self.prepare_data(df)

    def predict_on_frame(
        self,
        df: pd.DataFrame,
        *,
        progress_log: Optional[Callable[[str], None]] = None,
        cancel_check: Optional[Callable[[], None]] = None,
    ) -> List[float]:
        return self.predict(self.prepare_data(df))

    def predict(self, data: pd.DataFrame, batch_size: int = 1024) -> List[float]:
        """
        Make predictions using OPED model

        Args:
            data: Prepared DataFrame from prepare_data()
            batch_size: Maximum batch size for prediction (automatically scaled
                down for long target sequences to bound attention VRAM).

        Returns:
            List of predicted PE efficiencies
        """
        if not self.is_trained or self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        outputs = self._predict_encoded_df(self.model, data, batch_size=batch_size)
        return outputs.tolist()

    @staticmethod
    def _build_model_from_hparams(hparams: Dict[str, Any]) -> torch.nn.Module:
        (
            TransformerEncoderModelOrder3,
            TransformerEncoderDecoderModelOrder3,
        ) = _adapter.get_oped_model_classes()

        variant = hparams.get("model_variant", "encoder_decoder")
        model_classes = {"encoder": TransformerEncoderModelOrder3,
                         "encoder_decoder": TransformerEncoderDecoderModelOrder3}
        if variant not in model_classes:
            raise ValueError(f"Unknown OPED model_variant: {variant!r}")

        ntokens_value = hparams.get("ntokens", hparams.get("ntoken", [4, 16, 64]))
        if isinstance(ntokens_value, int):
            ntokens_value = [ntokens_value, 16, 64]

        if "hidden_size" in hparams:
            hidden_size = hparams["hidden_size"]
        elif "ffn_dim" in hparams:
            ffn_dim = int(hparams["ffn_dim"])
            hidden_size = [ffn_dim, ffn_dim, ffn_dim]
        else:
            hidden_size = [2048, 2048, 2048]

        if "num_encoder_layers" in hparams:
            num_encoder_layers = hparams["num_encoder_layers"]
        elif "encoder_layers" in hparams:
            layers = int(hparams["encoder_layers"])
            num_encoder_layers = [layers, layers, layers]
        else:
            num_encoder_layers = [6, 6, 6]

        embedding_size = int(hparams.get("embedding_size", 64))
        nhead = int(hparams.get("nhead", 8))
        if nhead <= 0 or embedding_size % nhead != 0:
            raise ValueError(
                f"OPED requires embedding_size % nhead == 0 "
                f"(got embedding_size={embedding_size}, nhead={nhead})"
            )

        model = model_classes[variant](
            ntokens=ntokens_value,
            embedding_size=embedding_size,
            hidden_size=hidden_size,
            hidden_size_fully=hparams.get("hidden_size_fully", None),
            output_size=int(hparams.get("output_size", 1)),
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            dropout=float(first_hyperparam(hparams, "drop_out", "dropout", default=0.1)),
            other_size=int(hparams.get("other_size", 0)),
        )
        return model

    @staticmethod
    def _batch_inputs_from_encoded_df(batch_df: pd.DataFrame, device: torch.device) -> Tuple[torch.Tensor, ...]:
        return (
            torch.tensor(list(batch_df["Target"]), device=device, dtype=torch.long),
            torch.tensor(list(batch_df["PBS"]), device=device, dtype=torch.long),
            torch.tensor(list(batch_df["RT"]), device=device, dtype=torch.long),
            torch.tensor(list(batch_df["Target_o2"]), device=device, dtype=torch.long),
            torch.tensor(list(batch_df["PBS_o2"]), device=device, dtype=torch.long),
            torch.tensor(list(batch_df["RT_o2"]), device=device, dtype=torch.long),
            torch.tensor(list(batch_df["Target_o3"]), device=device, dtype=torch.long),
            torch.tensor(list(batch_df["PBS_o3"]), device=device, dtype=torch.long),
            torch.tensor(list(batch_df["RT_o3"]), device=device, dtype=torch.long),
        )

    @staticmethod
    def _effective_inference_batch_size(
        encoded_df: pd.DataFrame,
        batch_size: int,
    ) -> int:
        """Scale inference batch size down for long targets to bound O(L^2) attention memory."""
        bs = max(1, int(batch_size))
        if encoded_df.empty:
            return bs
        max_len = 47
        for col in ("Target", "PBS", "RT"):
            if col in encoded_df.columns:
                first_val = encoded_df[col].iloc[0]
                if hasattr(first_val, "__len__"):
                    max_len = max(max_len, len(first_val))
        # Match the default 47 bp * batch_size=1024 attention element budget.
        budget = 1024 * 47 * 47
        scaled = max(1, budget // (max_len * max_len))
        return min(bs, scaled)

    def _predict_encoded_df(
        self,
        model: torch.nn.Module,
        encoded_df: pd.DataFrame,
        batch_size: int = 1024,
    ) -> np.ndarray:
        model.eval()
        eff_batch_size = self._effective_inference_batch_size(encoded_df, batch_size)
        outputs: List[float] = []
        with torch.no_grad():
            for start in range(0, len(encoded_df), eff_batch_size):
                xb = encoded_df.iloc[start : start + eff_batch_size, :]
                if xb.empty:
                    continue
                inputs = self._batch_inputs_from_encoded_df(xb, self.device)
                pred, _ = model(inputs)
                outputs.extend(pred.squeeze(-1).detach().cpu().numpy().tolist())
        return np.asarray(outputs, dtype=float)

    def _run_training_loop(
        self,
        model: torch.nn.Module,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        hparams: Dict[str, Any],
        *,
        progress_log: Optional[Any] = None,
        cancel_check: Optional[Any] = None,
        run_label: str = "",
    ) -> Tuple[torch.nn.Module, Dict[str, Any]]:
        batch_size = int(hparams.get("batch_size", 128))
        num_epochs = int(first_hyperparam(hparams, "epoch_num", "epochs", default=100))
        if progress_log is not None:
            label = f"{run_label} " if run_label else ""
            progress_log(
                f"{label}training {len(train_df)} train / {len(val_df)} val rows "
                f"(batch_size={batch_size}, max_epochs={num_epochs})"
            )
        grad_clip = float(hparams.get("grad_clip", 1.0))
        early_stopping_patience = int(hparams.get("early_stopping_patience", 10))
        early_stopping_delta = float(hparams.get("early_stopping_min_delta", 0.0))
        loader_kwargs = dataloader_kwargs(
            num_workers=hparams.get("num_workers"),
            pin_memory=self.device.type == "cuda",
        )
        train_loader = DataLoader(
            _OPEDEncodedDataset(train_df),
            batch_size=batch_size,
            shuffle=bool(hparams.get("reshuffle_each_epoch", True)),
            drop_last=False,
            **loader_kwargs,
        )
        val_loader = DataLoader(
            _OPEDEncodedDataset(val_df),
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            **loader_kwargs,
        )
        lightning_module = _OPEDLightningRegressor(model=model, hparams=hparams)
        metrics = fit_lightning_module(
            lightning_module,
            train_loader=train_loader,
            val_loader=val_loader,
            device=self.device,
            config=LightningTrainerConfig(
                max_epochs=num_epochs,
                grad_clip=grad_clip,
                patience=early_stopping_patience,
                min_delta=early_stopping_delta,
                enable_progress_bar=bool(hparams.get("progress_bar", False)),
                log_every_n_steps=int(hparams.get("log_every_n_steps", 25)),
                seed=resolve_training_seed(hparams),
            ),
            on_epoch_end=make_epoch_logger(
                progress_log,
                prefix=run_label,
                cancel_check=cancel_check,
            ),
        )
        if int(metrics["best_epoch"]) < 0 or not np.isfinite(float(metrics["best_val_loss"])):
            raise ValueError(
                "OPED training finished without a finite validation loss "
                "(often caused by all-pad PBS/RT encodings from very short sequences). "
                f"history_epochs={len(metrics.get('history') or [])}."
            )
        log_training_best(
            progress_log,
            best_epoch=int(metrics["best_epoch"]),
            best_val_loss=float(metrics["best_val_loss"]),
            prefix=run_label,
        )
        model = lightning_module.model
        return model, {
            "history": metrics["history"],
            "best_val_loss": float(metrics["best_val_loss"]),
            "best_epoch": int(metrics["best_epoch"]),
            "n_epochs_ran": int(metrics["n_epochs_ran"]),
        }

    def train(self, train_data: pd.DataFrame, val_data: Optional[pd.DataFrame] = None,
              hyperparameters: Optional[Dict[str, Any]] = None, freezing: bool = False) -> Dict[str, Any]:
        """
        Train OPED model
        
        Args:
            train_data: Training DataFrame with features and 'Efficiency' label
            val_data: Optional validation DataFrame
            hyperparameters: Training hyperparameters
            freezing: Whether to freeze the representation layers during training
        Returns:
            Dictionary with training results
        """
        # Assume caller provides OPED-encoded data (output of prepare_data).
        if "Efficiency" not in train_data.columns:
            raise ValueError("train_data must include 'Efficiency' column.")
        if val_data is not None and "Efficiency" not in val_data.columns:
            raise ValueError("val_data must include 'Efficiency' column.")

        default_params: Dict[str, Any] = {
            "model_variant": "encoder_decoder",
            "ntokens": [4, 16, 64],
            "embedding_size": 64,
            "hidden_size": [2048, 2048, 2048],
            "hidden_size_fully": None,
            "output_size": 1,
            "nhead": 8,
            "num_encoder_layers": [6, 6, 6],
            "drop_out": 0.1,
            "epoch_num": 100,
            "batch_size": 128,
            "lr": 3e-4,
            "weight_decay": 0.0,
            "other_size": 0,
            # Shared training controls
            "grad_clip": 1.0,
            "reshuffle_each_epoch": True,
            "early_stopping_patience": 10,
            "early_stopping_min_delta": 0.0,
            "scheduler": "step",
            "scheduler_kwargs": {"step_size": 10, "gamma": 0.95},
            "freezing": freezing,
        }
        hyperparameters, progress_log, cancel_check = take_job_training_callbacks(hyperparameters)
        if hyperparameters:
            # Resolve aliases before merging defaults; otherwise default
            # canonical keys silently shadow explicitly supplied aliases.
            default_params.update(normalize_oped_hyperparameters(hyperparameters))
        seed_training_run(default_params)

        freezing = bool(default_params.get("freezing", freezing))

        def build_trainable_model() -> torch.nn.Module:
            weight_id = resolve_pretrained_weight_id(
                default_params, default=self.DEFAULT_WEIGHT_ID
            )
            if weight_id:
                self.load_weights_by_name(weight_id)
                model_obj = self.model
                if model_obj is None:
                    raise ValueError("Failed to load OPED pretrained weights.")
                model_obj.train()
                return model_obj
            return self._build_model_from_hparams(default_params).to(self.device)

        def apply_freezing_if_needed(model_obj: torch.nn.Module) -> None:
            if not freezing:
                return
            fc_layers = getattr(model_obj, "fully_connected_layers", None)
            if isinstance(fc_layers, torch.nn.Module):
                apply_fine_tune_freezing(model_obj, fc_layers)
                return
            raise ValueError(
                "OPED freezing requested but model has no fully_connected_layers module."
            )

        source_df = train_data.copy().reset_index(drop=True)
        cv_reports: List[Dict[str, Any]] = []

        for fold_idx, fold_label, fold_train, fold_val in iter_cv_training_folds(
            source_df, val_data, cancel_check=cancel_check
        ):
            fold_model = build_trainable_model()
            apply_freezing_if_needed(fold_model)
            fold_model, fold_metrics = self._run_training_loop(
                fold_model,
                fold_train,
                fold_val,
                default_params,
                progress_log=progress_log,
                cancel_check=cancel_check,
                run_label=f"{fold_label} |",
            )
            fold_pred = self._predict_encoded_df(
                fold_model,
                fold_val.drop(columns=["Efficiency"], errors="ignore"),
                batch_size=int(default_params.get("batch_size", 128)),
            )
            fold_true = fold_val["Efficiency"].astype(float).to_numpy()
            fold_corr = pearson_spearman(fold_true.tolist(), fold_pred.tolist())
            cv_reports.append(
                {
                    "fold": fold_idx,
                    "fold_label": fold_label,
                    "n_train": int(len(fold_train)),
                    "n_val": int(len(fold_val)),
                    "best_epoch": int(fold_metrics["best_epoch"]),
                    "best_val_loss": float(fold_metrics["best_val_loss"]),
                    "val_pearson": float(fold_corr["pearson"]),
                    "val_spearman": float(fold_corr["spearman"]),
                }
            )

        final_train, final_val = resolve_train_val_from_splits(source_df, val_data)

        model = build_trainable_model()
        apply_freezing_if_needed(model)
        model, train_metrics = self._run_training_loop(
            model,
            final_train,
            final_val,
            default_params,
            progress_log=progress_log,
            cancel_check=cancel_check,
            run_label="final |",
        )
        val_pred = self._predict_encoded_df(
            model,
            final_val.drop(columns=["Efficiency"]),
            batch_size=int(default_params.get("batch_size", 128)),
        )
        val_true = final_val["Efficiency"].astype(float).to_numpy()
        val_corr = pearson_spearman(val_true.tolist(), val_pred.tolist())

        self.model = model
        self.is_trained = True

        architecture = self._architecture_for_model(model)
        # Fine-tuning uses the loaded architecture, not scratch defaults such
        # as nhead=8/depth=6. Report the architecture actually optimized.
        effective_params = dict(default_params)
        effective_params.update(architecture["kwargs"])
        effective_params["drop_out"] = effective_params.pop("dropout")
        effective_params["model_variant"] = architecture["kind"]
        result: Dict[str, Any] = {
            "status": "success",
            "hyperparameters": effective_params,
            "architecture": architecture,
            "best_epoch": int(train_metrics["best_epoch"]),
            "best_val_loss": float(train_metrics["best_val_loss"]),
            "val_pearson": float(val_corr["pearson"]),
            "val_spearman": float(val_corr["spearman"]),
            "n_train_final": int(len(final_train)),
            "n_val_final": int(len(final_val)),
        }
        if cv_reports:
            pearsons = [r["val_pearson"] for r in cv_reports if not np.isnan(r["val_pearson"])]
            spearmans = [r["val_spearman"] for r in cv_reports if not np.isnan(r["val_spearman"])]
            result["cross_validation"] = {
                "folds": cv_reports,
                "mean_val_pearson": float(np.mean(pearsons)) if pearsons else float("nan"),
                "mean_val_spearman": float(np.mean(spearmans)) if spearmans else float("nan"),
            }
        return result
    
    def evaluate(self, test_data: pd.DataFrame, weights: str) -> Dict[str, float]:
        """
        Evaluate OPED model using a registered weight set.

        Args:
            test_data: Test DataFrame with features and 'Efficiency' label
            weights: Registered weight set ID (see :meth:`list_available_weights`).

        Returns:
            Dictionary with evaluation metrics
        """
        weights = require_evaluate_weights(self, weights)
        self.load_weights_by_name(weights)

        # Assume caller provides OPED-encoded data (e.g. output of prepare_data).
        X_test = test_data.copy()
        y_test = X_test["Efficiency"].astype(float).reset_index(drop=True)
        X_test = X_test.drop(columns=["Efficiency"])

        outputs = self._predict_encoded_df(self.model, X_test, batch_size=1024).tolist()
        return regression_metrics(y_test.tolist(), outputs)
    
    def save_model(self, model_path: str) -> None:
        """
        Save trained OPED model
        
        Args:
            model_path: Path to save the model
        """
        if not self.is_trained:
            raise ValueError("No trained model to save.")
        
        # Create directory if needed
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save model state dict
        torch.save(self.model.state_dict(), model_path)
        arch = self._architecture_for_model(self.model)
        Path(str(model_path) + ".architecture.json").write_text(json.dumps(arch, indent=2) + "\n")
        
        print(f"Model saved to {model_path}")

    def save_to_registry(self, dest_dir) -> str:
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        self.save_model(str(dest / "weights.pt"))
        return "oped_state_dict"
    
    def get_model_info(self) -> Dict[str, Any]:
        """Return model metadata"""
        info = super().get_model_info()
        info.update({
            'model_type': 'Transformer (Order 3)',
            'architecture': 'Encoder-decoder Transformer (Order 3) with attention',
            'description': 'OPED model for predicting Prime Editing efficiency'
        })
        return info
