from pathlib import Path
import joblib
import numpy as np
import pytest
import torch

from src.defender import SecurityDefenderMLP, load_frozen_defender

# Anchor all paths to the repository root so pytest works from any working directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = PROJECT_ROOT / "data" / "processed_splits.pt"
SCALER_PATH = PROJECT_ROOT / "data" / "scaler.joblib"
D0_CKPT_PATH = PROJECT_ROOT / "checkpoints" / "defenders" / "defender_D0.pt"
XGB_CKPT_PATH = PROJECT_ROOT / "checkpoints" / "defenders" / "defender_D0_xgb.json"


@pytest.fixture(scope="module")
def splits_bundle() -> dict:
    assert SPLITS_PATH.exists(), f"Missing Phase 1 bundle: {SPLITS_PATH}"
    return torch.load(SPLITS_PATH, map_location="cpu", weights_only=True)


def test_processed_splits_contract_and_shapes(splits_bundle: dict) -> None:
    """Verifies all Shared Interface Contract keys, shapes, dtypes, and zero-NaN guarantees."""
    required_keys = [
        "X_def_train", "y_def_train",
        "X_att_train",
        "X_hard_pool", "y_hard_pool",
        "X_test_final", "y_test_final",
        "imm_idx", "mono_idx", "bi_idx",
        "lower_bounds", "upper_bounds",
        "feature_names",
    ]
    for key in required_keys:
        assert key in splits_bundle, f"Missing required key in processed_splits.pt: {key}"

    # Verify exact confirmed CIC-IDS2017 shapes (d = 70)
    assert tuple(splits_bundle["X_def_train"].shape) == (1008319, 70)
    assert tuple(splits_bundle["y_def_train"].shape) == (1008319,)
    assert tuple(splits_bundle["X_att_train"].shape) == (106435, 70)
    assert tuple(splits_bundle["X_hard_pool"].shape) == (378120, 70)
    assert tuple(splits_bundle["y_hard_pool"].shape) == (378120,)
    assert tuple(splits_bundle["X_test_final"].shape) == (504160, 70)
    assert tuple(splits_bundle["y_test_final"].shape) == (504160,)
    assert tuple(splits_bundle["lower_bounds"].shape) == (70,)
    assert tuple(splits_bundle["upper_bounds"].shape) == (70,)
    assert len(splits_bundle["feature_names"]) == 70

    # Verify strict PyTorch dtypes and zero NaN/Inf corruption
    float_keys = [
        "X_def_train", "X_att_train", "X_hard_pool", "X_test_final",
        "lower_bounds", "upper_bounds",
    ]
    for k in float_keys:
        tensor = splits_bundle[k]
        assert tensor.dtype == torch.float32, f"{k} must be torch.float32, got {tensor.dtype}"
        assert torch.isfinite(tensor).all(), f"NaN or Inf found in {k}"

    for k in ["y_def_train", "y_hard_pool", "y_test_final"]:
        assert splits_bundle[k].dtype == torch.int64, f"{k} must be torch.int64"

    # Verify zero-leakage scaling bounds on X_def_train
    assert splits_bundle["X_def_train"].min().item() >= -1e-6
    assert splits_bundle["X_def_train"].max().item() <= 1.0 + 1e-6


def test_mutability_masks_partition(splits_bundle: dict) -> None:
    """Verifies imm_idx (4), mono_idx (41), and bi_idx (25) partition all 70 columns with zero overlap."""
    imm = set(splits_bundle["imm_idx"])
    mono = set(splits_bundle["mono_idx"])
    bi = set(splits_bundle["bi_idx"])

    assert len(imm) == 4, f"Expected 4 immutable features, got {len(imm)}"
    assert len(mono) == 41, f"Expected 41 monotonic features, got {len(mono)}"
    assert len(bi) == 25, f"Expected 25 bidirectional features, got {len(bi)}"

    assert len(imm & mono) == 0
    assert len(imm & bi) == 0
    assert len(mono & bi) == 0
    assert (imm | mono | bi) == set(range(70))

    # Verify lower_bounds < upper_bounds for every column
    low = splits_bundle["lower_bounds"]
    high = splits_bundle["upper_bounds"]
    assert (low < high).all(), "Every feature must satisfy lower_bounds < upper_bounds"


def test_live_flow_scaler_artifact(splits_bundle: dict) -> None:
    """Verifies data/scaler.joblib exists, uses clip=False, and matches X_def_train scaling."""
    assert SCALER_PATH.exists(), f"Missing Phase 5 scaler artifact: {SCALER_PATH}"
    scaler = joblib.load(SCALER_PATH)

    assert scaler.clip is False, "MinMaxScaler must have clip=False"
    assert scaler.n_features_in_ == 70, f"Expected 70 features in scaler, got {scaler.n_features_in_}"

    # Round-trip consistency check on a slice of X_def_train
    sample_scaled = splits_bundle["X_def_train"][:32].numpy()
    raw_reconstructed = scaler.inverse_transform(sample_scaled)
    rescaled = scaler.transform(raw_reconstructed).astype(np.float32)
    assert np.allclose(sample_scaled, rescaled, atol=1e-5)


def test_defender_mlp_interface_and_freeze_invariance() -> None:
    """
    Verifies SecurityDefenderMLP forward/predict_proba signatures and proves
    load_frozen_defender locks all weights and BatchNorm1d buffers bit-for-bit.
    """
    assert D0_CKPT_PATH.exists(), f"Missing Baseline Defender D0 checkpoint: {D0_CKPT_PATH}"
    assert XGB_CKPT_PATH.exists(), f"Missing XGBoost baseline checkpoint: {XGB_CKPT_PATH}"

    defender = load_frozen_defender(checkpoint_path=str(D0_CKPT_PATH), input_dim=70, device="cpu")
    assert defender.training is False, "Frozen defender must be in eval() mode"

    for name, param in defender.named_parameters():
        assert param.requires_grad is False, f"Parameter {name} still has requires_grad=True!"

    # Snapshot byte representations of all weights and BatchNorm1d running buffers
    initial_state_bytes = {
        k: v.detach().cpu().numpy().tobytes()
        for k, v in defender.state_dict().items()
    }

    # Simulate 100 RL environment queries with shifting input distributions
    rng = torch.Generator().manual_seed(42)
    for step in range(100):
        x_batch = torch.randn((64, 70), generator=rng) * (step + 1)
        logits = defender.forward(x_batch)
        probs = defender.predict_proba(x_batch)

        assert tuple(logits.shape) == (64,)
        assert tuple(probs.shape) == (64,)
        assert probs.dtype == torch.float32
        assert (probs >= 0.0).all() and (probs <= 1.0).all()

    # Confirm zero drift in any parameter or BatchNorm1d running_mean / running_var buffer
    for k, v in defender.state_dict().items():
        after_bytes = v.detach().cpu().numpy().tobytes()
        assert initial_state_bytes[k] == after_bytes, f"State buffer drifted during queries: {k}"