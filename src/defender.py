#!/usr/bin/env python
# coding: utf-8

# # SecurityDefenderMLP

# In[2]:


from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
    confusion_matrix,
)


class SecurityDefenderMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 70,
        hidden_dims: tuple[int, ...] = (256, 128, 64), 
        # we have 70 feature in input we gonna pass it into the hiddn layers ( 256 -> 128 -> 64)
        dropout: float = 0.2,
    ):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim), # linear bayna y = Weight + b
                nn.BatchNorm1d(h_dim),# Scale the numbers in the neural network 
                nn.LeakyReLU(0.1),# not like Relu who turn negative values to 0 directly , this one multiple them by 0.1
                nn.Dropout(dropout), # randomly turn off 20% of the neural network so the model learn the attacks pattens , not memorizing 
            ])
            prev_dim = h_dim

        self.net = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, 1) # we have ione single output ( 0 - 1 )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.net(x)).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor: # the output is tensor
        self.eval() # switch the droupout to 100% and use BatchNorm1d so it lean the avrege 
        return torch.sigmoid(self.forward(x)) # the return of the output must be 0 or 1 we use segmoid 


def load_frozen_defender(
    checkpoint_path: str = "../checkpoints/defenders/defender_D0.pt",
    input_dim: int = 70,
    device: str = "cuda",
) -> SecurityDefenderMLP:

    # create a empty neural network and load the weights there  
    model = SecurityDefenderMLP(input_dim=input_dim).to(device) 
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True) # we fetch the weight from the .pt
    model.load_state_dict(state_dict)
    model.eval() # turn off the training mode (we turn off the droupout and batchNorm1d)

    # rana n9olo bli les parameters of the gonna be locked inside the gpu ( makach kifah nmodifiw les weights )
    for param in model.parameters():
        param.requires_grad = False
    return model


@torch.no_grad()
def evaluate_binary_classifier(
    model: SecurityDefenderMLP,
    X: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 4096,
    threshold: float = 0.5,
    device: str = "cuda",
) -> dict[str, float]:
    """Evaluates F1, ROC-AUC, Precision, Recall, and Clean FPR in batches to protect VRAM."""

    model.eval()
    probs_list = []
    for start in range(0, len(X), batch_size):
        bx = X[start : start + batch_size].to(device)
        probs_list.append(model.predict_proba(bx).cpu())

    probs = torch.cat(probs_list, dim=0).numpy()
    y_true = y.cpu().numpy()
    y_pred = (probs >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    clean_fpr = fp / max(1, (fp + tn))

    return {
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "clean_fpr": float(clean_fpr),
    }

# The Training Loop of the defender model 

def fit_defender(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int = 30,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: str = "cuda",
) -> SecurityDefenderMLP:
    """
    Trains SecurityDefenderMLP on X_def_train using a 90/10 stratified internal split,
    moderate class-imbalance weighting, cosine LR annealing, and gradient clipping.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # we hide 10 % of the x_def_train (x_val , y_val) and we question the model in each end of epoch  , the ai train with 90% remain
    idx_all = np.arange(len(X_train))
    tr_idx, val_idx = train_test_split(
        idx_all, test_size=0.10, stratify=y_train.numpy(), random_state=seed
    )

    X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
    X_val, y_val = X_train[val_idx], y_train[val_idx]

    # Square-root class weighting balances high attack recall with low clean FPR (< 2%)
    # bcs we have only 17 % attacks in the dataset  and 83% are benign we are making 
    # the ai get hurt everytime he miss real attack by 2.22 then a false alarm so the ai start chasing the attack
    n_pos = float((y_tr == 1).sum().item())
    n_neg = float((y_tr == 0).sum().item())
    pos_weight = torch.tensor([np.sqrt(n_neg / max(1.0, n_pos))], dtype=torch.float32, device=device)

    model = SecurityDefenderMLP(input_dim=X_train.shape[1]).to(device) # create new model of type ta3 defender w input layer dim is 70 

    # fix and update the weights after each epoch , 
    # the weight_decay make the weight 
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) 

    # make the learning rate shrink over each epoch , 
    # so we make big improvment in the early of the firsts epoch and tiny ones in the end
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) 


    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)# its comapre the prediction of the ai against the real label and score a loss 


    # We feed the Gpu a batch_size of 1024
    train_loader = DataLoader(
        TensorDataset(X_tr, y_tr.float()),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True, # lokan we have one last row at the end we can skip it due of Batch1norm bcs its cant calculate the variance using one row
    )

    best_val_f1 = -1.0
    best_state = None

    print(f"Training SecurityDefenderMLP on {device.upper()} | pos_weight={pos_weight.item():.2f}")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True) # tfasi les grandient from the last batch 
            logits = model(bx) # Ai guess the score of the rows 
            loss = criterion(logits, by) # then we calculate how it wrong 
            loss.backward() # go backwad and find the weights who make these mistakes 
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # the speed of searching for the parameters 
            optimizer.step() # apply new weights for the model
            running_loss += loss.item()

        scheduler.step() # ne9so chwiya l learning rate 
        val_metrics = evaluate_binary_classifier(model, X_val, y_val, device=device)

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            avg_loss = running_loss / len(train_loader)
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | Loss: {avg_loss:.4f} | "
                f"Val F1: {val_metrics['f1']:.4f} | Val AUC: {val_metrics['roc_auc']:.4f} | "
                f"Val FPR: {val_metrics['clean_fpr']:.2%}"
            )

    model.load_state_dict(best_state)
    model.to(device).eval()
    return model

# Train a boosted decistion tree on the same x_def_train so we use it in the phase 4 

def fit_xgboost_baseline(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    save_path: str = "../checkpoints/defenders/defender_D0_xgb.json",
    seed: int = 42,
) -> None:
    """Step 2.2: Trains non-neural XGBoost baseline defender for Phase 4 transfer testing."""

    print("\n--- Step 2.2: Training Secondary Non-Neural Baseline (XGBoost) ---")
    X_tr_np = X_train.numpy()
    y_tr_np = y_train.numpy()
    n_pos = (y_tr_np == 1).sum()
    n_neg = (y_tr_np == 0).sum()

    xgb_clf = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=float(np.sqrt(n_neg / max(1, n_pos))),
        tree_method="hist",
        device="cuda" if torch.cuda.is_available() else "cpu",
        eval_metric="logloss",
        random_state=seed,
    )
    xgb_clf.fit(X_tr_np, y_tr_np)

    probs = xgb_clf.predict_proba(X_test.numpy())[:, 1]
    y_true = y_test.numpy()
    y_pred = (probs >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    xgb_clf.save_model(save_path)
    print(
        f"XGBoost Test Results -> F1: {f1_score(y_true, y_pred):.4f} | "
        f"ROC-AUC: {roc_auc_score(y_true, probs):.4f} | "
        f"Clean FPR: {fp / max(1, fp + tn):.2%}"
    )
    print(f"Saved XGBoost baseline to: {save_path}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    bundle = torch.load("../data/processed_splits.pt", map_location="cpu", weights_only=True)

    # Step 2.1: Train Baseline PyTorch Defender D0
    d0_model = fit_defender(
        X_train=bundle["X_def_train"],
        y_train=bundle["y_def_train"],
        epochs=30,
        batch_size=1024,
        lr=1e-3,
        seed=42,
        device=device,
    )

    test_metrics = evaluate_binary_classifier(
        d0_model, bundle["X_test_final"], bundle["y_test_final"], device=device
    )
    print("\n=== Step 2.1 Final Held-Out Test Evaluation (Defender D0) ===")
    print(f"  Clean F1-Score : {test_metrics['f1']:.4f}  (Target: > 0.9500)")
    print(f"  ROC-AUC        : {test_metrics['roc_auc']:.4f}  (Target: > 0.9800)")
    print(f"  Precision      : {test_metrics['precision']:.4f}")
    print(f"  Recall         : {test_metrics['recall']:.4f}")
    print(f"  Clean FPR      : {test_metrics['clean_fpr']:.2%}  (Target: < 2.00%)")

    # Assert quality gates before publishing checkpoint
    assert test_metrics["f1"] > 0.95, f"F1 {test_metrics['f1']:.4f} below 0.95 target!"
    assert test_metrics["roc_auc"] > 0.98, f"ROC-AUC {test_metrics['roc_auc']:.4f} below 0.98 target!"
    assert test_metrics["clean_fpr"] < 0.02, f"Clean FPR {test_metrics['clean_fpr']:.2%} exceeds 2.0%!"

    # Save to both locations so Wassim's env.py loads it seamlessly
    for ckpt_path in ["../checkpoints/defenders/defender_D0.pt", "../checkpoints/defender_D0.pt"]:
        Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(d0_model.state_dict(), ckpt_path)
    print("\nPublished frozen-ready checkpoint: ../checkpoints/defenders/defender_D0.pt")

    # Step 2.2: Train secondary XGBoost baseline
    fit_xgboost_baseline(
        bundle["X_def_train"],
        bundle["y_def_train"],
        bundle["X_test_final"],
        bundle["y_test_final"],
    )

