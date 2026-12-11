#!/usr/bin/env python
# coding: utf-8

# # STEP 1 : 

# ### Read the csv files and print first rows

# In[ ]:


import pandas as pd

df1 = pd.read_csv("../data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")

print("The name is Friday-WorkingHours-Afternoon-DDos")
display(df1.head())

df2 = pd.read_csv("../data/raw/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv")
print("The name is Friday-WorkingHours-Afternoon-DDos")
display(df2.head())


# ### Clean and binarize the data ( 0 = no-attack , 1 = attack)

# In[ ]:


import glob
from pathlib import Path
import numpy as np
import pandas as pd


def merge_cicids_files(
    raw_dir: str = "../data/raw",
    output_path: str = "../data/processed/cicids2017_merged.csv",
) -> None:
    csv_files = sorted(glob.glob(f"{raw_dir}/*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}/")

    print(f"Found {len(csv_files)} CSV files in {raw_dir}/:\n")
    dfs = []

    for file_path in csv_files:
        df_part = pd.read_csv(file_path, encoding="latin1", low_memory=False)
        df_part.columns = df_part.columns.str.strip()

        if "Label" not in df_part.columns:
            raise KeyError(f"'Label' column not found in {file_path}")

        df_part["Label"] = df_part["Label"].astype(str).str.strip()
        unique_labels = df_part["Label"].unique().tolist()
        print(f"  - {Path(file_path).name}: {len(df_part):,} rows | Labels: {unique_labels}")
        dfs.append(df_part)

    print("\nMerging all files into one DataFrame...")
    merged_df = pd.concat(dfs, ignore_index=True)
    del dfs 

    # Clean broken infinity/NaN values and exact duplicate rows
    before_clean = len(merged_df)
    merged_df = merged_df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
    print(f"Removed {before_clean - len(merged_df):,} NaN ,Inf, duplicate rows.")

    # 0 = non-attack , 1 = attack 
    merged_df["binary_label"] = (merged_df["Label"].str.upper() != "BENIGN").astype(np.int64)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(output_path, index=False)

    print(f"\nSaved merged dataset to: {output_path}")
    print(f"Total rows: {len(merged_df):,} | Total columns: {merged_df.shape[1]}")
    print("\n--- Multi-Class Breakdown ('Label') ---")
    print(merged_df["Label"].value_counts())
    print("\n--- Binary Breakdown ('binary_label': 0=Non-Attack, 1=Attack) ---")
    print(merged_df["binary_label"].value_counts())


if __name__ == "__main__":
    merge_cicids_files()


# #### Multi class breakdown

# In[15]:


merged_df = pd.read_csv("../data/processed/cicids2017_merged.csv")

print("\n--- Multi-Class Breakdown ('Label') ---")
print(merged_df["Label"].value_counts())
print("\n--- Binary Breakdown ('binary_label': 0=Non-Attack, 1=Attack) ---")
print(merged_df["binary_label"].value_counts())


# ### Execute the strict 4-way stratified split before scaling ( no data leakage )

# In[2]:


import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path

def split_and_scale_dataset(
    merged_csv_path: str = "../data/processed/cicids2017_merged.csv",
    seed: int = 42,
) -> dict: 


    # 1. Load merged CSV and separate features X from both label columns
    df = pd.read_csv(merged_csv_path, low_memory=False) # low_memory = false tell pd to read the csv without guessing the type 
    y_raw = df["binary_label"].to_numpy(dtype=np.int64)
    X_df = df.drop(columns=["Label", "binary_label"]).astype(np.float32) # remove the label and binary_label so without leak the data 
    del df  



    active_cols = X_df.std(axis=0) > 1e-8
    X_df = X_df.loc[:, active_cols]
    feature_names = list(X_df.columns)
    X_raw = X_df.to_numpy(dtype=np.float32)
    del X_df



    # split the data  (40% / 25% / 15% / 20%)
    X_def, X_rem, y_def, y_rem = train_test_split(
        X_raw, y_raw, test_size=0.60, stratify=y_raw, random_state=seed
    )
    X_att_all, X_temp, y_att_all, y_temp = train_test_split(
        X_rem, y_rem, train_size=25.0 / 60.0, stratify=y_rem, random_state=seed
    )
    X_hard, X_test, y_hard, y_test = train_test_split(
        X_temp, y_temp, train_size=15.0 / 35.0, stratify=y_temp, random_state=seed
    )
    del X_raw, X_rem, X_temp

    # at the end we gonna have x_def , x_hard , x_test , x_att_malicious

    # Keep just the label of malicious attack in the att split 
    X_att_malicious = X_att_all[y_att_all == 1]
    del X_att_all, y_att_all


    # Fit MinMaxScaler on D_def_train 
    scaler = MinMaxScaler(clip=False) 

    # clip = false mean that the we dont cut the range value if the test numbers are larger then 
    # the train values its scale it to numbers greater then 1.00 , the same goes to the smaller values under 0.00 
    # if its clip = true he clip all the value btw [0-1] this clip gonna work in the .transform() and .fit_transform() learn from his data

    X_def_s = scaler.fit_transform(X_def).astype(np.float32) # learn the pattern in the data then apply in the data

    # Save the fitted MinMaxScaler so we can use the same scaler live in the vm 
    scaler_path = Path("../data/scaler.joblib")
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path)

    # Apply the patterns we have learned in the data
    X_att_s = scaler.transform(X_att_malicious).astype(np.float32)
    X_hard_s = scaler.transform(X_hard).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)

    # Convert NumPy arrays to PyTorch Tensors matching the Shared Interface Contract 
    splits = {
        "X_def_train": torch.from_numpy(X_def_s),                
        "y_def_train": torch.from_numpy(y_def).to(torch.int64),  
        "X_att_train": torch.from_numpy(X_att_s),                
        "X_hard_pool": torch.from_numpy(X_hard_s),               
        "y_hard_pool": torch.from_numpy(y_hard).to(torch.int64), 
        "X_test_final": torch.from_numpy(X_test_s),              
        "y_test_final": torch.from_numpy(y_test).to(torch.int64),
        "feature_names": feature_names,
    }

    # Verification printout (AI GENERATED)
    print("=== 4-Way Split & Scaling Verification ===")
    print(f"X_def_train : {tuple(splits['X_def_train'].shape)} | Attack ratio: {y_def.mean():.2%}")
    print(f"X_att_train : {tuple(splits['X_att_train'].shape)} | Attack ratio: 100.00% (filtered y == 1)")
    print(f"X_hard_pool : {tuple(splits['X_hard_pool'].shape)} | Attack ratio: {y_hard.mean():.2%}")
    print(f"X_test_final: {tuple(splits['X_test_final'].shape)} | Attack ratio: {y_test.mean():.2%}")
    print(f"X_def_train min/max : [{X_def_s.min():.4f}, {X_def_s.max():.4f}]")
    print(f"X_hard_train min/max : [{X_hard_s.min():.4f}, {X_hard_s.max():.4f}](unclipped)")
    print(f"X_test_final min/max: [{X_test_s.min():.4f}, {X_test_s.max():.4f}] (unclipped)")
    return splits


if __name__ == "__main__":
    splits = split_and_scale_dataset()


# ### Build mutability masks and export

# In[4]:


print(f"Active features ({len(splits['feature_names'])}):")
print(splits["feature_names"])


# In[ ]:


# In reinforcement learning, if you give an AI attacker full freedom to edit every number in a spreadsheet,
# it will cheat—a problem called reward hacking. For example, the attacker might change the Destination Port from 80 (web traffic) to 443,
# or change Total Bytes to -500. That would fool your Defender AI, but in the real world that packet would crash and never reach the victim server.

# (imm_idx) Column can't be changed , they are forbidden to touch such as Destination port or protocol 
# (mono_idx) Column which can just be Increased only such as total forward (fwr) Packets , they can just go up ,  no down
# (bi_idx) Column can be Increase or Decrease such as Flow IAT Mean ( the delay between packets )

from pathlib import Path
import numpy as np
import torch

# Ensure 'splits' from the previous cell is stored in memory
if "splits" not in globals() or splits is None:
    splits = split_and_scale_dataset()


def assign_mutability_masks(feature_names: list[str]) -> tuple[list[int], list[int], list[int]]:

    imm_idx, mono_idx, bi_idx = [], [], []

    imm_keywords = ("port", "protocol", "header length")
    mono_keywords = (
        "total", "count", "packets", "length", "bytes",
        "flag", "bulk", "subflow", "act_data", "min_seg_size",
    )

    for i, col in enumerate(feature_names):
        c = col.lower().strip()
        if any(k in c for k in imm_keywords):
            imm_idx.append(i)
        elif any(k in c for k in mono_keywords):
            mono_idx.append(i)
        else:
            bi_idx.append(i)

    # Nverifiyiw ida ga3 les features are correctly get values and do not overlap with zero 

    assert len(imm_idx) + len(mono_idx) + len(bi_idx) == len(feature_names)
    assert len(set(imm_idx) & set(mono_idx)) == 0
    assert len(set(imm_idx) & set(bi_idx)) == 0
    assert len(set(mono_idx) & set(bi_idx)) == 0


    return imm_idx, mono_idx, bi_idx


# Njibo les noms ta3 les features w nkhdmo biha f la fonction

feature_names = splits["feature_names"]
imm_idx, mono_idx, bi_idx = assign_mutability_masks(feature_names)

# Compute 1st & 99th percentile bounds strictly on X_def_train (Zero Data Leakage)

X_def_np = splits["X_def_train"].numpy()
lower_bounds = np.percentile(X_def_np, 1, axis=0).astype(np.float32)
upper_bounds = np.percentile(X_def_np, 99, axis=0).astype(np.float32)

# Fallback for sparse flag features where 1st == 99th percentile == 0.0

col_max = X_def_np.max(axis=0).astype(np.float32)
upper_bounds = np.where(upper_bounds <= lower_bounds, col_max, upper_bounds)
upper_bounds = np.maximum(upper_bounds, lower_bounds + 1e-6)

# Add masks and check if we are using float32 bound tensors to 'splits' (Shared Interface Contract) what we gonna share ana w wassim

splits["imm_idx"] = imm_idx
splits["mono_idx"] = mono_idx
splits["bi_idx"] = bi_idx
splits["lower_bounds"] = torch.from_numpy(lower_bounds).to(torch.float32)
splits["upper_bounds"] = torch.from_numpy(upper_bounds).to(torch.float32)

# Final contract assertions before saving ( rana nchofo esq les keys ga3 rahom dakhel splits )
required_keys = [
    "X_def_train", "y_def_train", "X_att_train",
    "X_hard_pool", "y_hard_pool", "X_test_final", "y_test_final",
    "imm_idx", "mono_idx", "bi_idx", "lower_bounds", "upper_bounds",
]
for k in required_keys:
    assert k in splits, f"Missing required key: {k}"

for tensor_key in ["X_def_train", "X_att_train", "X_hard_pool", "X_test_final", "lower_bounds", "upper_bounds"]:
    assert splits[tensor_key].dtype == torch.float32, f"{tensor_key} must be float32!"
    assert not torch.isnan(splits[tensor_key]).any(), f"NaN detected in {tensor_key}!"

# Export bundle to root data/ folder (../data/processed_splits.pt from notebook)
export_path = Path("../data/processed_splits.pt")
export_path.parent.mkdir(parents=True, exist_ok=True)
torch.save(splits, export_path)

print(f"=== Exported {export_path.resolve()} ===")
print(f"Immutable ({len(imm_idx)})    : {[feature_names[i] for i in imm_idx]}")
print(f"Monotonic ({len(mono_idx)})   : {[feature_names[i] for i in mono_idx[:6]]} ...")
print(f"Bidirectional ({len(bi_idx)}): {[feature_names[i] for i in bi_idx[:6]]} ...")
print(f"Bounds shape       : {tuple(splits['lower_bounds'].shape)} | dtype: {splits['lower_bounds'].dtype}")


# In[ ]:


get_ipython().run_line_magic('pip', 'install nbconvert')
get_ipython().system('jupyter nbconvert --to script data.ipynb')
get_ipython().system('jupyter nbconvert --to script defender.ipynb')

