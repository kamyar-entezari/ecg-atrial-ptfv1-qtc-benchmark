from __future__ import annotations

import argparse
import json
import math
import re
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

import models_tabular as mt
import protocol as proto

try:
    from tqdm import tqdm

    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

    class tqdm:  # type: ignore[no-redef]
        def __init__(self, iterable=None, total=None, desc="", **kwargs):
            self.iterable = iterable

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def update(self, n=1):
            pass

        def set_postfix(self, *args, **kwargs):
            pass

        def __iter__(self):
            return iter(self.iterable or [])


try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

ALL_MODELS = ("d1_st", "d1_mt", "d1_a7", "d2_cnn", "d2_conf", "d2_xlead", "d3_10s")
ATRIAL7_LEADS = ("I", "II", "III", "AVL", "AVF", "V1", "V2")


# ==============================================================================
# DATA LOADING & STRICT ALIGNMENT VERIFICATION (Fold 10 NEVER LOADED!)
# ==============================================================================


def _has_token(val: object, token: str) -> int:
    if pd.isna(val):
        return 0
    s = str(val).upper()
    return int(re.search(rf"(?<![A-Z0-9]){re.escape(token.upper())}(?![A-Z0-9])", s) is not None)


def load_meta_and_beats_f19(cfg: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray, list[str], dict[str, Any]]:
    """
    Load Track A metadata + median beats strictly for Folds 1-9 (Fold 10 dropped & asserted absent).
    Also merges STTC auxiliary target from cohort_primary.csv for multi-task regularization.
    """
    df_a = mt.add_track_a_derived_features(proto.load_track(cfg, "A", include_test=False))
    assert 10 not in set(df_a["strat_fold"].astype(int).unique().tolist()), "Fold 10 leaked!"

    # Merge diagnostic_classes_ge50 from cohort_primary.csv to build y_aux_sttc
    cohort_path = proto.resolve_path("data/processed/" + Path(cfg["paths"]["cohort_primary_out"]).name)
    coh = pd.read_csv(cohort_path, usecols=["ecg_id", "diagnostic_classes_ge50"], low_memory=False)
    coh["y_aux_sttc"] = coh["diagnostic_classes_ge50"].map(lambda v: _has_token(v, "STTC")).astype(np.int64)
    df_a = df_a.merge(coh[["ecg_id", "y_aux_sttc"]], on="ecg_id", how="left", validate="one_to_one")
    assert df_a["y_aux_sttc"].notna().all(), "Missing STTC merge rows!"
    df_a["y_aux_sttc"] = df_a["y_aux_sttc"].astype(np.int64)

    # Load beats_500hz.npz and align strictly by ecg_id
    beats_path = proto.resolve_path("data/processed/beats_500hz.npz")
    bz = np.load(beats_path, allow_pickle=False)
    beats_all = bz["beats"]
    ecg_ids_b = bz["ecg_ids"].astype(np.int64)
    lead_names = [str(x).strip().upper() for x in bz["lead_names"]]
    pre_samples = int(bz["pre_samples"])
    assert np.isfinite(beats_all).all(), "Non-finite values in beats_500hz.npz!"

    id_to_bidx = {int(eid): i for i, eid in enumerate(ecg_ids_b)}
    row_indices = np.array([id_to_bidx[int(eid)] for eid in df_a["ecg_id"].to_numpy()], dtype=np.int64)
    beats_f19 = beats_all[row_indices].astype(np.float32, copy=True)

    # Audit P-wave window coverage on Folds 1-8 ONLY
    s_cfg = cfg["seq"]
    roi_s = int(s_cfg.get("p_roi_start_idx", 0))
    roi_e = int(s_cfg.get("p_roi_end_idx", 168))
    f18 = df_a["strat_fold"].isin(range(1, 9)).to_numpy()
    p_on = pd.to_numeric(df_a.loc[f18, "p_on_idx"], errors="coerce").to_numpy(dtype=np.float64)
    p_off = pd.to_numeric(df_a.loc[f18, "p_off_idx"], errors="coerce").to_numpy(dtype=np.float64)
    valid_p = np.isfinite(p_on) & np.isfinite(p_off) & (p_on >= 0) & (p_off >= 0)
    win_audit = {
        "pre_samples": pre_samples,
        "p_roi_start_idx": roi_s,
        "p_roi_end_idx": roi_e,
        "p_roi_ms": [int((roi_s - pre_samples) * 2), int((roi_e - pre_samples) * 2)],
        "old_320_20_clipped_pon_f18": int((p_on[valid_p] < 15).sum()),
        "old_320_20_clipped_poff_f18": int((p_off[valid_p] > 165).sum()),
        "active_roi_clipped_pon_f18": int((p_on[valid_p] < roi_s).sum()),
        "active_roi_clipped_poff_f18": int((p_off[valid_p] > roi_e).sum()),
        "p_on_min_max_f18": [int(np.min(p_on[valid_p])), int(np.max(p_on[valid_p]))],
        "p_off_min_max_f18": [int(np.min(p_off[valid_p])), int(np.max(p_off[valid_p]))],
        "n_valid_p_f18": int(valid_p.sum()),
    }
    return df_a, beats_f19, lead_names, win_audit


def _verify_fold_signal_alignment(
    sig_fold: np.ndarray,
    qc_eids: np.ndarray,
    df_fold: pd.DataFrame,
    beats_f19: np.ndarray,
    rpeaks_npz: Any,
    fold_id: int,
    lead_idx_ii: int = 1,
) -> float:
    """Verify 10s signal rows match ecg_id ordering by correlating extracted beats with beats_500hz.npz."""
    id_to_pos = {int(e): i for i, e in enumerate(qc_eids)}
    sample_df = df_fold.head(min(4, len(df_fold)))
    corrs = []
    for pos, row in sample_df.iterrows():
        eid = int(row["ecg_id"])
        key = str(eid)
        if key not in rpeaks_npz.files:
            continue
        rp = np.asarray(rpeaks_npz[key], dtype=np.int64)
        srow = id_to_pos[eid]
        segs = []
        for r in rp:
            if r - 175 >= 0 and r + 301 <= sig_fold.shape[2]:
                segs.append(sig_fold[srow, lead_idx_ii, r - 175 : r + 301])
        if not segs:
            continue
        med_seg = np.median(np.stack(segs, axis=0), axis=0).astype(np.float64)
        ref_seg = beats_f19[pos, lead_idx_ii, :].astype(np.float64)
        # Check centered window [-100..+100 ms] around R-peak to allow Pass 0 minor shifts
        ms = med_seg[125:225]
        rs = ref_seg[125:225]
        if np.std(ms) > 1e-6 and np.std(rs) > 1e-6:
            c = float(np.corrcoef(ms, rs)[0, 1])
            corrs.append(c)
    if not corrs:
        return 0.0
    return float(np.median(corrs))


def load_10s_signals_250hz_f19(
    df_a: pd.DataFrame,
    beats_f19: np.ndarray,
    cfg: dict[str, Any],
) -> np.ndarray:
    """
    Load Folds 1-9 raw clean 10s ECGs ONLY (fold_10.npy NEVER opened!),
    anti-alias downsample 500 Hz -> 250 Hz via pairwise averaging (12 x 2500),
    and programmatically verify row-to-ecg_id alignment against median beats.
    """
    sig_dir = proto.resolve_path("data/processed/signals_clean_uv")
    qc_path = proto.resolve_path("data/processed/preprocess_qc.csv")
    rp_path = proto.resolve_path("data/processed/rpeaks_500hz.npz")

    qc = pd.read_csv(qc_path, low_memory=False)
    pass_col = "qc_pass" if "qc_pass" in qc.columns else [c for c in qc.columns if "pass" in c.lower()][0]
    qc_ok = qc.loc[qc[pass_col].astype(bool)].copy()

    rpeaks_npz = np.load(rp_path, allow_pickle=False)
    out = np.empty((len(df_a), 12, 2500), dtype=np.float16)
    f_arr = df_a["strat_fold"].astype(int).to_numpy()
    assert 10 not in set(f_arr.tolist()), "Attempted to load Fold 10 into 10s signals!"

    folds_to_load = sorted(set(f_arr.tolist()))
    with tqdm(folds_to_load, desc="  Load 10s F1-9 -> 250Hz", leave=False, ncols=96) as pbar:
        for fid in pbar:
            assert fid != 10
            fpath = sig_dir / f"fold_{fid:02d}.npy"
            arr = np.load(fpath)  # (N_f, 12, 5000) float32
            dst_idx = np.where(f_arr == fid)[0]
            df_f = df_a.iloc[dst_idx]

            qc_f_orig = qc_ok.loc[qc_ok["strat_fold"].astype(int) == fid, "ecg_id"].astype(np.int64).to_numpy()
            assert arr.shape[0] == len(qc_f_orig) == len(df_f), (
                f"Fold {fid} count mismatch: npy={arr.shape[0]}, qc={len(qc_f_orig)}, df={len(df_f)}"
            )

            # Check original qc order first; if correlation fails, try sorted ecg_id order
            df_f_reset = df_f.reset_index(drop=True)
            beats_f_sub = beats_f19[dst_idx]
            med_c = _verify_fold_signal_alignment(arr, qc_f_orig, df_f_reset, beats_f_sub, rpeaks_npz, fid)
            eids_used = qc_f_orig
            if med_c < 0.70:
                qc_f_sorted = np.sort(qc_f_orig)
                med_c_s = _verify_fold_signal_alignment(arr, qc_f_sorted, df_f_reset, beats_f_sub, rpeaks_npz, fid)
                if med_c_s > med_c and med_c_s >= 0.70:
                    eids_used = qc_f_sorted
                    med_c = med_c_s
                else:
                    raise RuntimeError(
                        f"Fold {fid} 10s signal alignment check FAILED (orig r={med_c:.3f}, sorted r={med_c_s:.3f})!"
                    )

            id_to_npy = {int(e): i for i, e in enumerate(eids_used)}
            src_order = np.array([id_to_npy[int(e)] for e in df_f["ecg_id"].to_numpy()], dtype=np.int64)
            # Pairwise mean anti-alias downsample 5000 -> 2500 (250 Hz)
            ds_arr = arr[src_order].reshape(len(dst_idx), 12, 2500, 2).mean(axis=3)
            out[dst_idx] = ds_arr.astype(np.float16)
            pbar.set_postfix(fold=fid, corr=f"{med_c:.3f}")

    assert np.isfinite(out).all(), "Non-finite values in downsampled 10s signals!"
    return out


# ==============================================================================
# ECG-SPECIFIC GPU AUGMENTATIONS (Train ONLY — no vertical flip or time reverse!)
# ==============================================================================


def augment_ecg_batch_gpu(
    x: torch.Tensor,
    fs_hz: float,
    non_v1_idx: list[int],
    lead_std_t: torch.Tensor,
    aug_cfg: dict[str, Any],
) -> torch.Tensor:
    """
    Vectorized GPU ECG augmentations applied in normalized physical-uV space.
    Strictly preserves polarity (no vertical flip) and temporal order (no reversal).
    """
    B, C, T = x.shape
    dev = x.device
    dt = x.dtype
    out = x

    # 1) Mild temporal shift (+-10 ms) with replicate edge-padding (safe for P-wave ROI)
    max_shift = max(1, int(round(float(aug_cfg.get("shift_ms", 10.0)) * fs_hz / 1000.0)))
    shifts = torch.randint(-max_shift, max_shift + 1, (B,), device=dev)
    t_base = torch.arange(T, device=dev).unsqueeze(0)
    idx = (t_base - shifts.unsqueeze(1)).clamp(0, T - 1).unsqueeze(1).expand(B, C, T)
    out = torch.gather(out, 2, idx)

    # 2) Mild global amplitude scaling (0.90 - 1.10)
    s_lo = float(aug_cfg.get("scale_min", 0.90))
    s_hi = float(aug_cfg.get("scale_max", 1.10))
    scale = torch.empty((B, 1, 1), device=dev, dtype=dt).uniform_(s_lo, s_hi)
    out = out * scale

    # 3) Mild Gaussian noise (5 - 15 uV scaled by train-fold per-lead std)
    n_lo = float(aug_cfg.get("noise_uv_min", 5.0))
    n_hi = float(aug_cfg.get("noise_uv_max", 15.0))
    n_amp = torch.empty((B, 1, 1), device=dev, dtype=dt).uniform_(n_lo, n_hi)
    inv_std = (1.0 / lead_std_t.clamp(min=1.0)).to(dt).view(1, C, 1)
    out = out + torch.randn_like(out) * (n_amp * inv_std)

    # 4) Low-frequency sinusoidal baseline drift (0.1 - 0.3 Hz, small uV amplitude)
    d_lo = float(aug_cfg.get("drift_uv_min", 5.0))
    d_hi = float(aug_cfg.get("drift_uv_max", 20.0))
    f_lo = float(aug_cfg.get("drift_freq_min_hz", 0.10))
    f_hi = float(aug_cfg.get("drift_freq_max_hz", 0.30))
    t_sec = (torch.arange(T, device=dev, dtype=torch.float32) / float(fs_hz)).view(1, 1, T)
    freq = torch.empty((B, 1, 1), device=dev, dtype=torch.float32).uniform_(f_lo, f_hi)
    phase = torch.empty((B, C, 1), device=dev, dtype=torch.float32).uniform_(0.0, 2.0 * math.pi)
    d_amp = torch.empty((B, 1, 1), device=dev, dtype=torch.float32).uniform_(d_lo, d_hi)
    drift = d_amp * torch.sin(2.0 * math.pi * freq * t_sec + phase)
    out = out + (drift * inv_std.float()).to(dt)

    # 5) Random 1-lead dropout (strictly non-V1 leads so PTFV1 lead is preserved)
    drop_p = float(aug_cfg.get("lead_drop_prob", 0.25))
    if drop_p > 0.0 and len(non_v1_idx) > 0 and C > 1:
        do_drop = torch.rand((B,), device=dev) < drop_p
        if do_drop.any():
            nv = torch.tensor(non_v1_idx, device=dev, dtype=torch.long)
            pick = nv[torch.randint(0, len(nv), (int(do_drop.sum().item()),), device=dev)]
            b_ids = torch.where(do_drop)[0]
            out = out.clone()
            out[b_ids, pick, :] = 0.0
    return out


# ==============================================================================
# ARCHITECTURES: D1 (SE-ResNet), D2 (CNN / Conformer / Cross-Lead), D3 (10s)
# ==============================================================================


class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hid = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, hid)
        self.fc2 = nn.Linear(hid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=-1)
        s = torch.sigmoid(self.fc2(F.silu(self.fc1(s)))).unsqueeze(-1)
        return x * s


class SEResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int = 1, dropout: float = 0.30) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.silu(h + self.shortcut(x))


class MultiTaskHead(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int = 128, n_bin: int = 4, dropout: float = 0.35, use_age: bool = True) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(),
        )
        self.bin_head = nn.Linear(emb_dim, n_bin)
        self.age_head = nn.Linear(emb_dim, 1) if use_age else None

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        emb = self.proj(feat)
        logits = self.bin_head(emb)
        age = self.age_head(emb).squeeze(-1) if self.age_head is not None else None
        return logits, age, emb


class PWaveSEResNet1D(nn.Module):
    """D1: 3-block 1D-SE-ResNet (32 -> 64 -> 128, k=7,5,3, Global Avg+Max Pool)."""

    def __init__(self, in_ch: int = 12, n_bin: int = 4, use_age: bool = True, dropout: float = 0.30) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
        )
        self.b1 = SEResBlock1D(32, 32, kernel_size=7, stride=1, dropout=dropout)
        self.b2 = SEResBlock1D(32, 64, kernel_size=5, stride=2, dropout=dropout)
        self.b3 = SEResBlock1D(64, 128, kernel_size=3, stride=2, dropout=dropout)
        self.head = MultiTaskHead(256, emb_dim=128, n_bin=n_bin, dropout=min(0.40, dropout + 0.05), use_age=use_age)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        h = self.b3(self.b2(self.b1(self.stem(x))))
        feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.head(feat)


class DWSepConv1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int = 1, dropout: float = 0.25) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv1d(in_ch, in_ch, kernel_size, stride=stride, padding=pad, groups=in_ch, bias=False)
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(F.silu(self.bn(self.pw(self.dw(x)))))


class SinusoidalPosEnc(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :].to(x.dtype)


class ConformerBlock1D(nn.Module):
    """Lightweight Conformer block: Macaron FFN(1/2) -> MHSA -> DW-Conv(k=15, GLU) -> FFN(1/2)."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, ffn_dim: int = 256, conv_k: int = 15, dropout: float = 0.28) -> None:
        super().__init__()
        self.ff1_ln = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )
        self.attn_ln = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)

        self.conv_ln = nn.LayerNorm(d_model)
        self.conv_pw1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self.conv_dw = nn.Conv1d(d_model, d_model, kernel_size=conv_k, padding=conv_k // 2, groups=d_model, bias=False)
        self.conv_bn = nn.BatchNorm1d(d_model)
        self.conv_pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.conv_drop = nn.Dropout(dropout)

        self.ff2_ln = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )
        self.final_ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.ff1_ln(x))
        xn = self.attn_ln(x)
        ao, _ = self.attn(xn, xn, xn, need_weights=False)
        x = x + self.attn_drop(ao)

        c = self.conv_ln(x).transpose(1, 2)
        c = F.glu(self.conv_pw1(c), dim=1)
        c = F.silu(self.conv_bn(self.conv_dw(c)))
        c = self.conv_drop(self.conv_pw2(c)).transpose(1, 2)
        x = x + c

        x = x + 0.5 * self.ff2(self.ff2_ln(x))
        return self.final_ln(x)


class BeatCNNConformer1D(nn.Module):
    """D2: 1D DW-Sep CNN Frontend (~60 tokens from 476 samples) + optional Conformer blocks."""

    def __init__(self, in_ch: int = 12, d_model: int = 64, use_conformer: bool = True, n_blocks: int = 2, n_bin: int = 4, dropout: float = 0.28) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, d_model, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
        )
        self.fe1 = DWSepConv1D(d_model, d_model, kernel_size=9, stride=2, dropout=dropout)
        self.fe2 = DWSepConv1D(d_model, d_model, kernel_size=7, stride=2, dropout=dropout)  # 476 -> ~60 tokens
        self.use_conformer = use_conformer
        if use_conformer:
            self.pos = SinusoidalPosEnc(d_model, max_len=128)
            self.blocks = nn.ModuleList(
                [ConformerBlock1D(d_model=d_model, n_heads=4, ffn_dim=d_model * 4, conv_k=15, dropout=dropout) for _ in range(n_blocks)]
            )
        self.head = MultiTaskHead(d_model * 2, emb_dim=128, n_bin=n_bin, dropout=0.35, use_age=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        h = self.fe2(self.fe1(self.stem(x)))  # [B, D, ~60]
        if self.use_conformer:
            t = self.pos(h.transpose(1, 2))
            for blk in self.blocks:
                t = blk(t)
            h = t.transpose(1, 2)
        feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.head(feat)


class CrossLeadConformer1D(nn.Module):
    """D2b: Shared per-lead temporal encoder + atrial/ventricular split + Cross-Lead Attention across 12 leads."""

    def __init__(self, n_leads: int = 12, d_model: int = 64, n_bin: int = 4, dropout: float = 0.28) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            DWSepConv1D(32, 48, kernel_size=7, stride=2, dropout=dropout),
            DWSepConv1D(48, d_model, kernel_size=5, stride=2, dropout=dropout),  # 476 -> 60
        )
        # Preserve atrial (first ~35% = [-350..-14 ms]) vs ventricular (rest) representation per lead
        self.lead_proj = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.lead_emb = nn.Parameter(torch.randn(1, n_leads, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 4, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.xlead_attn = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.pool_q = nn.Linear(d_model, 1)
        self.head = MultiTaskHead(d_model * 2, emb_dim=128, n_bin=n_bin, dropout=0.35, use_age=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        B, L, T = x.shape
        h = self.enc(x.reshape(B * L, 1, T))  # [B*L, D, T']
        split = max(1, int(round(h.size(-1) * 0.35)))
        atrial = h[:, :, :split].mean(dim=-1)
        vent = h[:, :, split:].mean(dim=-1)
        tok = self.lead_proj(torch.cat([atrial, vent], dim=1)).reshape(B, L, -1) + self.lead_emb
        tok = self.xlead_attn(tok)  # [B, 12, D]
        w = torch.softmax(self.pool_q(tok), dim=1)
        attn_pool = (tok * w).sum(dim=1)
        max_pool = tok.amax(dim=1)
        return self.head(torch.cat([attn_pool, max_pool], dim=1))


class Full10sSEResNet1D(nn.Module):
    """D3: 10s 250 Hz raw-signal 4-stage 1D-SE-ResNet with multi-task heads."""

    def __init__(self, in_ch: int = 12, n_bin: int = 4, dropout: float = 0.30) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),  # 2500 -> 625
        )
        self.b1 = SEResBlock1D(32, 48, kernel_size=9, stride=2, dropout=dropout)   # 313
        self.b2 = SEResBlock1D(48, 64, kernel_size=7, stride=2, dropout=dropout)   # 157
        self.b3 = SEResBlock1D(64, 96, kernel_size=5, stride=2, dropout=dropout)   # 79
        self.b4 = SEResBlock1D(96, 128, kernel_size=3, stride=2, dropout=dropout)  # 40
        self.head = MultiTaskHead(256, emb_dim=128, n_bin=n_bin, dropout=0.35, use_age=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        h = self.b4(self.b3(self.b2(self.b1(self.stem(x)))))
        feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.head(feat)


def build_model(model_id: str, n_ch: int, dropout: float) -> nn.Module:
    if model_id == "d1_st":
        return PWaveSEResNet1D(in_ch=n_ch, n_bin=1, use_age=False, dropout=dropout)
    if model_id in ("d1_mt", "d1_a7"):
        return PWaveSEResNet1D(in_ch=n_ch, n_bin=4, use_age=True, dropout=dropout)
    if model_id == "d2_cnn":
        return BeatCNNConformer1D(in_ch=n_ch, d_model=64, use_conformer=False, n_bin=4, dropout=dropout)
    if model_id == "d2_conf":
        return BeatCNNConformer1D(in_ch=n_ch, d_model=64, use_conformer=True, n_blocks=2, n_bin=4, dropout=dropout)
    if model_id == "d2_xlead":
        return CrossLeadConformer1D(n_leads=n_ch, d_model=64, n_bin=4, dropout=dropout)
    if model_id == "d3_10s":
        return Full10sSEResNet1D(in_ch=n_ch, n_bin=4, dropout=dropout)
    raise ValueError(f"Unknown model_id: {model_id}")


# ==============================================================================
# TRAINING ENGINE (bf16 AMP, GPU-resident tensors, zero Fold 9 ES leakage!)
# ==============================================================================


def _compute_pos_weight(y_tr_col: np.ndarray, mode: str) -> float:
    n_pos = max(int(y_tr_col.sum()), 1)
    n_neg = max(int((1 - y_tr_col).sum()), 1)
    ratio = n_neg / n_pos
    return math.sqrt(ratio) if mode == "sqrt" else ratio


def train_cv_model(
    model_id: str,
    X_all_cpu: np.ndarray,
    df_a: pd.DataFrame,
    lead_subset: list[int],
    fs_hz: float,
    non_v1_idx: list[int],
    primary_target: str,
    cfg: dict[str, Any],
    device: torch.device,
    use_bf16: bool,
    seeds: list[int],
    save_embeddings: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    s_cfg = cfg["seq"]
    aug_cfg = s_cfg["aug"]
    is_10s = model_id == "d3_10s"
    is_mt = model_id != "d1_st"

    bin_targets = [primary_target]
    if is_mt:
        for aux_t in ("y_primary", "y_aux_lvh", "y_aux_mi", "y_aux_sttc"):
            if aux_t != primary_target:
                bin_targets.append(aux_t)

    aux_w_cfg = s_cfg.get("aux_weights", {})
    loss_weights = [1.0] + [float(aux_w_cfg.get(t, 0.25)) for t in bin_targets[1:]]
    age_w = float(aux_w_cfg.get("age_z", 0.15)) if is_mt else 0.0

    # Keep exact base tensor in GPU VRAM for maximum throughput (10s is ~721 MB bf16!)
    X_sub = X_all_cpu[:, lead_subset, :]
    if is_10s:
        X_gpu = torch.from_numpy(X_sub).to(device=device, dtype=torch.bfloat16 if use_bf16 else torch.float32)
    else:
        X_gpu = torch.from_numpy(X_sub.astype(np.float32)).to(device=device)

    folds_arr = df_a["strat_fold"].astype(int).to_numpy()
    assert 10 not in set(folds_arr.tolist())
    cv_mask = np.isin(folds_arr, list(range(1, 9)))
    f9_idx = np.where(folds_arr == 9)[0]
    cv_indices_global = np.where(cv_mask)[0]
    global_to_cv = {int(g): i for i, g in enumerate(cv_indices_global)}
    n_cv = len(cv_indices_global)
    n_f9 = len(f9_idx)

    y_mat = np.stack([df_a[t].astype(np.float32).to_numpy() for t in bin_targets], axis=1)
    age_raw = pd.to_numeric(df_a["age_clean"], errors="coerce").to_numpy(dtype=np.float32)
    y_primary_cv = df_a.iloc[cv_indices_global][primary_target].astype(int).to_numpy()
    y_primary_f9 = df_a.iloc[f9_idx][primary_target].astype(int).to_numpy()
    folds_cv = folds_arr[cv_indices_global]

    bs = int(s_cfg.get("batch_size_10s" if is_10s else "batch_size_beat", 64 if is_10s else 128))
    max_ep = int(s_cfg.get("max_epochs_10s" if is_10s else "max_epochs_beat", 32 if is_10s else 45))
    patience = int(s_cfg.get("patience_10s" if is_10s else "patience_beat", 8 if is_10s else 10))
    lr = float(s_cfg.get("lr", 1e-3))
    wd = float(s_cfg.get("weight_decay", 1e-2))
    dropout = float(s_cfg.get("dropout", 0.30))
    pw_mode = str(s_cfg.get("pos_weight_mode", "sqrt"))

    oof_seeds = np.zeros((len(seeds), n_cv), dtype=np.float64)
    f9_seeds = np.zeros((len(seeds), n_f9), dtype=np.float64)
    tr_aucs_all: list[float] = []
    va_aucs_by_seed: list[list[float]] = []
    emb_oof_seeds = np.zeros((len(seeds), n_cv, 128), dtype=np.float32) if save_embeddings else None
    emb_f9_seeds = np.zeros((len(seeds), n_f9, 128), dtype=np.float32) if save_embeddings else None

    # Curves saved for seed 0 averaged across 8 folds
    curve_tr_loss = np.full((8, max_ep), np.nan, dtype=np.float64)
    curve_es_prim = np.full((8, max_ep), np.nan, dtype=np.float64)
    curve_es_score = np.full((8, max_ep), np.nan, dtype=np.float64)

    n_params = sum(p.numel() for p in build_model(model_id, len(lead_subset), dropout).parameters())
    total_runs = len(seeds) * 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    with tqdm(total=total_runs, desc=f"  {model_id} ({n_params/1e3:.0f}K)", ncols=100) as outer_bar:
        for s_i, seed in enumerate(seeds):
            seed_va_aucs = []
            for f_i, val_fold in enumerate(range(1, 9)):
                # Inner ES fold strictly inside {1..8} -> ZERO Fold 9 leakage into OOF 1-8!
                es_fold = (val_fold % 8) + 1
                tr_idx = np.where(cv_mask & (folds_arr != val_fold) & (folds_arr != es_fold))[0]
                es_idx = np.where(folds_arr == es_fold)[0]
                va_idx = np.where(folds_arr == val_fold)[0]

                torch.manual_seed(seed + val_fold * 31)
                np.random.seed(seed + val_fold * 31)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed + val_fold * 31)

                # Per-lead normalization fit ONLY on Train fold (preserves absolute physical uV scale!)
                tr_t = torch.from_numpy(tr_idx).to(device)
                with torch.no_grad():
                    x_tr_stats = X_gpu[tr_t].float()
                    # Compute across samples and time in chunks to stay gentle on VRAM
                    c_mean = torch.zeros(len(lead_subset), device=device, dtype=torch.float32)
                    c_m2 = torch.zeros(len(lead_subset), device=device, dtype=torch.float32)
                    total_n = 0
                    for st in range(0, len(tr_idx), 512):
                        ch = x_tr_stats[st : st + 512]
                        flat = ch.permute(1, 0, 2).reshape(len(lead_subset), -1)
                        n_b = flat.size(1)
                        b_mean = flat.mean(dim=1)
                        b_var = flat.var(dim=1, unbiased=False)
                        if total_n == 0:
                            c_mean = b_mean
                            c_m2 = b_var * n_b
                        else:
                            delta = b_mean - c_mean
                            tot = total_n + n_b
                            c_mean = c_mean + delta * (n_b / tot)
                            c_m2 = c_m2 + b_var * n_b + (delta**2) * (total_n * n_b / tot)
                        total_n += n_b
                    lead_mean = c_mean
                    lead_std = torch.sqrt(c_m2 / max(total_n, 1)).clamp(min=1.0)
                    del x_tr_stats

                age_tr_valid = np.isfinite(age_raw[tr_idx])
                age_mu = float(age_raw[tr_idx][age_tr_valid].mean())
                age_sd = max(float(age_raw[tr_idx][age_tr_valid].std()), 1.0)
                age_z_t = torch.from_numpy(np.where(np.isfinite(age_raw), (age_raw - age_mu) / age_sd, 0.0).astype(np.float32)).to(device)
                age_mask_t = torch.from_numpy(np.isfinite(age_raw).astype(np.float32)).to(device)

                y_gpu = torch.from_numpy(y_mat).to(device)
                pw_t = torch.tensor(
                    [_compute_pos_weight(y_mat[tr_idx, j], pw_mode) for j in range(len(bin_targets))],
                    device=device,
                    dtype=torch.float32,
                )
                lw_t = torch.tensor(loss_weights, device=device, dtype=torch.float32)

                model = build_model(model_id, len(lead_subset), dropout).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep, eta_min=lr * 0.03)

                best_score = -1e9
                best_state = None
                no_imp = 0
                gen = torch.Generator(device=device).manual_seed(seed + val_fold * 97)

                def _predict_indices(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    model.eval()
                    idx_t = torch.from_numpy(indices).to(device)
                    probs_list = []
                    embs_list = []
                    ev_bs = 256 if is_10s else 512
                    with torch.no_grad():
                        for st in range(0, len(indices), ev_bs):
                            sl = idx_t[st : st + ev_bs]
                            xb = (X_gpu[sl].float() - lead_mean.view(1, -1, 1)) / lead_std.view(1, -1, 1)
                            if device.type == "cuda":
                                with torch.amp.autocast("cuda", dtype=amp_dtype):
                                    lg, _, emb = model(xb)
                            else:
                                lg, _, emb = model(xb)
                            probs_list.append(torch.sigmoid(lg.float()).cpu().numpy())
                            embs_list.append(emb.float().cpu().numpy())
                    return np.vstack(probs_list), np.vstack(embs_list)

                for ep in range(max_ep):
                    model.train()
                    perm = tr_t[torch.randperm(len(tr_idx), generator=gen, device=device)]
                    ep_loss = 0.0
                    n_batches = 0
                    for st in range(0, len(tr_idx), bs):
                        b_idx = perm[st : st + bs]
                        xb = (X_gpu[b_idx].float() - lead_mean.view(1, -1, 1)) / lead_std.view(1, -1, 1)
                        xb = augment_ecg_batch_gpu(xb, fs_hz, non_v1_idx, lead_std, aug_cfg)
                        yb = y_gpu[b_idx]
                        opt.zero_grad(set_to_none=True)
                        if device.type == "cuda":
                            with torch.amp.autocast("cuda", dtype=amp_dtype):
                                lg, age_pred, _ = model(xb)
                        else:
                            lg, age_pred, _ = model(xb)
                        lg_f = lg.float()
                        bce_raw = F.binary_cross_entropy_with_logits(lg_f, yb, pos_weight=pw_t, reduction="none")
                        loss = (bce_raw.mean(dim=0) * lw_t).sum() / lw_t.sum()
                        if age_pred is not None and age_w > 0.0:
                            am = age_mask_t[b_idx]
                            if am.sum() > 0:
                                al = (F.smooth_l1_loss(age_pred.float(), age_z_t[b_idx], reduction="none") * am).sum() / am.sum()
                                loss = loss + age_w * al
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                        ep_loss += float(loss.item())
                        n_batches += 1
                    sched.step()

                    es_probs, _ = _predict_indices(es_idx)
                    es_aucs = []
                    for j in range(len(bin_targets)):
                        yj = y_mat[es_idx, j].astype(int)
                        es_aucs.append(float(roc_auc_score(yj, es_probs[:, j])) if len(np.unique(yj)) == 2 else 0.5)
                    es_prim = es_aucs[0]
                    # Multi-task composite ES score reduces single-fold 27-positive stopping noise!
                    es_score = 0.55 * es_prim + 0.45 * float(np.mean(es_aucs[1:])) if is_mt and len(es_aucs) > 1 else es_prim

                    if s_i == 0:
                        curve_tr_loss[f_i, ep] = ep_loss / max(n_batches, 1)
                        curve_es_prim[f_i, ep] = es_prim
                        curve_es_score[f_i, ep] = es_score

                    if es_score > best_score + 1e-4:
                        best_score = es_score
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        no_imp = 0
                    else:
                        no_imp += 1
                        if no_imp >= patience:
                            break

                assert best_state is not None
                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

                p_tr, _ = _predict_indices(tr_idx)
                p_va, e_va = _predict_indices(va_idx)
                p_f9, e_f9 = _predict_indices(f9_idx)

                tr_aucs_all.append(float(roc_auc_score(y_mat[tr_idx, 0].astype(int), p_tr[:, 0])))
                va_auc = float(roc_auc_score(y_mat[va_idx, 0].astype(int), p_va[:, 0]))
                seed_va_aucs.append(va_auc)

                cv_pos = np.array([global_to_cv[int(g)] for g in va_idx], dtype=np.int64)
                oof_seeds[s_i, cv_pos] = p_va[:, 0]
                f9_seeds[s_i] += p_f9[:, 0] / 8.0
                if save_embeddings and emb_oof_seeds is not None and emb_f9_seeds is not None:
                    emb_oof_seeds[s_i, cv_pos] = e_va
                    emb_f9_seeds[s_i] += e_f9 / 8.0

                del model, opt, best_state
                outer_bar.update(1)
                outer_bar.set_postfix(s=seed, f=val_fold, va=f"{va_auc:.3f}", es=f"{best_score:.3f}")
            va_aucs_by_seed.append(seed_va_aucs)

    del X_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    oof_raw = oof_seeds.mean(axis=0)
    f9_raw = f9_seeds.mean(axis=0)
    oof_cal, f9_cal, platt_p = mt.nested_oof_platt_calibrate(oof_raw, y_primary_cv, folds_cv, f9_raw)

    n_rep = int(cfg["protocol"].get("patient_eval_n_repeats", 100))
    base_seed = int(cfg["protocol"].get("seed", 42))
    pids_cv = df_a.iloc[cv_indices_global]["patient_id"].to_numpy()
    pids_f9 = df_a.iloc[f9_idx]["patient_id"].to_numpy()

    m_oof_raw = proto.evaluate_predictions(y_primary_cv, oof_raw, pids_cv, n_patient_repeats=n_rep, seed=base_seed)
    m_oof_cal = proto.evaluate_predictions(y_primary_cv, oof_cal, pids_cv, n_patient_repeats=n_rep, seed=base_seed)
    m_f9_cal = proto.evaluate_predictions(y_primary_f9, f9_cal, pids_f9, n_patient_repeats=n_rep, seed=base_seed)

    tr_auc = float(np.mean(tr_aucs_all))
    gap = tr_auc - m_oof_raw["ecg_auroc"]
    fold_aucs_avg = np.mean(np.array(va_aucs_by_seed), axis=0)
    max_gap = float(cfg["protocol"].get("max_train_cv_gap_warn", 0.08))

    # Stack multi-seed embeddings (avoids destructive rotation averaging across seeds!)
    emb_oof_cat = np.concatenate([emb_oof_seeds[i] for i in range(len(seeds))], axis=1) if emb_oof_seeds is not None else None
    emb_f9_cat = np.concatenate([emb_f9_seeds[i] for i in range(len(seeds))], axis=1) if emb_f9_seeds is not None else None

    elapsed = time.perf_counter() - t0
    print(
        f"  [{model_id:10s}] OOF={m_oof_raw['ecg_auroc']:.4f} (pt={m_oof_raw['patient_auroc_mean']:.4f}) "
        f"| AP={m_oof_raw['ecg_auprc']:.4f} | Brier_c={m_oof_cal['ecg_brier']:.4f} "
        f"| Gap={gap:+.4f} | F9={m_f9_cal['ecg_auroc']:.4f} (AP={m_f9_cal['ecg_auprc']:.4f}) "
        f"| params={n_params/1e3:.0f}K | {elapsed:.1f}s{' [OVERFIT]' if gap > max_gap else ''}",
        flush=True,
    )
    return {
        "model": model_id,
        "params": int(n_params),
        "multitask": bool(is_mt),
        "n_seeds": len(seeds),
        "n_leads": len(lead_subset),
        "n_samples": int(X_sub.shape[2]),
        "train_auroc_mean": round(tr_auc, 4),
        "oof_auroc": round(m_oof_raw["ecg_auroc"], 4),
        "fold_auroc_mean": round(float(fold_aucs_avg.mean()), 4),
        "fold_auroc_sd": round(float(fold_aucs_avg.std(ddof=1)), 4),
        "train_minus_cv_gap": round(gap, 4),
        "overfit_flag": bool(gap > max_gap),
        "oof_auprc": round(m_oof_raw["ecg_auprc"], 4),
        "oof_brier_cal": round(m_oof_cal["ecg_brier"], 4),
        "oof_logloss_cal": round(float(log_loss(y_primary_cv, np.clip(oof_cal, 1e-6, 1 - 1e-6))), 4),
        "oof_ece_cal": round(mt.quantile_ece(y_primary_cv, oof_cal), 4),
        "patient_auroc_mean": round(m_oof_raw["patient_auroc_mean"], 4),
        "patient_auroc_p025": round(m_oof_raw["patient_auroc_p025"], 4),
        "patient_auroc_p975": round(m_oof_raw["patient_auroc_p975"], 4),
        "patient_auprc_mean": round(m_oof_raw["patient_auprc_mean"], 4),
        "f9_auroc": round(m_f9_cal["ecg_auroc"], 4),
        "f9_auprc": round(m_f9_cal["ecg_auprc"], 4),
        "f9_brier_cal": round(m_f9_cal["ecg_brier"], 4),
        "runtime_sec": round(elapsed, 1),
        "oof_raw": oof_raw,
        "oof_cal": oof_cal,
        "f9_raw": f9_raw,
        "f9_cal": f9_cal,
        "emb_oof": emb_oof_cat,
        "emb_f9": emb_f9_cat,
        "platt_params": platt_p,
        "curves": {
            "tr_loss_mean": np.nanmean(curve_tr_loss, axis=0),
            "es_prim_mean": np.nanmean(curve_es_prim, axis=0),
            "es_score_mean": np.nanmean(curve_es_score, axis=0),
        },
    }


# ==============================================================================
# D4: HYBRID FUSION (FS4 + OOF logits / in-fold PCA embeddings — Track A ONLY!)
# ==============================================================================


def run_hybrid_fusion(
    df_a_cv: pd.DataFrame,
    df_a_f9: pd.DataFrame,
    seq_results: dict[str, dict[str, Any]],
    target: str,
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    seed = int(cfg["protocol"].get("seed", 42))
    pca_dim = int(cfg["seq"].get("hybrid_pca_dim", 8))
    y_cv = df_a_cv[target].astype(int).to_numpy()
    y_f9 = df_a_f9[target].astype(int).to_numpy()

    # Pick best D1 (P-wave) and best D2 (beat) strictly by OOF AUROC (no Fold 9 peeking!)
    d1_keys = [k for k in seq_results if k.startswith("d1_")]
    d2_keys = [k for k in seq_results if k.startswith("d2_")]
    top_d1 = max(d1_keys, key=lambda k: seq_results[k]["oof_auroc"]) if d1_keys else None
    top_d2 = max(d2_keys, key=lambda k: seq_results[k]["oof_auroc"]) if d2_keys else None
    chosen = [k for k in (top_d1, top_d2) if k is not None]
    if "d3_10s" in seq_results:
        chosen.append("d3_10s")

    print(f"\n--- D4. HYBRID FUSION (FS4 + OOF waveform models: {chosen}) ---", flush=True)
    # Build logit-augmented tabular frame (strictly OOF on F1-8, 8-fold avg on F9)
    df_hy_cv = df_a_cv[mt.FS4_COLS + ["ecg_id", "patient_id", "strat_fold", target]].copy()
    df_hy_f9 = df_a_f9[mt.FS4_COLS + ["ecg_id", "patient_id", "strat_fold", target]].copy()
    dl_cols = []
    for k in chosen:
        cn = f"dl_logit_{k}"
        df_hy_cv[cn] = np.clip(mt._logit(seq_results[k]["oof_raw"]), -12.0, 12.0)
        df_hy_f9[cn] = np.clip(mt._logit(seq_results[k]["f9_raw"]), -12.0, 12.0)
        dl_cols.append(cn)

    hy_cols = mt.FS4_COLS + dl_cols
    rows: list[dict[str, Any]] = []
    preds_out: dict[str, np.ndarray] = {}

    def _rec(name: str, res: dict[str, Any], n_feat: int) -> None:
        preds_out[f"oof_raw__{name}"] = res["oof_raw"]
        preds_out[f"oof_cal__{name}"] = res["oof_cal"]
        preds_out[f"f9_raw__{name}"] = res["f9_raw"]
        preds_out[f"f9_cal__{name}"] = res["f9_cal"]
        rows.append(
            {
                "model": name,
                "params": n_feat,
                "multitask": True,
                "n_seeds": 1,
                "n_leads": 12,
                "n_samples": 0,
                **{
                    k: v
                    for k, v in res.items()
                    if k not in ("oof_raw", "oof_cal", "f9_raw", "f9_cal", "platt_oof_to_f9_params")
                },
                "runtime_sec": 0.0,
            }
        )
        print(
            f"  [{name:26s}] OOF={res['oof_auroc']:.4f} (pt={res['patient_auroc_mean']:.4f}) "
            f"| AP={res['oof_auprc']:.4f} | Brier_c={res['oof_brier_cal']:.4f} "
            f"| Gap={res['train_minus_cv_gap']:+.4f} | F9={res['f9_auroc']:.4f}",
            flush=True,
        )

    # 1) Hybrid LogReg_L2 (FS4 + OOF logits)
    bp_l2 = mt.tune_linear_grid(df_hy_cv, hy_cols, target, use_splines=False, cfg=cfg, seed=seed, l1_ratios=(0.0,))
    res_l2 = mt.run_cv_and_f9(
        df_hy_cv, df_hy_f9, hy_cols, target,
        lambda xtr, ytr, xva, xf9, fid, p=bp_l2: (
            lambda pipe: (pipe.fit(xtr, ytr), (pipe.predict_proba(xtr)[:, 1], pipe.predict_proba(xva)[:, 1], pipe.predict_proba(xf9)[:, 1]))[1]
        )(mt.make_clinical_linear_pipe(list(xtr.columns), use_splines=False, C=p["C"], l1_ratio=0.0, seed=seed + fid)),
        cfg,
    )
    _rec("D4_Hybrid_LogReg_Logit", res_l2, len(hy_cols))

    # 2) Hybrid CatBoost (Step 6 guarded oblivious trees!)
    if HAS_CATBOOST:
        cb_params = {
            "iterations": 300,
            "learning_rate": 0.03,
            "depth": 3,
            "min_data_in_leaf": 60,
            "subsample": 0.80,
            "rsm": 0.70,
            "l2_leaf_reg": 35.0,
        }
        proto.validate_tree_params("catboost", cb_params, cfg)

        def _fit_cb(xtr, ytr, xva, xf9, fid):
            spw = proto.compute_scale_pos_weight(ytr)
            pipe = proto.make_tree_imputer_pipeline(
                CatBoostClassifier(
                    iterations=cb_params["iterations"],
                    learning_rate=cb_params["learning_rate"],
                    depth=cb_params["depth"],
                    min_data_in_leaf=cb_params["min_data_in_leaf"],
                    l2_leaf_reg=cb_params["l2_leaf_reg"],
                    bootstrap_type="Bernoulli",
                    subsample=cb_params["subsample"],
                    rsm=cb_params["rsm"],
                    scale_pos_weight=spw,
                    random_seed=seed + fid,
                    thread_count=mt.CATBOOST_THREADS,
                    verbose=0,
                    allow_writing_files=False,
                )
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(xtr, ytr)
                return pipe.predict_proba(xtr)[:, 1], pipe.predict_proba(xva)[:, 1], pipe.predict_proba(xf9)[:, 1]

        res_cb = mt.run_cv_and_f9(df_hy_cv, df_hy_f9, hy_cols, target, _fit_cb, cfg)
        _rec("D4_Hybrid_CatBoost_Logit", res_cb, len(hy_cols))

    # 3) Hybrid LogReg + strictly in-fold PCA(8) on multi-seed penultimate embeddings of best D1/D2
    emb_key = max([k for k in (top_d1, top_d2) if k is not None], key=lambda k: seq_results[k]["oof_auroc"]) if (top_d1 or top_d2) else None
    if emb_key and seq_results[emb_key]["emb_oof"] is not None:
        E_cv = seq_results[emb_key]["emb_oof"]
        E_f9 = seq_results[emb_key]["emb_f9"]
        folds_cv = df_a_cv["strat_fold"].astype(int).to_numpy()
        oof_p = np.full(len(df_a_cv), np.nan, dtype=np.float64)
        f9_ps = []
        tr_aucs, va_aucs = [], []
        for fid, tr_idx, va_idx in proto.iter_cv_folds(df_a_cv, cfg):
            # Fit scaler + PCA STRICTLY on Train fold only!
            escl = StandardScaler()
            e_tr_s = escl.fit_transform(E_cv[tr_idx])
            e_va_s = escl.transform(E_cv[va_idx])
            e_f9_s = escl.transform(E_f9)
            pca = PCA(n_components=pca_dim, random_state=seed + fid)
            z_tr = pca.fit_transform(e_tr_s)
            z_va = pca.transform(e_va_s)
            z_f9 = pca.transform(e_f9_s)

            pcols = [f"pca_{i}" for i in range(pca_dim)]
            xtr_df = pd.concat([df_a_cv.iloc[tr_idx][mt.FS4_COLS].reset_index(drop=True), pd.DataFrame(z_tr, columns=pcols)], axis=1)
            xva_df = pd.concat([df_a_cv.iloc[va_idx][mt.FS4_COLS].reset_index(drop=True), pd.DataFrame(z_va, columns=pcols)], axis=1)
            xf9_df = pd.concat([df_a_f9[mt.FS4_COLS].reset_index(drop=True), pd.DataFrame(z_f9, columns=pcols)], axis=1)

            pipe = mt.make_clinical_linear_pipe(list(xtr_df.columns), use_splines=False, C=0.01, l1_ratio=0.0, seed=seed + fid)
            pipe.fit(xtr_df, y_cv[tr_idx])
            ptr = pipe.predict_proba(xtr_df)[:, 1]
            pva = pipe.predict_proba(xva_df)[:, 1]
            pf9 = pipe.predict_proba(xf9_df)[:, 1]
            oof_p[va_idx] = pva
            f9_ps.append(pf9)
            tr_aucs.append(float(roc_auc_score(y_cv[tr_idx], ptr)))
            va_aucs.append(float(roc_auc_score(y_cv[va_idx], pva)))

        f9_raw = np.mean(np.vstack(f9_ps), axis=0)
        oof_cal, f9_cal, _ = mt.nested_oof_platt_calibrate(oof_p, y_cv, folds_cv, f9_raw)
        n_rep = int(cfg["protocol"].get("patient_eval_n_repeats", 100))
        m_raw = proto.evaluate_predictions(y_cv, oof_p, df_a_cv["patient_id"].to_numpy(), n_patient_repeats=n_rep, seed=seed)
        m_cal = proto.evaluate_predictions(y_cv, oof_cal, df_a_cv["patient_id"].to_numpy(), n_patient_repeats=n_rep, seed=seed)
        m_f9 = proto.evaluate_predictions(y_f9, f9_cal, df_a_f9["patient_id"].to_numpy(), n_patient_repeats=n_rep, seed=seed)
        tr_m = float(np.mean(tr_aucs))
        gap = tr_m - m_raw["ecg_auroc"]
        res_pca = {
            "oof_raw": oof_p, "oof_cal": oof_cal, "f9_raw": f9_raw, "f9_cal": f9_cal,
            "train_auroc_mean": round(tr_m, 4), "oof_auroc": round(m_raw["ecg_auroc"], 4),
            "fold_auroc_mean": round(float(np.mean(va_aucs)), 4), "fold_auroc_sd": round(float(np.std(va_aucs, ddof=1)), 4),
            "train_minus_cv_gap": round(gap, 4), "overfit_flag": bool(gap > float(cfg["protocol"].get("max_train_cv_gap_warn", 0.08))),
            "oof_auprc": round(m_raw["ecg_auprc"], 4), "oof_brier_cal": round(m_cal["ecg_brier"], 4),
            "oof_logloss_cal": round(float(log_loss(y_cv, np.clip(oof_cal, 1e-6, 1 - 1e-6))), 4),
            "oof_ece_cal": round(mt.quantile_ece(y_cv, oof_cal), 4),
            "patient_auroc_mean": round(m_raw["patient_auroc_mean"], 4),
            "patient_auroc_p025": round(m_raw["patient_auroc_p025"], 4),
            "patient_auroc_p975": round(m_raw["patient_auroc_p975"], 4),
            "patient_auprc_mean": round(m_raw["patient_auprc_mean"], 4),
            "f9_auroc": round(m_f9["ecg_auroc"], 4), "f9_auprc": round(m_f9["ecg_auprc"], 4),
            "f9_brier_cal": round(m_f9["ecg_brier"], 4),
        }
        _rec(f"D4_Hybrid_LogReg_PCA{pca_dim}_{emb_key}", res_pca, len(mt.FS4_COLS) + pca_dim)

    return rows, preds_out


# ==============================================================================
# PLOTS (Light background, publication quality)
# ==============================================================================


def plot_seq_vs_tabular(
    all_df: pd.DataFrame,
    tab_refs: dict[str, dict[str, float]],
    target: str,
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=200, facecolor="white")

    d = all_df.copy().sort_values("oof_auroc")
    y_pos = np.arange(len(d))
    colors = ["#0f766e" if "Hybrid" in m else ("#0284c7" if m.startswith("d1_") else ("#7c3aed" if m.startswith("d2_") else "#d97706")) for m in d["model"]]

    ax1.barh(y_pos, d["oof_auroc"], height=0.62, color=colors, alpha=0.92)
    for yi, a, g in zip(y_pos, d["oof_auroc"], d["train_minus_cv_gap"]):
        ax1.text(a + 0.002, yi, f"{a:.4f} (Δ{g:+.3f})", va="center", fontsize=7.6, color="#0f172a")
    if "FS4_best" in tab_refs:
        ax1.axvline(tab_refs["FS4_best"]["auroc"], color="#334155", ls="--", lw=1.3, label=f"FS4 Best ({tab_refs['FS4_best']['label']}: {tab_refs['FS4_best']['auroc']:.4f})")
    if "FS5_best" in tab_refs:
        ax1.axvline(tab_refs["FS5_best"]["auroc"], color="#dc2626", ls=":", lw=1.5, label=f"FS5 Ceiling ({tab_refs['FS5_best']['auroc']:.4f})")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(d["model"].tolist(), fontsize=8.1)
    lo = max(0.55, float(d["oof_auroc"].min()) - 0.03)
    hi = min(1.02, max(float(d["oof_auroc"].max()), tab_refs.get("FS5_best", {}).get("auroc", 0.0)) + 0.045)
    ax1.set_xlim(lo, hi)
    ax1.set_xlabel("8-fold OOF AUROC (Folds 1–8; inner ES fold, Fold 9 untouched)")
    ax1.set_title(f"A. Deep Waveform & Hybrid vs Tabular ({target})", fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=7.6)
    ax1.grid(axis="x", alpha=0.22)

    ax2.barh(y_pos, d["oof_auprc"], height=0.62, color=colors, alpha=0.92)
    for yi, ap in zip(y_pos, d["oof_auprc"]):
        ax2.text(ap + 0.004, yi, f"{ap:.4f}", va="center", fontsize=7.6, color="#0f172a")
    if "FS4_best" in tab_refs:
        ax2.axvline(tab_refs["FS4_best"]["auprc"], color="#334155", ls="--", lw=1.3, label=f"FS4 Best AP ({tab_refs['FS4_best']['auprc']:.4f})")
    if "FS5_best" in tab_refs:
        ax2.axvline(tab_refs["FS5_best"]["auprc"], color="#dc2626", ls=":", lw=1.5, label=f"FS5 Best AP ({tab_refs['FS5_best']['auprc']:.4f})")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(d["model"].tolist(), fontsize=8.1)
    ax2.set_xlabel("8-fold OOF AUPRC (Folds 1–8)")
    ax2.set_title(f"B. Precision–Recall Gain ({target})", fontweight="bold", pad=10)
    hi_ap = max(float(d["oof_auprc"].max()), tab_refs.get("FS5_best", {}).get("auprc", 0.0)) * 1.18
    ax2.set_xlim(0.0, hi_ap)
    ax2.legend(loc="lower right", fontsize=7.6)
    ax2.grid(axis="x", alpha=0.22)

    fig.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_training_curves(seq_results: dict[str, dict[str, Any]], target: str, out_path: Path) -> None:
    keys = [k for k in ("d1_mt", "d2_conf", "d2_xlead", "d3_10s") if k in seq_results]
    if not keys:
        keys = list(seq_results.keys())[:3]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=200, facecolor="white")
    palette = ["#0284c7", "#7c3aed", "#0f766e", "#d97706"]
    for i, k in enumerate(keys):
        c = seq_results[k]["curves"]
        tl = c["tr_loss_mean"]
        ea = c["es_prim_mean"]
        valid = np.isfinite(tl)
        ep = np.arange(1, len(tl) + 1)[valid]
        ax1.plot(ep, tl[valid], lw=1.9, color=palette[i % 4], label=k)
        ax2.plot(ep, ea[valid], lw=1.9, color=palette[i % 4], label=k)
    ax1.set_xlabel("Epoch (Seed 0, 8-fold mean)")
    ax1.set_ylabel("Weighted Multi-Task Train Loss")
    ax1.set_title(f"A. Training Loss Convergence ({target})", fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.22)
    ax2.set_xlabel("Epoch (Seed 0, 8-fold mean)")
    ax2.set_ylabel(f"Inner ES Fold AUROC ({target})")
    ax2.set_title("B. Inner Validation AUROC (Fold 9 untouched)", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.22)
    fig.tight_layout(pad=1.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


# ==============================================================================
# MAIN
# ==============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 8: 500 Hz Deep Sequence & Hybrid Models (Fold 10 locked).")
    parser.add_argument("--config", type=str, default=str(proto.REPO_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--target", type=str, default="y_primary", help="y_primary | y_aux_lvh | y_aux_mi")
    parser.add_argument("--models", type=str, default=",".join(ALL_MODELS), help="Comma-separated model IDs")
    parser.add_argument("--seeds", type=int, default=None, help="Number of seeds to run (default from config: 3)")
    parser.add_argument("--skip-d3", action="store_true", help="Skip 10s raw-signal ResNet (D3)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = proto.load_config(Path(args.config))
    s_cfg = cfg["seq"]
    target = str(args.target)
    selected = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.skip_d3:
        selected = [m for m in selected if m != "d3_10s"]
    all_seeds = [int(s) for s in s_cfg.get("seeds", [42, 102, 202])]
    seeds = all_seeds[: int(args.seeds)] if args.seeds is not None else all_seeds

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    print("=" * 86)
    print(f"STEP 8: DEEP SEQUENCE & HYBRID MODELS (target={target} | Fold 10 STRICTLY LOCKED)")
    print("=" * 86)
    print(f"Device -> {gpu_name} | bf16={use_bf16} | seeds={seeds} | models={selected} | tqdm={HAS_TQDM}")

    # Load Folds 1-9 metadata + beats (Fold 10 completely absent)
    df_a, beats_f19, lead_names, win_audit = load_meta_and_beats_f19(cfg)
    print(
        f"Data   -> F1-9: {len(df_a):,} ECGs | STTC pos(F1-8)={int(df_a.loc[df_a['strat_fold'].isin(range(1,9)), 'y_aux_sttc'].sum())} "
        f"| target pos(F1-8)={int(df_a.loc[df_a['strat_fold'].isin(range(1,9)), target].sum())} "
        f"| F9={int(df_a.loc[df_a['strat_fold']==9, target].sum())}"
    )
    print(
        f"P-ROI  -> [{win_audit['p_roi_start_idx']}:{win_audit['p_roi_end_idx']}] = {win_audit['p_roi_ms']} ms "
        f"| clipped P_on(old [-320,-20])={win_audit['old_320_20_clipped_pon_f18']} "
        f"-> active={win_audit['active_roi_clipped_pon_f18']} | clipped P_off={win_audit['active_roi_clipped_poff_f18']}",
        flush=True,
    )

    all_lead_idx = list(range(len(lead_names)))
    atrial7_idx = [lead_names.index(k) for k in ATRIAL7_LEADS]
    non_v1_all = [i for i, n in enumerate(lead_names) if n != "V1"]
    non_v1_a7 = [i for i, li in enumerate(atrial7_idx) if lead_names[li] != "V1"]
    roi_s = int(win_audit["p_roi_start_idx"])
    roi_e = int(win_audit["p_roi_end_idx"])
    p_roi_beats = beats_f19[:, :, roi_s:roi_e]

    seq_results: dict[str, dict[str, Any]] = {}
    ladder_rows: list[dict[str, Any]] = []

    print("\n--- 1. DEEP SEQUENCE MODELS (inner ES fold inside F1-8; Fold 9 & 10 untouched) ---", flush=True)
    for mid in selected:
        if mid in ("d1_st", "d1_mt"):
            res = train_cv_model(mid, p_roi_beats, df_a, all_lead_idx, 500.0, non_v1_all, target, cfg, device, use_bf16, seeds)
        elif mid == "d1_a7":
            res = train_cv_model(mid, p_roi_beats, df_a, atrial7_idx, 500.0, non_v1_a7, target, cfg, device, use_bf16, seeds)
        elif mid in ("d2_cnn", "d2_conf", "d2_xlead"):
            res = train_cv_model(mid, beats_f19, df_a, all_lead_idx, 500.0, non_v1_all, target, cfg, device, use_bf16, seeds)
        elif mid == "d3_10s":
            sig10 = load_10s_signals_250hz_f19(df_a, beats_f19, cfg)
            res = train_cv_model(mid, sig10, df_a, all_lead_idx, 250.0, non_v1_all, target, cfg, device, use_bf16, seeds)
            del sig10
        else:
            raise ValueError(f"Unknown model id: {mid}")

        seq_results[mid] = res
        ladder_rows.append(
            {
                k: v
                for k, v in res.items()
                if k not in ("oof_raw", "oof_cal", "f9_raw", "f9_cal", "emb_oof", "emb_f9", "platt_params", "curves")
            }
        )

    # Load aligned Step 7 tabular OOF predictions (strictly Folds 1-8 & Fold 9!)
    cv_mask = df_a["strat_fold"].isin(range(1, 9)).to_numpy()
    f9_mask = (df_a["strat_fold"] == 9).to_numpy()
    df_a_cv = df_a.loc[cv_mask].reset_index(drop=True)
    df_a_f9 = df_a.loc[f9_mask].reset_index(drop=True)
    y_cv = df_a_cv[target].astype(int).to_numpy()

    hy_rows, hy_preds = run_hybrid_fusion(df_a_cv, df_a_f9, seq_results, target, cfg)
    ladder_rows.extend(hy_rows)
    all_df = pd.DataFrame(ladder_rows)

    # Load Step 7 tabular benchmarks for exact paired DeLong comparison
    tab_npz_path = proto.resolve_path(f"{cfg['paths'].get('tabular_preds_prefix', 'data/processed/tabular_preds')}_{target}.npz")
    tab_csv_path = proto.resolve_path(f"{cfg['paths'].get('tabular_artifacts_dir', 'artifacts')}/tabular_ladder_{target}.csv")
    tab_refs: dict[str, dict[str, float]] = {}
    delong_rows: list[dict[str, Any]] = []

    def _get_oof_raw(key: str, store: dict[str, Any]) -> np.ndarray | None:
        return store.get(key)

    oof_map: dict[str, np.ndarray] = {m: r["oof_raw"] for m, r in seq_results.items()}
    for k, v in hy_preds.items():
        if k.startswith("oof_raw__"):
            oof_map[k.replace("oof_raw__", "")] = v

    if tab_npz_path.exists() and tab_csv_path.exists():
        tp = np.load(tab_npz_path)
        assert np.array_equal(tp["cv_ecg_id"], df_a_cv["ecg_id"].to_numpy()), "Step 7/8 ecg_id mismatch!"
        tdf = pd.read_csv(tab_csv_path)
        fs4_best = tdf.loc[tdf["feature_set"] == "FS4"].sort_values("oof_auroc", ascending=False).iloc[0]
        fs5_best = tdf.loc[tdf["feature_set"] == "FS5"].sort_values("oof_auroc", ascending=False).iloc[0]
        fs4_k = f"FS4__{fs4_best['model']}"
        fs5_k = f"FS5__{fs5_best['model']}"
        oof_map["FS4_LogReg_Spline"] = tp["oof_raw__FS4__LogReg_Spline"]
        oof_map["FS4_Best"] = tp[f"oof_raw__{fs4_k}"]
        oof_map["FS5_Best"] = tp[f"oof_raw__{fs5_k}"]
        tab_refs["FS4_best"] = {"label": str(fs4_best["model"]), "auroc": float(fs4_best["oof_auroc"]), "auprc": float(fs4_best["oof_auprc"])}
        tab_refs["FS5_best"] = {"label": str(fs5_best["model"]), "auroc": float(fs5_best["oof_auroc"]), "auprc": float(fs5_best["oof_auprc"])}

        # Paired DeLong tests answering every core scientific question of Step 8
        best_dl = max(seq_results.keys(), key=lambda k: seq_results[k]["oof_auroc"])
        hy_keys = [r["model"] for r in hy_rows]
        best_hy = max(hy_keys, key=lambda k: next(r["oof_auroc"] for r in hy_rows if r["model"] == k)) if hy_keys else None

        comparisons = [
            ("D1_MT vs D1_ST (Multi-task gain)", "d1_mt", "d1_st"),
            ("D1_MT vs D1_Atrial7 (12L vs 7L)", "d1_mt", "d1_a7"),
            ("D2_Conformer vs D2_CNN (Attention gain)", "d2_conf", "d2_cnn"),
            ("D2_CrossLead vs D2_CNN (Cross-lead attn)", "d2_xlead", "d2_cnn"),
            (f"Best DL ({best_dl}) vs FS4 Best ({fs4_best['model']})", best_dl, "FS4_Best"),
            (f"Best DL ({best_dl}) vs FS5 Ceiling ({fs5_best['model']})", best_dl, "FS5_Best"),
        ]
        if best_hy:
            comparisons.extend([
                (f"Best Hybrid ({best_hy}) vs FS4 LogReg_Spline", best_hy, "FS4_LogReg_Spline"),
                (f"Best Hybrid ({best_hy}) vs FS4 Best ({fs4_best['model']})", best_hy, "FS4_Best"),
                (f"Best Hybrid ({best_hy}) vs FS5 Ceiling ({fs5_best['model']})", best_hy, "FS5_Best"),
                (f"Best Hybrid ({best_hy}) vs Best DL ({best_dl})", best_hy, best_dl),
            ])
        for lbl, ka, kb in comparisons:
            pa, pb = _get_oof_raw(ka, oof_map), _get_oof_raw(kb, oof_map)
            if pa is not None and pb is not None:
                dt = mt.paired_delong_test(y_cv, pa, pb)
                delong_rows.append({"comparison": lbl, "model_a": ka, "model_b": kb, **dt})

    print("\n--- 2. PAIRED DELONG TESTS (Folds 1-8 OOF; Step 8 vs Step 7) ---", flush=True)
    if delong_rows:
        print(pd.DataFrame(delong_rows).to_string(index=False), flush=True)

    # Save artifacts, predictions (incl. embeddings for Step 9), and figures
    art_dir = proto.resolve_path(cfg["paths"].get("seq_artifacts_dir", "artifacts"))
    fig_dir = proto.resolve_path(cfg["paths"].get("seq_figures_dir", "figures"))
    pred_prefix = proto.resolve_path(cfg["paths"].get("seq_preds_prefix", "data/processed/seq_preds"))
    art_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    pred_prefix.parent.mkdir(parents=True, exist_ok=True)

    ladder_csv = art_dir / f"seq_ladder_{target}.csv"
    delong_csv = art_dir / f"seq_paired_delong_{target}.csv"
    audit_json = art_dir / f"seq_audit_{target}.json"
    preds_npz = Path(f"{pred_prefix}_{target}.npz")

    all_df.to_csv(ladder_csv, index=False, encoding="utf-8")
    pd.DataFrame(delong_rows).to_csv(delong_csv, index=False, encoding="utf-8")

    save_dict: dict[str, np.ndarray] = {
        "cv_ecg_id": df_a_cv["ecg_id"].to_numpy(),
        "cv_patient_id": df_a_cv["patient_id"].to_numpy(),
        "cv_fold": df_a_cv["strat_fold"].astype(int).to_numpy(),
        "cv_y": y_cv,
        "f9_ecg_id": df_a_f9["ecg_id"].to_numpy(),
        "f9_patient_id": df_a_f9["patient_id"].to_numpy(),
        "f9_y": df_a_f9[target].astype(int).to_numpy(),
    }
    for m, r in seq_results.items():
        save_dict[f"oof_raw__{m}"] = r["oof_raw"]
        save_dict[f"oof_cal__{m}"] = r["oof_cal"]
        save_dict[f"f9_raw__{m}"] = r["f9_raw"]
        save_dict[f"f9_cal__{m}"] = r["f9_cal"]
    save_dict.update(hy_preds)
    np.savez_compressed(preds_npz, **save_dict)

    fig_cmp = fig_dir / ("seq_vs_tabular_comparison.png" if target == "y_primary" else f"seq_vs_tabular_comparison_{target}.png")
    fig_crv = fig_dir / ("seq_training_curves.png" if target == "y_primary" else f"seq_training_curves_{target}.png")
    plot_seq_vs_tabular(all_df, tab_refs, target, fig_cmp)
    plot_training_curves(seq_results, target, fig_crv)

    audit_payload = {
        "target": target,
        "fold10_touched": False,
        "early_stopping_protocol": "Inner rotating fold es_fold=(val_fold % 8) + 1 inside Folds 1-8; Fold 9 never touched during training or ES.",
        "device": gpu_name,
        "bf16": use_bf16,
        "seeds": seeds,
        "p_wave_roi_audit": win_audit,
        "tabular_refs": tab_refs,
        "platt_oof_to_f9_params": {m: r["platt_params"] for m, r in seq_results.items()},
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    with audit_json.open("w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2, ensure_ascii=False, default=proto.json_default)

    print("\n--- SAVED OUTPUTS ---")
    print(f"  Seq Ladder CSV : {ladder_csv}")
    print(f"  DeLong CSV     : {delong_csv}")
    print(f"  Audit JSON     : {audit_json}")
    print(f"  Preds NPZ      : {preds_npz} (gitignored)")
    print(f"  Figures        : {fig_cmp}, {fig_crv}")
    print(f"  Total time     : {time.perf_counter() - t0:.1f}s | Fold 10 touched: False")
    print("=" * 86)


if __name__ == "__main__":
    main()