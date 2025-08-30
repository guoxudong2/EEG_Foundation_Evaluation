import os
import math
import sys
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from scipy.stats import binom
from statsmodels.sandbox.distributions.quantize import prob_bv_rectangle
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, cohen_kappa_score,
                             confusion_matrix, average_precision_score)
from sklearn.model_selection import train_test_split
from typing import Optional
from functools import partial
from dotmap import DotMap
from datasets.downstream.CHB_MIT_Scalp_EEG.chbmit_dataset_with_t0 import CHBMITDatasetWithT0
from Modules.models.EEGPT_mcae import EEGTransformer
from Modules.Network.utils import LinearWithConstraint
from downstream.utils import temporal_interpolation
from utils_eval import get_metrics
from sklearn.metrics import average_precision_score
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from downstream.tsne_visualize import run_tsne, plot_tsne, plot_tsne_with_errors, plot_tsne_split \
, plot_tsne_cluster, go_tsne

def log_split_stats(name, idxs, y_all):
    y_split = y_all[idxs]
    n0, n1 = (y_split == 0).sum(), (y_split == 1).sum()
    print(f"{name:<5}  总片段={len(idxs):5d}   0:{n0:5d}  1:{n1:5d}   正例比例={n1/len(idxs):.3f}")

def count_preictal_segments(t0_array, seizure_times, label):
    print(f"\n[{label}] 每场发作在 SOP–SPH（-30min∼-1min）预警窗口内的 segment 数量：")
    for i, t in enumerate(seizure_times):
        mask = (t0_array >= t - 1800 -60) & (t0_array <= t - 60)
        print(f"Seizure {i+1:2d} Preictal: {mask.sum():3d} / 900")

import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve
def _plot_score_dist(prob, label, save_path, tau=None):
    neg = prob[label == 0]
    pos = prob[label == 1]
    plt.figure(figsize=(4,3))
    plt.hist(neg, bins=50, alpha=.6, density=True, label='interictal(0)')
    plt.hist(pos, bins=50, alpha=.6, density=True, label='preictal(1)')
    if tau is not None:
        plt.axvline(tau, color='k', ls='--', lw=1.2, label=f'tau={tau:.2f}')
    plt.legend(); plt.xlabel('P(class=1)')
    plt.tight_layout(); Path(save_path).parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(save_path, dpi=150); plt.close()
# =========================== Lightning Module ===========================
class LitEEGPT(pl.LightningModule):
    def __init__(self,
                 max_lr: float,
                 steps_per_epoch: int,
                 max_epochs: int,
                 pid: str,
                 pretrain_ckpt: Optional[str] = None
                 ):

        super().__init__()
        self.save_hyperparameters()

        self.pid = pid
        self.max_lr = max_lr
        self.steps_per_epoch = steps_per_epoch
        self.max_epochs = max_epochs

        self.target_encoder = EEGTransformer(
            img_size=[23, 2*256],
            patch_size=32*2,
            patch_stride=32,
            embed_num=4,
            embed_dim=512,
            depth=8,
            num_heads=8,
            mlp_ratio=4.0,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.0,
            init_std=0.02,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6)
        )
        if pretrain_ckpt is None or not os.path.exists(pretrain_ckpt):
            raise FileNotFoundError(f"预训练模型文件未找到：{pretrain_ckpt}")

        ckpt = torch.load(pretrain_ckpt, map_location="cpu")
        state_dict = {}
        for k, v in ckpt['state_dict'].items():
            if k.startswith("target_encoder."):
                state_dict[k.replace("target_encoder.", "")] = v
        self.target_encoder.load_state_dict(state_dict)

        self.channel_adapter = nn.Conv1d(23, 23, kernel_size=1, bias=False)
        ##self.bn_adapter = nn.BatchNorm1d(23)
        self.dropout = nn.Dropout(0.3)

        self.linear_probe1 = nn.Sequential(
            #LinearWithConstraint(2048, 256, max_norm=1),
            nn.Linear(2048,8),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        #self.linear_probe2 = LinearWithConstraint(256 * 15, 2, max_norm=0.25)
        self.linear_probe2 = nn.Linear(8*15, 2)

        self.loss_fn = nn.CrossEntropyLoss()
        self.best_thresh = 0.5
        '''pos_weight = torch.tensor([1.0, 3.0], dtype=torch.float32).to(self.device)
        self.loss_fn = nn.CrossEntropyLoss(weight=pos_weight)'''

        self.val_logits_buf = []
        self.val_labels_buf = []

        self.test_preds = []
        self.test_logits = []
        self.test_t0s   = []
        self.test_labels= []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入 x: [B, 23, T]
        返回 logits: [B, 2]
        """
        print(f'x1.shape:{x.shape}')
        x = temporal_interpolation(x, 2*256)   # [B, 23, 512]
        print(f'x2.shape:{x.shape}')
        x = self.channel_adapter(x)
        print(f'x3.shape:{x.shape}')
        ###x = self.bn_adapter(x)
        x = F.relu(x)

        self.target_encoder.eval()
        print(f'x4.shape:{x.shape}')
        z = self.target_encoder(x, torch.arange(23).to(x.device))
        print(f'z.shape:{z.shape}')
        h = z.flatten(2)                       # [B, dim, num_tokens]
        print(f'h1.shape:{h.shape}')
        h = self.linear_probe1(self.dropout(h))# [B, 256, num_tokens]
        print(f'h2.shape:{h.shape}')
        h = h.flatten(1)                       # [B, 256*num_tokens]
        print(f'h3.shape:{h.shape}')
        logits = self.linear_probe2(h)         # [B, 2]
        print(f'logits.shape:{logits.shape}')

        return logits

    def extract_encoder_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        返回 target_encoder 的全局均值池化特征，shape = (B, 512)
        """
        x = temporal_interpolation(x, 2 * 256)
        x = self.channel_adapter(x)
        x = F.relu(x)

        self.target_encoder.eval()
        z = self.target_encoder(x, torch.arange(23).to(x.device))  # (B, 15, 4, 512)

        # ★为了让 t-SNE 更轻量，做一次 mean-pool → (B, 512)
        z = z.mean(dim=(1, 2))

        return z.cpu()  # 搬到 CPU，方便后续 numpy

    def extract_probe_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        返回经过 linear_probe1 + flatten 的特征，用于 t-SNE
        shape=(B, 8*15 = 120)
        """
        x = temporal_interpolation(x, 2 * 256)
        x = self.channel_adapter(x)
        ##x = self.bn_adapter(x)
        x = F.relu(x)

        self.target_encoder.eval()
        z = self.target_encoder(x, torch.arange(23).to(x.device))  # (B,15,4,512)
        h = z.flatten(2)  # (B, 512, 15*4)
        h = self.linear_probe1(self.dropout(h))  # (B, 8, 15)
        h = h.flatten(1)  # (B, 120)
        return h.cpu()  # 搬到 CPU，方便后续 numpy

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            list(self.channel_adapter.parameters()) +
            ##list(self.bn_adapter.parameters())     +
            list(self.linear_probe1.parameters())  +
            list(self.linear_probe2.parameters()), lr=self.max_lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.max_lr,
            steps_per_epoch=self.steps_per_epoch,
            epochs=self.max_epochs,
            pct_start=0.2
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step"
            }
        }

    def training_step(self, batch, batch_idx):
        x, y, t0 = batch
        logits = self.forward(x)

        loss = self.loss_fn(logits, y.long())
        preds = torch.argmax(logits, dim=-1)
        acc = (preds == y).float().mean()
        self.log("train_loss", loss, on_epoch=True, prog_bar=True)
        self.log("train_acc", acc, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y, t0 = batch
        logits = self.forward(x)
        loss = self.loss_fn(logits, y.long())
        preds = torch.argmax(logits, dim=-1)
        acc = (preds == y).float().mean()
        self.log("val_loss", loss, on_epoch=True, prog_bar=False)
        self.log("val_acc", acc, on_epoch=True, prog_bar=False)

        self.val_logits_buf.append(logits.detach().cpu())
        self.val_labels_buf.append(y.detach().cpu())

    def on_validation_epoch_end(self) -> None:
        if not self.val_labels_buf:
            self.val_logits_buf.clear()
            self.val_labels_buf.clear()
            return

        logits = torch.cat(self.val_logits_buf, dim=0).numpy()
        labels = torch.cat(self.val_labels_buf, dim=0).numpy()
        #prob1 = logits[:, 1]
        prob1 = torch.softmax(torch.from_numpy(logits), dim=1)[:, 1].numpy()

        best, tau_best = 0, 0.5
        for t in np.linspace(0, 1, 101):
            pred = prob1 >= t
            tpr = recall_score(labels, pred)
            fpr = 1 - recall_score(labels, pred, pos_label=0)
            if fpr <= 0.15 and tpr > best:  # 限定 FPR≤15%
                best, tau_best = tpr, t
        self.best_thresh = tau_best

        self.log("val_best_tau", tau_best, prog_bar=True)

        # ============================================================
        preds = (prob1 >= tau_best).astype(int)
        # ============================================================

        ##preds = np.argmax(logits, axis=1)
        acc  = accuracy_score(labels, preds)
        prec = precision_score(labels, preds, zero_division=0)
        rec  = recall_score(labels, preds, zero_division=0)
        f1   = f1_score(labels, preds, zero_division=0)
        auc  = roc_auc_score(labels, prob1) if len(np.unique(labels)) == 2 else 0.0
        # confusion matrix: [[TN, FP], [FN, TP]]
        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # Specificity
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # False-Positive Rate
        kappa = cohen_kappa_score(labels, preds)  # Cohen's κ

        self.log("val_seg_acc", acc, prog_bar=True)
        self.log("val_seg_prec", prec, prog_bar=True)
        self.log("val_seg_rec", rec, prog_bar=True)
        self.log("val_seg_f1", f1, prog_bar=True)
        self.log("val_seg_auc", auc, prog_bar=True)
        self.log("val_seg_spec", spec, prog_bar=True)
        self.log("val_seg_fpr", fpr, prog_bar=True)
        self.log("val_seg_kappa", kappa, prog_bar=True)

        self.val_logits_buf.clear()
        self.val_labels_buf.clear()
        N = 10  # 每 10 个 epoch 保存一次
        if (self.current_epoch + 1) % N == 0:
            _plot_score_dist(prob1, labels,
                             f'plots/{self.pid}_{self.current_epoch}_val_dist_final.png',
                             tau_best)

    def test_step(self, batch, batch_idx):
        x, y, t0 = batch
        logits = self.forward(x)
        preds = torch.argmax(logits, dim=-1)

        self.test_preds.append(preds.detach().cpu().numpy())
        self.test_logits.append(logits.detach().cpu().numpy())
        self.test_t0s.append(t0.detach().cpu().numpy())
        self.test_labels.append(y.detach().cpu().numpy())
        ##return {"logits": logits.detach().cpu(), "y": y.detach().cpu()}
        return {}

    def on_test_epoch_end(self) -> None:
        # 1) Segment-based Test
        ##all_preds  = np.concatenate(self.test_preds, axis=0)
        all_labels = np.concatenate(self.test_labels, axis=0)
        all_logits = np.concatenate(self.test_logits, axis=0)
        all_t0 = np.concatenate(self.test_t0s, axis=0)

        order = np.argsort(all_t0)
        all_t0 = all_t0[order]
        ##all_preds = all_preds[order]
        all_logits = all_logits[order]
        all_labels = all_labels[order]

        #prob1 = all_logits[:, 1]
        probs = torch.softmax(torch.from_numpy(all_logits).float(), dim=1)
        prob1 = probs[:, 1].numpy()
        tau = self.best_thresh  # 如果没记录就退回 0.5
        all_preds = (prob1 >= tau).astype(int)

        seg_acc  = accuracy_score(all_labels, all_preds)
        seg_prec = precision_score(all_labels, all_preds, zero_division=0)
        seg_rec  = recall_score(all_labels, all_preds, zero_division=0)
        seg_f1   = f1_score(all_labels, all_preds, zero_division=0)
        seg_auc  = roc_auc_score(all_labels, prob1) if len(np.unique(all_labels)) == 2 else 0.0
        tn, fp, fn, tp = confusion_matrix(all_labels, all_preds, labels=[0, 1]).ravel()
        seg_spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        seg_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        seg_kappa = cohen_kappa_score(all_labels, all_preds)

        self.log("test_seg_acc", seg_acc, prog_bar=True)
        self.log("test_seg_prec", seg_prec, prog_bar=True)
        self.log("test_seg_rec", seg_rec, prog_bar=True)
        self.log("test_seg_f1", seg_f1, prog_bar=True)
        self.log("test_seg_auc", seg_auc, prog_bar=True)
        self.log("test_seg_spec", seg_spec, prog_bar=True)
        self.log("test_seg_fpr", seg_fpr, prog_bar=True)
        self.log("test_seg_kappa", seg_kappa, prog_bar=True)

        unique_pred, cnt_pred = np.unique(all_preds, return_counts=True)
        print("Test set prediction distribution:", dict(zip(unique_pred, cnt_pred)))

        unique_label, cnt_label = np.unique(all_labels, return_counts=True)
        print("Test set true label distribution:", dict(zip(unique_label, cnt_label)))

        print("---------- Segment-based Test Results ----------")
        print(f"Accuracy = {seg_acc*100:.2f}%  "
              f"Precision = {seg_prec*100:.2f}%  Recall = {seg_rec*100:.2f}%  "
              f"F1 = {seg_f1*100:.2f}%  AUC = {seg_auc:.4f}")
        print(f"Specificity = {seg_spec * 100:.2f}%  "
              f"FPR = {seg_fpr * 100:.2f}%  "
              f"Kappa = {seg_kappa:.4f}")
        print("------------------------------------------------\n")
        _plot_score_dist(prob1, all_labels, f'plots/{self.pid}_test_dist.png', self.best_thresh)
        # 以下是Event-based Test，不用看
        seizure_times = np.load(os.path.join("../datasets/downstream/CHB_MIT_Scalp_EEG/processed_data", f"{self.pid}_seizure_times.npy"))

        SPH_seconds = 60
        SOP_seconds = 30 * 60
        REFRACTORY  = 30 * 60

        # k-of-n 策略
        K = 5
        N = 20

        alarm_times = []
        last_alarm_time = -1e9
        for i in range(len(all_preds)):
            if i < N - 1:
                continue
            window = all_preds[i-N+1 : i+1]
            if window.sum() >= K:
                alarm_t = int(all_t0[i-N+1])
                if alarm_t - last_alarm_time >= REFRACTORY:
                    alarm_times.append(alarm_t)
                    last_alarm_time = alarm_t
        alarm_times = np.array(alarm_times, dtype=np.int64)

        TP_event = 0
        FN_event = 0
        print(f'seizure_times:{seizure_times}')
        print(f'alarm_times:{alarm_times}')
        for t_ictal in seizure_times:
            print(f't_ictal:{t_ictal}')
            print(f't_ictal-SOP_seconds:{t_ictal-SOP_seconds}, t_ictal-SPH_seconds:{t_ictal-SPH_seconds}')
            mask_valid = (alarm_times >= t_ictal - SOP_seconds) & (alarm_times <= t_ictal - SPH_seconds)
            if np.any(mask_valid):
                TP_event += 1
            else:
                FN_event += 1

        legal_mask = np.zeros_like(alarm_times, dtype=bool)
        for t_ictal in seizure_times:
            low  = t_ictal - SOP_seconds
            high = t_ictal - SPH_seconds
            legal_mask |= ((alarm_times >= low) & (alarm_times <= high))
        FP_event = int(np.sum(~legal_mask))

        PREICTAL_LEN  = 1800
        POSTICTAL_LEN = 14400
        RESERVE_TIME  = 60
        skip_per_event = PREICTAL_LEN + POSTICTAL_LEN + 2*RESERVE_TIME
        total_skip = skip_per_event * len(seizure_times)

        start_test = int(all_t0.min())
        end_test   = int(all_t0.max()) + 4
        total_sec = end_test - start_test
        inter_sec  = max(0, total_sec - total_skip)
        inter_h    = inter_sec / 3600.0

        FPR_event_per_h = FP_event / inter_h if inter_h > 0 else float("nan")

        pred_times = []
        for t_ictal in seizure_times:
            mask_valid = (alarm_times >= t_ictal - SOP_seconds) & (alarm_times <= t_ictal - SPH_seconds)
            if np.any(mask_valid):
                first_alarm = np.min(alarm_times[mask_valid])
                pred_times.append(t_ictal - first_alarm)
        avg_pred_sec = float(np.mean(pred_times)) if len(pred_times) > 0 else float("nan")

        num_events = len(seizure_times)
        sens_event = TP_event / num_events if num_events > 0 else 0.0

        ita = FP_event / inter_h if inter_h > 0 else 0.0
        SOP_h = SOP_seconds / 3600.0
        p_hit = 1.0 - np.exp(-ita * SOP_h + 1e-15)
        p_value = float(binom.sf(TP_event - 1, num_events, p_hit)) if num_events > 0 else float("nan")

        self.log("test_event_sens", sens_event * 100.0)
        self.log("test_event_FPR_per_h", FPR_event_per_h)
        self.log("test_event_avgPredSec", avg_pred_sec)
        self.log("test_event_p_value", p_value)

        print("\n========== Event-based Test Results ==========")
        print(f"#Events = {num_events}, TP={TP_event}, FN={FN_event}, FP={FP_event}")
        print(f"Sensitivity_event = {sens_event*100.0:.2f}%")
        print(f"FPR_event/h = {FPR_event_per_h:.4f}")
        print(f"AvgPredTime (sec) = {avg_pred_sec:.1f}")
        print(f"p-value = {p_value:.4e}")
        print("==============================================\n")

        self.test_preds.clear()
        self.test_logits.clear()
        self.test_t0s.clear()
        self.test_labels.clear()
        ##self.test_preds_logits.clear()

        near = (all_labels == 0) & (prob1 > 0.95)

        if near.any():  # 防止空切片报错
            # ② 计算它们到“下一场 seizure 起点”的时间差
            #    seizure_times shape=(M,) → broadcast 到 (M, N_near)
            diff = seizure_times[:, None] - all_t0[near]  # shape=(M, N)
            diff = np.where(diff > 0, diff, np.inf)  # 负数 → ∞
            gap = diff.min(axis=0)  # 正确的最近距离

            print("\n[DEBUG] 误报 interictal→1.0 的时间距离统计：")
            print("  样本数:", gap.size)
            print("  中位距离 (秒):", np.median(gap))
            print("  90% 分位 (秒):", np.quantile(gap, .9))
        else:
            print("\n[DEBUG] 没有 prob>0.95 且 label==0 的段。")

def adjust_split_ratio(
        idxs: np.ndarray,
        y:   np.ndarray,
        target_pos_ratio: float = 0.5,
        seed: int = 42,
        mode: str = "auto"
        ) -> np.ndarray:
    assert 0 < target_pos_ratio < 1, "target_pos_ratio 必须在 (0,1) 之间"

    rng = np.random.default_rng(seed)

    pos_idx_all = idxs[y[idxs] == 1]
    neg_idx_all = idxs[y[idxs] == 0]

    n_pos = len(pos_idx_all)
    n_neg = len(neg_idx_all)

    # 计算在目标比例下需要的样本数
    n_neg_target = int(round(n_pos * (1 - target_pos_ratio) / target_pos_ratio))
    n_pos_target = int(round(n_neg * target_pos_ratio / (1 - target_pos_ratio)))

    # ---- 选择采样策略 ----
    if mode == "auto":
        # 比较两种策略最终样本数，选更小的
        n_tot_under = n_pos + min(n_neg, n_neg_target)
        n_tot_over  = max(n_pos, n_pos_target) + n_neg
        mode = "undersample" if n_tot_under <= n_tot_over else "oversample"

    if mode == "undersample":
        # 欠采样多数类
        if n_neg_target < n_neg:
            neg_keep = rng.choice(neg_idx_all, size=n_neg_target, replace=False)
        else:
            neg_keep = neg_idx_all
        pos_keep = pos_idx_all
    elif mode == "oversample":
        # 过采样少数类（有放回）
        if n_pos_target > n_pos:
            extra_pos = rng.choice(pos_idx_all, size=n_pos_target - n_pos, replace=True)
            pos_keep = np.concatenate([pos_idx_all, extra_pos])
        else:
            pos_keep = pos_idx_all
        neg_keep = neg_idx_all
    else:
        raise ValueError("mode 必须是 'auto' | 'undersample' | 'oversample'")

    new_idxs = np.concatenate([pos_keep, neg_keep])
    return np.sort(new_idxs)

class CHBMITDataModule(pl.LightningDataModule):
    def __init__(self, pid: str, cfg: DotMap, val_cluster_idx: int = 0):
        super().__init__()
        self.pid = pid
        self.cfg = cfg
        self.val_cluster_idx = val_cluster_idx

    def setup(self, stage=None):
        base = os.path.join(self.cfg.data.shift_dir, self.pid)
        print(f'base---------------{base}')
        X = np.load(base + "_X.npy")
        y = np.load(base + "_y.npy")
        t0 = np.load(base + "_t0.npy")
        cid = np.load(base + "_cluster.npy")
        seizure_times = np.load(base + "_seizure_times.npy")

        n0_all, n1_all = (y == 0).sum(), (y == 1).sum()
        self.class_weights = torch.tensor(
            [1.0, n0_all / n1_all], dtype=torch.float32)

        # 所有有效簇（>=0），即该簇的preictal和interictal数量同时不为0
        valid_clusters = np.unique(cid[cid>=0])
        balanced_clusters = []
        for c in valid_clusters:
            m = (cid == c)
            has_preictal = np.any(y[m] == 1)  # 该簇里有没有 1
            has_interictal = np.any(y[m] == 0)  # 该簇里有没有 0
            if has_preictal and has_interictal:
                balanced_clusters.append(c)

        valid_clusters = np.asarray(balanced_clusters)
        print("[INFO] balanced clusters:", valid_clusters)

        if len(valid_clusters) < 2:
            print(f"[Skip] {self.pid}: valid clusters < 2  ——  no train/val/test")
            self.train_ds = self.val_ds = self.test_ds = None
            return

        # ~~~~~~~~~~~~~  按segment分train,val(train,val从相同cluster取数据） ~~~~~~~~~~~~~~~~~
        valid_clusters = np.sort(valid_clusters)  # 升序
        n_test = max(1, math.ceil(len(valid_clusters) / 3))
        test_clusters = valid_clusters[-n_test:]

        print(f"[INFO] test_clusters: {test_clusters}")

        test_mask = np.isin(cid, test_clusters)
        test_idxs = np.where(test_mask)[0]

        # ----------  train+val 的候选样本 ----------
        trainval_mask = ~test_mask & np.isin(cid, valid_clusters)
        trainval_idxs = np.where(trainval_mask)[0]

        # ----------  随机拆分 train / val ----------
        val_ratio = getattr(cfg.train, "val_ratio", 0.1)
        random_seed = getattr(cfg.train, "seed", 42)

        def _balance_split(idxs: np.ndarray) -> np.ndarray:
            """负样本先按 t0 排序 → 再等距欠采样到与正样本同数"""
            rng = np.random.default_rng(42)
            y_split = y[idxs]
            pos_idx = idxs[y_split == 1]
            neg_idx = idxs[y_split == 0]

            neg_idx_sorted = neg_idx[np.argsort(t0[neg_idx])]
            n_pos, n_neg = len(pos_idx), len(neg_idx_sorted)
            if n_neg > n_pos:
                step = math.ceil(n_neg / n_pos)
                keep_neg = neg_idx_sorted[::step][:n_pos]
                new_idxs = np.concatenate([pos_idx, keep_neg])
            elif n_neg < n_pos:
                extra_neg = np.random.choice(neg_idx_sorted,
                                             size=n_pos - n_neg,
                                             replace=True)
                new_idxs = np.concatenate([pos_idx, neg_idx_sorted, extra_neg])
            else:
                new_idxs = np.concatenate([pos_idx, neg_idx_sorted])

            return np.sort(new_idxs)

        #trainval_idxs = _balance_split(trainval_idxs)

        trainval_idxs = adjust_split_ratio(
            trainval_idxs,
            y,
            target_pos_ratio=0.5,
            seed=42,
            mode="auto"
        )

        log_split_stats("trainval", trainval_idxs, y)
        train_idxs, val_idxs = train_test_split(
            trainval_idxs,
            test_size=val_ratio,
            random_state=random_seed,
            stratify=y[trainval_idxs]
        )

        # =========== 统计整个训练集的真实比例（未欠采样前） ===========
        self.n_pos = int((y == 1).sum())
        self.n_neg = int((y == 0).sum())
        print(f"[INFO] whole-set class count in train dataset 0:{self.n_neg}   1:{self.n_pos}")

        full_ds = CHBMITDatasetWithT0(
            x_path=base + "_X.npy",
            y_path=base + "_y.npy",
            t0_path=base + "_t0.npy",
            use_avg=True,
            interpolation_len=self.cfg.data.interpolation_len
        )
        # ---------- 按真实时间升序 ----------
        test_idxs = test_idxs[np.argsort(t0[test_idxs])]
        # ---------- 去掉 preictal 的 50 % overlap ----------
        WINDOW_SIZE = 4
        keep = []
        last_pre_t0 = {}  # 记录每个簇上一次保留的 preictal 起点

        for i in test_idxs:
            if y[i] == 1:  # preictal
                c = cid[i]
                # 没保留过 或 与上一次 ≥ 4 s 才保留
                #if c not in last_pre_t0 or (t0[i] - last_pre_t0[c]) >= WINDOW_SIZE and (t0[i] - last_pre_t0[c]) % WINDOW_SIZE == 0:
                if c not in last_pre_t0 or (t0[i] - last_pre_t0[c]) >= WINDOW_SIZE:
                    keep.append(i)
                    last_pre_t0[c] = t0[i]
            else:  # interictal 保留
                keep.append(i)

        test_idxs = np.array(keep, dtype=int)

        # ====== 验证 preictal 之间是否 ≥ 4 s ======
        pre_mask = (y[test_idxs] == 1)
        pre_t0 = t0[test_idxs][pre_mask]
        if len(pre_t0) > 1:
            min_gap = np.min(np.diff(pre_t0))
            print("[DEBUG] min delta between preictal in TEST split:", min_gap)
            assert min_gap >= WINDOW_SIZE, \
                "TEST 集 preictal 仍有重叠，去重逻辑有误！"
        else:
            print("[DEBUG] TEST split 含 preictal 数量 < 2，跳过 overlap 检查")

        #train_idxs = _balance_split(train_idxs)
        #val_idxs = _balance_split(val_idxs)
        #test_idxs = _balance_split(test_idxs)

        log_split_stats("train", train_idxs, y)
        log_split_stats("val", val_idxs, y)
        log_split_stats("test", test_idxs, y)

        count_preictal_segments(t0[train_idxs], seizure_times, "train")
        count_preictal_segments(t0[val_idxs], seizure_times, "val")
        count_preictal_segments(t0[test_idxs], seizure_times, "test")

        self.train_ds = Subset(full_ds, train_idxs.tolist())
        self.val_ds = Subset(full_ds, val_idxs.tolist())
        self.test_ds = Subset(full_ds, test_idxs.tolist())

    def train_dataloader(self):
        return DataLoader(self.train_ds,
                          batch_size=self.cfg.data.batch,
                          shuffle=True,
                          num_workers=4)

    def val_dataloader(self):
        return DataLoader(self.val_ds,
                          batch_size=self.cfg.data.batch,
                          shuffle=False,
                          num_workers=4)

    def test_dataloader(self):
        return DataLoader(self.test_ds,
                          batch_size=self.cfg.data.batch,
                          shuffle=False,
                          num_workers=4)

def load_cfg(cfg_path: str) -> DotMap:
    assert os.path.exists(cfg_path), f"找不到配置文件：{cfg_path}"
    cfg_dict = yaml.safe_load(open(cfg_path, 'r', encoding='utf-8'))
    return DotMap(cfg_dict)


if __name__ == "__main__":
    pl.seed_everything(42, workers=True)

    cfg_path = "../conf/eegpt_causal.yaml"
    cfg = load_cfg(cfg_path)

    pids = cfg.train.pid
    assert pids is not None and len(pids) > 0, "在 conf/eegpt_causal.yaml 中填写 train.pids"

    for pid in pids:
        print(f"\n========= 开始处理 {pid} =========")

        fold_idx = int(getattr(cfg.train, "fold_idx", 0))
        dm = CHBMITDataModule(pid=pid, cfg=cfg, val_cluster_idx=fold_idx)
        dm.setup()
        if dm.train_ds is None:
            continue
        early_stop_cb = EarlyStopping(
            monitor="val_seg_auc",
            mode="max",
            patience=15,
            min_delta=0.001,
            verbose=True
        )

        ckpt_cb = ModelCheckpoint(
            monitor="val_seg_auc",
            mode="max",
            filename="best",
            save_top_k=1
        )

        steps_per_epoch = math.ceil(len(dm.train_ds) / cfg.data.batch)
        model = LitEEGPT(
            max_lr=float(cfg.train.lr),
            steps_per_epoch=steps_per_epoch,
            max_epochs=cfg.train.epochs,
            pid=pid,
            pretrain_ckpt=cfg.train.pretrain_ckpt
        )

        tb_logger = pl.loggers.TensorBoardLogger("./logs_eegpt/", name=f"EEGPT_{pid}")
        csv_logger = pl.loggers.CSVLogger("./logs_eegpt/", name=f"EEGPT_{pid}_csv")

        trainer = pl.Trainer(
            max_epochs=cfg.train.epochs,
            accelerator='gpu' if torch.cuda.is_available() else 'cpu',
            devices=[cfg.train.gpu] if torch.cuda.is_available() else 1,
            logger=[tb_logger, csv_logger],
            log_every_n_steps=10,
            enable_checkpointing=True,
            callbacks=[early_stop_cb, ckpt_cb]
        )

        print(f"== PID={pid} , Fold={fold_idx},  #train={len(dm.train_ds)}, #val={len(dm.val_ds)}, #test={len(dm.test_ds)} ==")
        trainer.fit(model, dm)
        trainer.test(ckpt_path='best', datamodule=dm)

        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        emb_enc, lbl = go_tsne(model, dm.test_dataloader(), device, stage='encoder')
        plot_tsne(emb_enc, lbl,
                  title=f'{pid} – Encoder t-SNE',
                  save_path=f'{pid}_encoder_tsne.png')

        # ② Linear-probe (linear_probe1) 特征
        emb_lp, lbl = go_tsne(model, dm.test_dataloader(), device, stage='probe')
        plot_tsne(emb_lp, lbl,
                  title=f'{pid} – Linear-probe t-SNE',
                  save_path=f'{pid}_probe_tsne.png')

        for split, dl in zip(["TEST", "TRAIN", "VAL"],
                             [dm.test_dataloader(), dm.train_dataloader(), dm.val_dataloader()]):
            emb, lbl = run_tsne(model, dl, device)
            plot_tsne(emb, lbl, title=f"{split}_tSNE", save_path=f"{pid}_{split}_tsne.png")

        # 全体 t-SNE
        idx_tr = dm.train_ds.indices
        idx_te = dm.test_ds.indices
        idx_all = np.concatenate([idx_tr, idx_te])
        all_ds = torch.utils.data.Subset(dm.train_ds.dataset, idx_all.tolist())
        all_dl = DataLoader(all_ds, batch_size=cfg.data.batch, shuffle=False, num_workers=4)
        emb_all, lbl_all = run_tsne(model, all_dl, device, max_samples=None, dim=2)
        split_flag = np.array(['train'] * len(idx_tr) + ['test'] * len(idx_te))
        plot_tsne_split(pid, emb_all, split_flag, lbl_all, title='Train vs Test – t-SNE')

        cid_full = np.load(os.path.join(cfg.data.shift_dir, f'{pid}_cluster.npy'))
        cluster_all = cid_full[idx_all]
        plot_tsne_cluster(pid, emb_all, cluster_all, lbl_all, title='Train+Test – t-SNE by Cluster')
