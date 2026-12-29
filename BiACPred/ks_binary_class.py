import argparse
import copy
import json
import os
import random
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from Bio import SeqIO
from sklearn.metrics import (
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import EsmModel, EsmTokenizer

warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOCAL_ESM2_PATH = os.path.abspath("../esm2_model")
PRESPLIT_ROOT = "./"
N_SPLITS = 5
BATCH_SIZE = 64
GRAD_ACC = 4
EPOCHS = 100
LR = 1e-5
SEED = 42
MAX_LENGTH = 128
THRESHOLD_GRID = [round(x, 2) for x in np.arange(0.10, 0.91, 0.05)]
MIN_PRECISION_CONSTRAINT = 0.80
PATIENCE = 25

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def read_fasta_sequences(fasta_file):
    return [str(record.seq).upper() for record in SeqIO.parse(fasta_file, "fasta")]


def read_label_file(label_file):
    with open(label_file, "r", encoding="utf-8") as f:
        return [int(line.strip()) for line in f if line.strip()]


def load_pre_split_folds(root_dir, n_split=5):
    """read fold_*_train.fasta / fold_*_test.fasta"""
    fold_list = []
    for fold_id in range(1, n_split + 1):
        tr_fa = os.path.join(root_dir, f"fold_{fold_id}_train.fasta")
        tr_lab = os.path.join(root_dir, f"fold_{fold_id}_train_labels.txt")
        te_fa = os.path.join(root_dir, f"fold_{fold_id}_test.fasta")
        te_lab = os.path.join(root_dir, f"fold_{fold_id}_test_labels.txt")

        tr_seqs = read_fasta_sequences(tr_fa)
        tr_y = np.array(read_label_file(tr_lab), dtype=np.float32)
        te_seqs = read_fasta_sequences(te_fa)
        te_y = np.array(read_label_file(te_lab), dtype=np.float32)

        fold_list.append({
            "fold_id": fold_id,
            "train_seqs": tr_seqs,
            "train_labels": tr_y,
            "test_seqs": te_seqs,
            "test_labels": te_y
        })
    return fold_list


class PeptideBinaryDataset(Dataset):
    def __init__(self, sequences, labels, tokenizer):
        self.seqs = sequences
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        seq = self.seqs[idx]
        lab = self.labels[idx]
        tokens = self.tokenizer(
            seq,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )
        return (
            tokens["input_ids"].squeeze(0),
            tokens["attention_mask"].squeeze(0),
            torch.tensor(lab, dtype=torch.float32),
        )


class EsmBinaryClassifier(nn.Module):
    def __init__(self, local_model_dir, hidden_dim=128, freeze_esm=False):
        super().__init__()
        self.esm = EsmModel.from_pretrained(local_model_dir, local_files_only=True)
        self.embed_dim = self.esm.config.hidden_size
        if freeze_esm:
            for param in self.esm.parameters():
                param.requires_grad = False
        else:
            total_layers = len(self.esm.encoder.layer)
            freeze_layer_num = total_layers - 6
            for param in self.esm.embeddings.parameters():
                param.requires_grad = False
            for idx, layer in enumerate(self.esm.encoder.layer):
                if idx < freeze_layer_num:
                    for param in layer.parameters():
                        param.requires_grad = False
        self.classifier = nn.Sequential(
            nn.Linear(self.embed_dim * 2, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state
        cls_emb = last_hidden[:, 0, :]
        bs, seq_len, dim = last_hidden.shape
        mask = attention_mask.bool()
        sum_emb = torch.zeros((bs, dim), device=last_hidden.device, dtype=last_hidden.dtype)
        for b in range(bs):
            valid = last_hidden[b][mask[b]]
            sum_emb[b] = valid.sum(dim=0)
        count = torch.clamp(attention_mask.sum(dim=1, keepdim=True), min=1e-8)
        seq_mean_emb = sum_emb / count
        fusion_emb = torch.cat([cls_emb, seq_mean_emb], dim=-1)
        logit = self.classifier(fusion_emb).squeeze(-1)
        return logit


def calc_binary_metrics_numpy(y_true: np.ndarray, y_pred: np.ndarray):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    acc = (tp + tn) / (tp + tn + fp + fn)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 1e-8 else 0.0
    numerator = (tp * tn) - (fp * fn)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = numerator / denom if denom > 1e-8 else 0.0
    return {"acc": acc, "precision": prec, "recall": rec, "f1": f1, "mcc": mcc}


def threshold_search_recall_constraint(y_true, y_prob, grid, min_prec):
    best_recall = -1.0
    best_thr = 0.5
    best_report = None
    for thr in grid:
        y_pred = (y_prob >= thr).astype(np.int64)
        met = calc_binary_metrics_numpy(y_true, y_pred)
        if met["precision"] >= min_prec:
            if met["recall"] > best_recall:
                best_recall = met["recall"]
                best_thr = thr
                best_report = met
    if best_report is None:
        print("No threshold meets precision constraint, fallback to max‑MCC")
        best_mcc = -1
        for thr in grid:
            y_pred = (y_prob >= thr).astype(np.int64)
            met = calc_binary_metrics_numpy(y_true, y_pred)
            if met["mcc"] > best_mcc:
                best_mcc = met["mcc"]
                best_thr = thr
                best_report = met
    return best_thr, best_report


def calc_binary_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(np.int64)
    met = calc_binary_metrics_numpy(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else 0.0
    return {
        "acc": float(met["acc"]),
        "precision": float(met["precision"]),
        "recall": float(met["recall"]),
        "f1": float(met["f1"]),
        "mcc": float(met["mcc"]),
        "auc": float(auc),
        "threshold": float(threshold),
    }


def train_one_epoch(model, loader, loss_fn, optimizer, grad_acc_steps):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    scaler = torch.cuda.amp.GradScaler()
    for step, (input_ids, attn_mask, labels) in enumerate(loader):
        input_ids = input_ids.to(DEVICE)
        attn_mask = attn_mask.to(DEVICE)
        labels = labels.to(DEVICE)
        with torch.cuda.amp.autocast(dtype=torch.float16):
            logits = model(input_ids, attn_mask)
            loss = loss_fn(logits, labels) / grad_acc_steps
        scaler.scale(loss).backward()
        if (step + 1) % grad_acc_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.item()) * grad_acc_steps
    return total_loss / len(loader)


def collect_predictions(model, loader, loss_fn):
    model.eval()
    total_loss = 0.0
    all_logits, all_labels = [], []
    with torch.no_grad():
        for input_ids, attn_mask, labels in loader:
            input_ids, attn_mask, labels = input_ids.to(DEVICE), attn_mask.to(DEVICE), labels.to(DEVICE)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                logits = model(input_ids, attn_mask)
                loss = loss_fn(logits, labels)
                total_loss += float(loss.item())
            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())
    logits_tensor = torch.cat(all_logits, dim=0).float()
    labels_tensor = torch.cat(all_labels, dim=0).float()
    y_prob = torch.sigmoid(logits_tensor).numpy().astype(np.float32)
    y_true = labels_tensor.numpy().astype(np.float32)
    return total_loss / len(loader), y_true, y_prob


def make_json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_json_safe(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    return obj


def save_fold_report(report_dir, fold_id, content):
    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, f"fold_{fold_id}_report.json"), "w", encoding="utf-8") as f:
        json.dump(make_json_safe(content), f, ensure_ascii=False, indent=2)


def print_fold_metrics(metrics, prefix="Test"):
    print(f"{prefix:<5} | Loss:{metrics['loss']:.4f} Acc:{metrics['acc']:.4f} "
          f"Prec:{metrics['precision']:.4f} Rec:{metrics['recall']:.4f} "
          f"F1:{metrics['f1']:.4f} MCC:{metrics['mcc']:.4f} AUC:{metrics['auc']:.4f} thr={metrics['threshold']:.2f}")


def aggregate_binary_results(fold_records):
    print("\n======== 5‑fold cross‑validation mean ± std ========")
    keys = ["acc", "precision", "recall", "f1", "mcc", "auc", "threshold"]
    for k in keys:
        vals = [r[k] for r in fold_records]
        print(f"{k:<12}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--del-n", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--max-folds", type=int, default=N_SPLITS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--grad-acc", type=int, default=GRAD_ACC)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--freeze-esm", action="store_true")
    parser.add_argument("--pos-weight", action="store_true")
    parser.add_argument("--patience", type=int, default=PATIENCE)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    CHECKPOINT_DIR = "./binary_ks_checkpoints"
    SPLIT_FOLDER = f"./embedding_ks_stratified_folds"
    REPORT_DIR = f"./binary_ks_reports_savemodel"

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    tokenizer = EsmTokenizer.from_pretrained(LOCAL_ESM2_PATH, local_files_only=True)
    split_records = load_pre_split_folds(SPLIT_FOLDER, N_SPLITS)
    fold_result_record = []

    for split_record in split_records[: max(0, args.max_folds)]:
        fold_id = split_record["fold_id"]
        print("\n==================================================")
        print(f"==== Binary lung Task Fold {fold_id} ====")
        print("==================================================\n")

        train_seqs = split_record["train_seqs"]
        test_seqs = split_record["test_seqs"]
        train_labels = split_record["train_labels"]
        test_labels = split_record["test_labels"]
        print(f"Fold{fold_id} train:{len(train_seqs)} test:{len(test_seqs)}")

        train_ds = PeptideBinaryDataset(train_seqs, train_labels, tokenizer)
        test_ds = PeptideBinaryDataset(test_seqs, test_labels, tokenizer)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

        model = EsmBinaryClassifier(LOCAL_ESM2_PATH, freeze_esm=args.freeze_esm).to(DEVICE)

        if args.pos_weight:
            pos = np.sum(train_labels == 1)
            neg = np.sum(train_labels == 0)
            pw = torch.tensor([neg / pos], dtype=torch.float32, device=DEVICE)
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
            print(f"Using pos_weight={pw.item():.3f}")
        else:
            loss_fn = nn.BCEWithLogitsLoss()

        optimizer = optim.AdamW(model.parameters(), lr=args.lr)

        best_tr_mcc = -1e9
        best_state_dict = None
        best_threshold = 0.5
        early_stop_counter = 0
        stop_training = False

        fold_ckpt_path = os.path.join(CHECKPOINT_DIR, f"fold_{fold_id}_best.pth")

        for epoch in range(1, args.epochs + 1):
            if stop_training:
                break
            train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, grad_acc_steps=args.grad_acc)

            # -------- Training Set Predictions + Searching for Thresholds in the Training Set --------
            _, y_tr_true, y_tr_prob = collect_predictions(model, train_loader, loss_fn)
            epoch_thr, _ = threshold_search_recall_constraint(y_tr_true, y_tr_prob, THRESHOLD_GRID, MIN_PRECISION_CONSTRAINT)
            tr_metrics = calc_binary_metrics(y_tr_true, y_tr_prob, threshold=epoch_thr)

            # -------- Initial Metrics for the Test Set --------
            test_loss, y_te_true, y_te_prob = collect_predictions(model, test_loader, loss_fn)
            test_metrics = calc_binary_metrics(y_te_true, y_te_prob, threshold=epoch_thr)
            test_metrics["loss"] = float(test_loss)

            print(f"\n---- Fold{fold_id} Epoch {epoch:2d} ----")
            print_fold_metrics({"loss": train_loss, **tr_metrics}, prefix="Train")
            print_fold_metrics(test_metrics, prefix="Test")

            # -------- Use the MCC on the training set as a metric for selecting the best model --------
            current_tr_mcc = tr_metrics["mcc"]
            if current_tr_mcc >= best_tr_mcc:
                best_tr_mcc = current_tr_mcc
                best_state_dict = copy.deepcopy(model.state_dict())
                best_threshold = epoch_thr
                early_stop_counter = 0
                torch.save(best_state_dict, fold_ckpt_path)
                print(f"Save best checkpoint, best train MCC={best_tr_mcc:.4f}, thr={best_threshold:.2f}")
            else:
                early_stop_counter += 1
                print(f"No improvement. Early‑stop counter: {early_stop_counter}/{args.patience}")
                if early_stop_counter >= args.patience:
                    print(f"EARLY‑STOP TRIGGERED epoch {epoch}")
                    stop_training = True

        # -------- Load the optimal weights + set the threshold, then perform the final formal evaluation on the test set --------
        model.load_state_dict(best_state_dict)
        _, y_test_true, y_test_prob = collect_predictions(model, test_loader, loss_fn)
        final_test_metrics = calc_binary_metrics(y_test_true, y_test_prob, threshold=best_threshold)

        print(f"\n-------- Fold {fold_id} Best Final Test Result --------")
        for k, v in final_test_metrics.items():
            if isinstance(v, float):
                print(f"{k:<12}: {v:.4f}")

        fold_result_record.append(final_test_metrics)
        save_fold_report(REPORT_DIR, fold_id, {
            "fold_id": fold_id,
            "best_train_watch_mcc": best_tr_mcc,
            "best_thr": best_threshold,
            "best_metrics": final_test_metrics
        })

        model.cpu()
        del model
        torch.cuda.empty_cache()
        print(f"Fold {fold_id} finished\n")

    aggregate_binary_results(fold_result_record)
