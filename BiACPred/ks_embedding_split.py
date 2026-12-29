import os
import random
import numpy as np
import torch
from Bio import SeqIO
from scipy.spatial.distance import cdist
from transformers import EsmModel, EsmTokenizer

# ===================== Configuration =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOCAL_ESM2_PATH = "../esm2_model"
FASTA_IN = "binary_centroid_filtered.fasta"
LABEL_IN = "binary_centroid_filtered_labels.txt"
OUT_SPLIT_DIR = "./embedding_ks_stratified_folds"
N_FOLD = 5
MAX_LEN = 128
SEED = 42
# ========================================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def read_fasta(fpath):
    seqs = []
    for rec in SeqIO.parse(fpath, "fasta"):
        seqs.append(str(rec.seq).upper())
    return seqs


def read_labels(fpath):
    with open(fpath, "r") as f:
        return np.array([int(line.strip()) for line in f if line.strip()])


def get_seq_embedding(seq, tokenizer, model):
    tok = tokenizer(
        seq,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN
    )
    input_ids = tok["input_ids"].to(DEVICE)
    attn_mask = tok["attention_mask"].to(DEVICE)
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attn_mask)
    last_hidden = out.last_hidden_state
    mask = attn_mask.bool()
    valid_tokens = last_hidden[0][mask[0]]
    sum_emb = valid_tokens.sum(dim=0)
    mean_emb = sum_emb / max(valid_tokens.shape[0], 1e-8)
    return mean_emb.cpu().numpy()


def kennard_stone_split_index(X, n_splits: int, seed: int = 42):
    """
    Kennard-Stone: Divide the sample into n_splits uniformly distributed subsets
    X: (N, D) embedding matrix
    return: List of sample indices for each fold
    """
    np.random.seed(seed)
    n = X.shape[0]
    # 1. Find the two samples that are farthest apart in the space and use them as the initial anchors.
    dist_mat = cdist(X, X, metric="euclidean")
    i0, i1 = np.unravel_index(np.argmax(dist_mat), dist_mat.shape)
    assigned = set([i0, i1])
    fold_indices = [[] for _ in range(n_splits)]
    fold_indices[0].append(i0)
    fold_indices[1].append(i1)
    fold_ptr = 2

    # 2. Cyclic allocation of remaining samples: Each time, select the sample farthest from the already allocated ones and place it in a different fold in turn.
    while len(assigned) < n:
        unassigned = [idx for idx in range(n) if idx not in assigned]
        min_dists = []
        for u in unassigned:
            d_to_assigned = dist_mat[u, list(assigned)]
            min_dists.append(np.min(d_to_assigned))
        # Select the sample farthest from the assigned sample
        sel_idx = unassigned[np.argmax(min_dists)]
        assigned.add(sel_idx)
        # Alternately assign them to different folds to ensure that each fold is of equal size.
        fold_indices[fold_ptr % n_splits].append(sel_idx)
        fold_ptr += 1
    return fold_indices


def stratified_ks_fold(emb, labels, n_splits=5, seed=42):
    """
    Stratified KS partitioning: Positive and negative samples are each partitioned independently using KS, and then merged into each fold.
    Ensure that the ratio of positive to negative samples in each fold is exactly the same as in the entire dataset, and that it aligns perfectly with the stratification logic in your original script.
    """
    labels = np.array(labels)
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]

    X_pos = emb[pos_idx, :]
    X_neg = emb[neg_idx, :]

    # Perform KS space partitioning separately for positive and negative cases
    pos_folds_local = kennard_stone_split_index(X_pos, n_splits, seed)
    neg_folds_local = kennard_stone_split_index(X_neg, n_splits, seed)

    # Merge the positive and negative samples from each fold and map them back to the global index.
    final_folds = [[] for _ in range(n_splits)]
    for f in range(n_splits):
        global_pos = pos_idx[pos_folds_local[f]]
        global_neg = neg_idx[neg_folds_local[f]]
        final_folds[f] = np.concatenate([global_pos, global_neg]).tolist()
    return final_folds


def write_fasta_label(fasta_path, lab_path, seq_arr, lab_arr):

    with open(fasta_path, "w") as f:
        for idx, s in enumerate(seq_arr):
            f.write(f">seq_{idx}\n{s}\n")
    with open(lab_path, "w") as f:
        for l in lab_arr:
            f.write(f"{int(l)}\n")


if __name__ == "__main__":
    # 1. load ESM2
    tokenizer = EsmTokenizer.from_pretrained(LOCAL_ESM2_PATH, local_files_only=True)
    model_emb = EsmModel.from_pretrained(LOCAL_ESM2_PATH, local_files_only=True).to(DEVICE)
    model_emb.eval()
    for p in model_emb.parameters():
        p.requires_grad = False

    # 2. read input data
    seqs = read_fasta(FASTA_IN)
    y = read_labels(LABEL_IN)
    assert len(seqs) == len(y), "The sequence and label lengths do not match."

    # 3. extract ESM2 embedding
    emb_list = []
    print("Extracting embedding ...")
    for idx, s in enumerate(seqs):
        emb = get_seq_embedding(s, tokenizer, model_emb)
        emb_list.append(emb)
        if (idx + 1) % 50 == 0:
            print(f"Processed {idx+1}/{len(seqs)}")
    X_emb = np.vstack(emb_list)

    # 4. Perform a 5-fold hierarchical Kennard-Stone split
    fold_index_list = stratified_ks_fold(X_emb, y, n_splits=N_FOLD, seed=SEED)

    # 5. output files
    os.makedirs(OUT_SPLIT_DIR, exist_ok=True)
    fold_meta = []
    for fold_id in range(1, N_FOLD + 1):
        # The fold indices in KS are 0-based; here, they are aligned with the script to be 1-based.
        test_idx = fold_index_list[fold_id - 1]
        # training set
        train_idx = []
        for other_fold in range(N_FOLD):
            if other_fold != fold_id - 1:
                train_idx.extend(fold_index_list[other_fold])

        train_seqs = [seqs[i] for i in train_idx]
        test_seqs = [seqs[i] for i in test_idx]
        train_y = y[train_idx]
        test_y = y[test_idx]

        train_fa = os.path.join(OUT_SPLIT_DIR, f"fold_{fold_id}_train.fasta")
        train_lab = os.path.join(OUT_SPLIT_DIR, f"fold_{fold_id}_train_labels.txt")
        test_fa = os.path.join(OUT_SPLIT_DIR, f"fold_{fold_id}_test.fasta")
        test_lab = os.path.join(OUT_SPLIT_DIR, f"fold_{fold_id}_test_labels.txt")

        write_fasta_label(train_fa, train_lab, train_seqs, train_y)
        write_fasta_label(test_fa, test_lab, test_seqs, test_y)

        train_pos = int(np.sum(train_y == 1))
        test_pos = int(np.sum(test_y == 1))
        train_neg = int(np.sum(train_y == 0))
        test_neg = int(np.sum(test_y == 0))
        fold_meta.append({
            "fold": fold_id,
            "train_pos": train_pos,
            "test_pos": test_pos,
            "train_neg": train_neg,
            "test_neg": test_neg
        })
        print(f"Fold{fold_id}: train_pos {train_pos}, test_pos {test_pos}")

    print(f"All embedding-stratified folds saved to {OUT_SPLIT_DIR}")
