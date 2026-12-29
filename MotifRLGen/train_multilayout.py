#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Type

import torch
import torch.nn.functional as F
import torch.optim as optim

from model import ActorCritic, ActorCriticAdvanced
from reward import reward_function
from utils import (
    AMINO_ACIDS,
    mutable_positions,
    motif_regions,
    mutate_with_conservative_protection,
    read_motifs_from_csv,
    seq_to_tensor,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_BREAST_CSV = BASE_DIR / "data" / "MEME_breast.csv"
DEFAULT_LUNG_CSV = BASE_DIR / "data" / "MEME_lung.csv"
VOCAB_SIZE = len(AMINO_ACIDS)
GAMMA = 0.99
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ModelClass = Type[torch.nn.Module]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def enumerate_layouts(m1_len: int, m2_len: int, length: int,
                      min_flank: int, min_gap: int) -> List[Tuple[int, int]]:
    if length < m1_len + m2_len + 2 * min_flank + min_gap:
        return []
    result = []
    min_start = min_flank + 1
    max1 = length - min_flank - m1_len + 1
    max2 = length - min_flank - m2_len + 1
    for s1 in range(min_start, max1 + 1):
        for s2 in range(min_start, max2 + 1):
            end1, end2 = s1 + m1_len, s2 + m2_len
            if end1 <= s2:
                gap = s2 - end1
            elif end2 <= s1:
                gap = s1 - end2
            else:
                continue
            if gap >= min_gap:
                result.append((s1, s2))
    return result


def load_pairs(length: int, breast_csv: Path, lung_csv: Path,
               min_flank: int, min_gap: int) -> List[Dict[str, object]]:
    breast = read_motifs_from_csv(str(breast_csv))
    lung = read_motifs_from_csv(str(lung_csv))
    pairs = []
    for bi, b in enumerate(breast):
        for li, l in enumerate(lung):
            layouts = enumerate_layouts(b[2], l[2], length, min_flank, min_gap)
            if layouts:
                pairs.append({
                    "pair_index": len(pairs),
                    "breast": bi,
                    "lung": li,
                    "motif1_info": b,
                    "motif2_info": l,
                    "layouts": layouts,
                })
    return pairs


def balanced_quotas(n: int, total: int, seed: int) -> Dict[int, int]:
    if total < n:
        raise ValueError(f"target={total} is smaller than pair count={n}")
    base, rem = divmod(total, n)
    values = {i: base for i in range(n)}
    order = list(range(n))
    random.Random(seed).shuffle(order)
    for i in order[:rem]:
        values[i] += 1
    return values


def split_quota(total: int, n: int, seed: int) -> List[int]:
    base, rem = divmod(total, n)
    values = [base] * n
    order = list(range(n))
    random.Random(seed).shuffle(order)
    for i in order[:rem]:
        values[i] += 1
    return values


def cyclic_take(values: Sequence[Tuple[int, int]], start: int,
                count: int) -> List[Tuple[int, int]]:
    return [values[(start + i) % len(values)] for i in range(count)]


def choose_layouts(pair: Dict[str, object], cycle: int, seed: int,
                   max_layouts: int = 6) -> List[Tuple[int, int]]:
    layouts = list(pair["layouts"])
    if len(layouts) <= max_layouts:
        return layouts
    bf = [x for x in layouts if x[0] < x[1]]
    lf = [x for x in layouts if x[0] > x[1]]
    rng = random.Random(seed + 1000003 * (int(pair["pair_index"]) + 1))
    rng.shuffle(bf)
    rng.shuffle(lf)
    per_side = max_layouts // 2
    selected = []
    if bf:
        selected.extend(cyclic_take(bf, cycle * per_side % len(bf),
                                     min(per_side, len(bf))))
    if lf:
        selected.extend(cyclic_take(lf, cycle * per_side % len(lf),
                                     min(per_side, len(lf))))
    if len(selected) < max_layouts:
        selected_set = set(selected)
        selected.extend(x for x in layouts if x not in selected_set)
        selected = selected[:max_layouts]
    return selected


def make_context(pair: Dict[str, object], layout: Tuple[int, int],
                 length: int, min_flank: int, min_gap: int) -> Dict[str, object]:
    m1 = str(pair["motif1_info"][0])
    m2 = str(pair["motif2_info"][0])
    info1 = (m1, int(layout[0]), len(m1))
    info2 = (m2, int(layout[1]), len(m2))
    regions = motif_regions((info1, info2))
    return {
        "motif1_info": info1,
        "motif2_info": info2,
        "conservative_regions": regions,
        "mutable_positions": mutable_positions(length, regions),
        "seq_len": length,
        "pair_index": int(pair["pair_index"]),
        "breast": int(pair["breast"]),
        "lung": int(pair["lung"]),
        "min_flank": min_flank,
        "min_gap": min_gap,
    }


def initial_sequence(context: Dict[str, object], rng: random.Random) -> str:
    seq = [rng.choice(AMINO_ACIDS) for _ in range(int(context["seq_len"]))]
    for motif, start, width in (context["motif1_info"], context["motif2_info"]):
        pos = int(start) - 1
        seq[pos:pos + int(width)] = list(str(motif))
    return "".join(seq)


def action_to_sequence(sequence: str, action: int,
                       context: Dict[str, object]) -> str:
    pos = int(action) // VOCAB_SIZE
    aa = AMINO_ACIDS[int(action) % VOCAB_SIZE]
    return mutate_with_conservative_protection(
        sequence, pos, aa, context["conservative_regions"])


def sample_actions(model: torch.nn.Module, sequences: Sequence[str],
                   contexts: Sequence[Dict[str, object]],
                   device: torch.device):
    if not sequences:
        raise ValueError("empty sequence batch")
    length = len(sequences[0])
    state = torch.stack([seq_to_tensor(s, device) for s in sequences])
    logits, values = model(state)
    logits = logits.reshape(len(sequences), length, VOCAB_SIZE)
    valid = torch.zeros_like(logits, dtype=torch.bool)
    for row, (sequence, context) in enumerate(zip(sequences, contexts)):
        for pos in context["mutable_positions"]:
            pos = int(pos)
            valid[row, pos, :] = True
            valid[row, pos, AMINO_ACIDS.index(sequence[pos])] = False
    masked = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
    log_probs = F.log_softmax(masked.reshape(len(sequences), -1), dim=1)
    actions = torch.multinomial(log_probs.exp(), 1).squeeze(1)
    chosen = log_probs.gather(1, actions[:, None]).squeeze(1)
    return actions, chosen, values.reshape(-1)


def train_policy(pairs: Sequence[Dict[str, object]], length: int,
                 epochs: int, k_train: int, h_train: int, batch_size: int,
                 seed: int, model_class: ModelClass, lr: float, gamma: float,
                 min_flank: int, min_gap: int, max_layouts: int,
                 device: torch.device, verbose: bool):
    model = model_class(vocab_size=VOCAB_SIZE, seq_len=length).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    epoch_stats = []
    total_transitions = 0

    for epoch in range(epochs):
        tasks = []
        for pair in pairs:
            layouts = choose_layouts(pair, epoch, seed + 500009, max_layouts)
            for layout_index, layout in enumerate(layouts):
                context = make_context(pair, layout, length, min_flank, min_gap)
                for rollout in range(k_train):
                    task_seed = (seed + 700001 * (epoch + 1)
                                 + 10007 * (int(pair["pair_index"]) + 1)
                                 + 101 * (layout_index + 1) + rollout)
                    tasks.append({
                        "sequence": initial_sequence(context, random.Random(task_seed)),
                        "context": context,
                    })
        random.Random(seed + 900001 * (epoch + 1)).shuffle(tasks)
        model.train()
        rewards_seen = []

        for start in range(0, len(tasks), batch_size):
            batch = tasks[start:start + batch_size]
            current = [str(x["sequence"]) for x in batch]
            contexts = [x["context"] for x in batch]
            for _ in range(h_train):
                actions, log_probs, values = sample_actions(
                    model, current, contexts, device
                )
                next_sequences = [
                    action_to_sequence(s, int(a), c)
                    for s, a, c in zip(current, actions.cpu().tolist(), contexts)
                ]
                rewards = torch.tensor(
                    [float(reward_function(s)) for s in next_sequences],
                    device=device, dtype=values.dtype
                )
                next_state = torch.stack(
                    [seq_to_tensor(s, device) for s in next_sequences]
                )
                with torch.no_grad():
                    _, next_values = model(next_state)
                td_error = rewards + gamma * next_values.reshape(-1) - values
                loss = (-log_probs * td_error.detach()
                        + td_error.pow(2)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                current = next_sequences
                rewards_seen.extend(rewards.detach().cpu().tolist())
                total_transitions += len(batch)

        stats = {
            "epoch": epoch + 1,
            "task_count": len(tasks),
            "transition_count": len(rewards_seen),
            "mean_reward": round(statistics.mean(rewards_seen), 6),
            "max_reward": round(max(rewards_seen), 6),
        }
        epoch_stats.append(stats)
        if verbose:
            print(
                f"epoch={epoch + 1}/{epochs} tasks={len(tasks)} "
                f"transitions={len(rewards_seen)} "
                f"mean_reward={stats['mean_reward']:.5f}"
            )
    return model, {
        "epochs": epochs,
        "k_train": k_train,
        "h_train": h_train,
        "batch_size": batch_size,
        "total_transitions": total_transitions,
        "epoch_stats": epoch_stats,
    }


@torch.no_grad()
def terminal_batch(model: torch.nn.Module, context: Dict[str, object],
                   batch_size: int, steps: int, seed: int,
                   device: torch.device) -> List[str]:
    rng = random.Random(seed)
    sequences = [initial_sequence(context, rng) for _ in range(batch_size)]
    contexts = [context] * batch_size
    model.eval()
    for _ in range(steps):
        actions, _, _ = sample_actions(model, sequences, contexts, device)
        sequences = [
            action_to_sequence(s, int(a), context)
            for s, a in zip(sequences, actions.cpu().tolist())
        ]
    return sequences


def evaluate(model: torch.nn.Module, pairs: Sequence[Dict[str, object]],
             length: int, target: int, h_eval: int, seed: int, repeat: int,
             min_flank: int, min_gap: int, max_layouts: int,
             device: torch.device, verbose: bool):
    quotas = balanced_quotas(len(pairs), target, seed)
    seen = set()
    rows = []
    attempt = 0

    for pair in pairs:
        pair_index = int(pair["pair_index"])
        layouts = choose_layouts(pair, repeat, seed + 1700003, max_layouts)
        layout_quotas = split_quota(
            quotas[pair_index], len(layouts),
            seed + 1900007 * (pair_index + 1)
        )
        for layout_index, (layout, layout_quota) in enumerate(
            zip(layouts, layout_quotas)
        ):
            context = make_context(pair, layout, length, min_flank, min_gap)
            local_seen = set()
            accepted = 0
            local_attempts = 0
            while accepted < layout_quota:
                remaining = layout_quota - accepted
                batch_size = min(128, max(16, remaining * 4))
                batch_seed = (seed + 2300003 * (pair_index + 1)
                              + 1009 * (layout_index + 1) + local_attempts)
                candidates = terminal_batch(
                    model, context, batch_size, h_eval, batch_seed, device
                )
                for sequence in candidates:
                    attempt += 1
                    local_attempts += 1
                    if sequence in local_seen or sequence in seen:
                        continue
                    local_seen.add(sequence)
                    seen.add(sequence)
                    accepted += 1
                    rows.append({
                        "sequence": sequence,
                        "reward": float(reward_function(sequence)),
                        "attempt": attempt,
                        "pair_index": pair_index,
                        "pair_quota": quotas[pair_index],
                        "layout_index": layout_index,
                        "layout_quota": layout_quota,
                        "breast": int(pair["breast"]),
                        "lung": int(pair["lung"]),
                        "breast_motif": str(pair["motif1_info"][0]),
                        "breast_start": int(layout[0]),
                        "lung_motif": str(pair["motif2_info"][0]),
                        "lung_start": int(layout[1]),
                        "min_flank": min_flank,
                        "min_gap": min_gap,
                        "mutation_steps": h_eval,
                    })
                    if accepted >= layout_quota:
                        break
                if local_attempts >= max(5000, layout_quota * 1000):
                    raise RuntimeError(
                        f"cannot fill pair={pair_index}, layout={layout}, "
                        f"quota={layout_quota}, accepted={accepted}"
                    )
        if verbose and (pair_index + 1) % 16 == 0:
            print(f"eval pair={pair_index + 1}/{len(pairs)} unique={len(seen)}")

    if len(rows) != target or len(seen) != target:
        raise RuntimeError(f"expected {target}, got {len(rows)} unique rows")
    random.Random(seed + 2900003).shuffle(rows)
    for i, row in enumerate(rows, 1):
        row["sample"] = i
    return rows, {
        "target_count": target,
        "generated_count": len(rows),
        "unique_count": len(seen),
        "pair_count": len(pairs),
        "layout_group_count": sum(
            len(choose_layouts(p, repeat, seed + 1700003, max_layouts))
            for p in pairs
        ),
    }


def write_csv(rows: Sequence[Dict[str, object]], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "Sample", "Sequence", "Reward", "Attempt", "PairIndex", "PairQuota",
        "LayoutIndex", "LayoutQuota", "BreastIndex", "LungIndex",
        "BreastMotif", "BreastStart", "LungMotif", "LungStart",
        "MinFlank", "MinGap", "MutationSteps",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for r in rows:
            writer.writerow([
                r["sample"], r["sequence"], f"{r['reward']:.6f}", r["attempt"],
                r["pair_index"], r["pair_quota"], r["layout_index"],
                r["layout_quota"], r["breast"], r["lung"], r["breast_motif"],
                r["breast_start"], r["lung_motif"], r["lung_start"],
                r["min_flank"], r["min_gap"], r["mutation_steps"],
            ])


def run(args):
    device = torch.device("cpu" if args.cpu else DEVICE)
    breast_csv = Path(args.motif1_csv)
    lung_csv = Path(args.motif2_csv)
    pairs = load_pairs(args.length, breast_csv, lung_csv,
                        args.min_flank, args.min_gap)
    if len(pairs) != 224:
        raise RuntimeError(f"expected 224 pairs, found {len(pairs)}")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for pair in pairs:
        counts[len(pair["layouts"])] = counts.get(len(pair["layouts"]), 0) + 1
    config = vars(args).copy()
    config.update({
        "device": str(device),
        "pair_count": len(pairs),
        "layout_count_distribution": counts,
    })
    (out / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    model_class = ActorCritic if args.model == "simple" else ActorCriticAdvanced

    for repeat in range(args.repeats):
        repeat_seed = args.seed + args.seed_step * repeat
        print(f"repeat={repeat} length={args.length} seed={repeat_seed} device={device}")
        set_seed(repeat_seed)
        started = time.time()
        model, train_stats = train_policy(
            pairs, args.length, args.epochs, args.k_train, args.h_train,
            args.batch_size, repeat_seed, model_class, args.learning_rate,
            args.gamma, args.min_flank, args.min_gap, args.max_layouts,
            device, not args.quiet
        )
        rows, eval_stats = evaluate(
            model, pairs, args.length, args.target_unique, args.h_eval,
            repeat_seed, repeat, args.min_flank, args.min_gap,
            args.max_layouts, device, not args.quiet
        )
        csv_path = out / f"repeat-{repeat}-length-{args.length}.csv"
        write_csv(rows, csv_path)
        checkpoint = out / f"policy-repeat-{repeat}-length-{args.length}.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "length": args.length,
            "repeat": repeat,
            "seed": repeat_seed,
            "train": train_stats,
            "evaluation": eval_stats,
        }, checkpoint)
        metadata = {
            "repeat": repeat,
            "seed": repeat_seed,
            "length": args.length,
            "csv": str(csv_path),
            "checkpoint": str(checkpoint),
            "elapsed_seconds": round(time.time() - started, 3),
            "train": train_stats,
            "evaluation": eval_stats,
        }
        (out / f"run-{repeat}-metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"completed output={csv_path} unique={len(rows)} "
              f"elapsed={metadata['elapsed_seconds']}s")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, choices=(20, 25), required=True)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--seed-step", type=int, default=11)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--k-train", type=int, default=4)
    p.add_argument("--h-train", type=int, default=5)
    p.add_argument("--h-eval", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--target-unique", type=int, default=5000)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=GAMMA)
    p.add_argument("--max-layouts", type=int, default=6)
    p.add_argument("--min-flank", type=int, default=1)
    p.add_argument("--min-gap", type=int, default=2)
    p.add_argument("--model", choices=("advanced", "simple"), default="advanced")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--motif1-csv", default=str(DEFAULT_BREAST_CSV))
    p.add_argument("--motif2-csv", default=str(DEFAULT_LUNG_CSV))
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    device = torch.device("cpu" if args.cpu else DEVICE)
    pairs = load_pairs(args.length, Path(args.motif1_csv), Path(args.motif2_csv),
                        args.min_flank, args.min_gap)
    if args.dry_run:
        dist = {}
        for pair in pairs:
            dist[len(pair["layouts"])] = dist.get(len(pair["layouts"]), 0) + 1
        print(json.dumps({
            "length": args.length, "pairs": len(pairs),
            "layout_count_distribution": dist, "device": str(device)
        }, indent=2))
        return
    run(args)


if __name__ == "__main__":
    main()
