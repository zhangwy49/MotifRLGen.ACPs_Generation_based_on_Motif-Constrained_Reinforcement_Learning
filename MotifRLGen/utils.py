import random
import torch
import csv
from typing import Tuple, List, Optional, Sequence

AMINO_ACIDS = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L',
               'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']

MotifInfo = Tuple[str, int, int]


def _normalize_motif_info(motif_info: MotifInfo) -> MotifInfo:
    """Validate and normalize a (sequence, start_1b, length) tuple."""
    if len(motif_info) != 3:
        raise ValueError(
            "motif_info must be a three-item tuple: (motif_sequence, start_1b, length)"
        )

    motif_seq, start_1b, motif_len = motif_info
    motif_seq = str(motif_seq).strip().upper()
    start_1b = int(start_1b)
    motif_len = int(motif_len)

    if not motif_seq:
        raise ValueError("motif sequence cannot be empty")
    if motif_len != len(motif_seq):
        raise ValueError(
            f"motif length mismatch: declared {motif_len}, sequence has {len(motif_seq)}"
        )
    if start_1b < 1:
        raise ValueError(f"motif start must be 1-based and positive, got {start_1b}")
    if any(aa not in AMINO_ACIDS for aa in motif_seq):
        raise ValueError(f"motif contains a non-standard amino acid: {motif_seq}")

    return motif_seq, start_1b, motif_len


def validate_motif_layout(
    motif_infos: Sequence[MotifInfo],
    total_length: int,
) -> List[Tuple[int, int]]:
    """
    Validate motif positions and return protected regions.

    Returned regions use (start_1b, end_1b_exclusive). This is the
    convention consumed by mutate_with_conservative_protection. Motifs may
    appear in either order, but overlapping regions are rejected.
    """
    if total_length <= 0:
        raise ValueError(f"total_length must be positive, got {total_length}")

    normalized = [_normalize_motif_info(info) for info in motif_infos]
    intervals = []
    regions = []
    for motif_seq, start_1b, motif_len in normalized:
        end_1b_exclusive = start_1b + motif_len
        if end_1b_exclusive - 1 > total_length:
            raise ValueError(
                f"motif {motif_seq} at start {start_1b} with length {motif_len} "
                f"does not fit in sequence length {total_length}"
            )
        start_0b = start_1b - 1
        end_0b_exclusive = start_0b + motif_len
        intervals.append((start_0b, end_0b_exclusive))
        regions.append((start_1b, end_1b_exclusive))

    for i, (start_i, end_i) in enumerate(intervals):
        for start_j, end_j in intervals[i + 1:]:
            if max(start_i, start_j) < min(end_i, end_j):
                raise ValueError(
                    "motif regions overlap; choose non-overlapping start positions"
                )

    return regions


def find_non_overlapping_motif_starts(
    motif1_len: int,
    motif2_len: int,
    total_length: int,
    fixed_starts: Tuple[Optional[int], Optional[int]] = (None, None),
    preferred_starts: Tuple[Optional[int], Optional[int]] = (None, None),
    randomize: bool = False,
    rng=None,
    min_flank: int = 1,
    min_gap: int = 2,
) -> Tuple[int, int]:
    """
    Find valid 1-based starts for two motifs.

    fixed_starts constrains either motif when an explicit start is supplied
    by the caller. preferred_starts is used to preserve CSV starts whenever
    they are valid; if those starts overlap or do not fit, the nearest valid
    non-overlapping layout is selected. With randomize=True a valid layout is
    sampled instead, so either motif can be placed first.
    """
    motif1_len = int(motif1_len)
    motif2_len = int(motif2_len)
    total_length = int(total_length)
    min_flank = int(min_flank)
    min_gap = int(min_gap)
    if motif1_len <= 0 or motif2_len <= 0:
        raise ValueError("motif lengths must be positive")
    if min_flank < 0 or min_gap < 0:
        raise ValueError("min_flank and min_gap must be non-negative")
    if total_length < motif1_len + motif2_len + 2 * min_flank + min_gap:
        raise ValueError(
            f"no layout can satisfy motif lengths {motif1_len}, {motif2_len}, "
            f"min_flank={min_flank}, min_gap={min_gap} in sequence length "
            f"{total_length}"
        )

    min_start1 = min_flank + 1
    min_start2 = min_flank + 1
    max_start1 = total_length - min_flank - motif1_len + 1
    max_start2 = total_length - min_flank - motif2_len + 1
    candidates = []
    for start1 in range(min_start1, max_start1 + 1):
        for start2 in range(min_start2, max_start2 + 1):
            end1_exclusive = start1 + motif1_len
            end2_exclusive = start2 + motif2_len
            if start1 + motif1_len <= start2:
                gap = start2 - end1_exclusive
            elif start2 + motif2_len <= start1:
                gap = start1 - end2_exclusive
            else:
                continue
            if gap >= min_gap:
                candidates.append((start1, start2))

    fixed1, fixed2 = fixed_starts
    if fixed1 is not None:
        candidates = [pair for pair in candidates if pair[0] == int(fixed1)]
    if fixed2 is not None:
        candidates = [pair for pair in candidates if pair[1] == int(fixed2)]
    if not candidates:
        raise ValueError(
            f"no non-overlapping layout exists for lengths {motif1_len}, "
            f"{motif2_len} in total length {total_length} with the requested starts"
        )

    if rng is None:
        rng = random

    if randomize:
        return rng.choice(candidates)

    preferred1, preferred2 = preferred_starts
    if (
        preferred1 is not None
        and preferred2 is not None
        and (int(preferred1), int(preferred2)) in candidates
    ):
        return int(preferred1), int(preferred2)

    def distance(pair):
        start1, start2 = pair
        score = 0
        if preferred1 is not None:
            score += abs(start1 - int(preferred1))
        if preferred2 is not None:
            score += abs(start2 - int(preferred2))
        return score, start1, start2

    return min(candidates, key=distance)


def resolve_motif_layout(
    motif1_info: MotifInfo,
    motif2_info: MotifInfo,
    total_length: int,
    motif1_start: Optional[int] = None,
    motif2_start: Optional[int] = None,
    randomize: bool = False,
    rng=None,
    min_flank: int = 1,
    min_gap: int = 2,
) -> Tuple[MotifInfo, MotifInfo]:
    """
    Resolve flexible, non-overlapping starts for two motifs.

    Explicit starts are honored. When omitted, CSV starts are kept if valid;
    otherwise the closest valid layout is selected automatically. randomize
    samples a valid layout, including layouts where motif 2 appears first.
    """
    motif1_seq, csv_start1, motif1_len = _normalize_motif_info(motif1_info)
    motif2_seq, csv_start2, motif2_len = _normalize_motif_info(motif2_info)

    start1, start2 = find_non_overlapping_motif_starts(
        motif1_len=motif1_len,
        motif2_len=motif2_len,
        total_length=total_length,
        fixed_starts=(motif1_start, motif2_start),
        preferred_starts=(csv_start1, csv_start2),
        randomize=randomize,
        rng=rng,
        min_flank=min_flank,
        min_gap=min_gap,
    )
    resolved = (
        (motif1_seq, start1, motif1_len),
        (motif2_seq, start2, motif2_len),
    )
    validate_motif_layout(resolved, total_length)
    return resolved


def motif_regions(motif_infos: Sequence[MotifInfo]) -> List[Tuple[int, int]]:
    """Return conservative regions as (start_1b, end_1b_exclusive)."""
    return [
        (int(start_1b), int(start_1b) + int(motif_len))
        for _, start_1b, motif_len in motif_infos
    ]


def mutable_positions(
    total_length: int,
    conservative_regions: Sequence[Tuple[int, int]],
) -> List[int]:
    """Return zero-based positions that are not inside a protected region."""
    if total_length <= 0:
        raise ValueError(f"total_length must be positive, got {total_length}")

    protected = set()
    for start_1b, end_1b_exclusive in conservative_regions:
        start_0b = int(start_1b) - 1
        end_0b_exclusive = int(end_1b_exclusive) - 1
        if start_0b < 0 or end_0b_exclusive > total_length:
            raise ValueError(
                f"conservative region {(start_1b, end_1b_exclusive)} "
                f"does not fit sequence length {total_length}"
            )
        if end_0b_exclusive <= start_0b:
            raise ValueError(
                f"conservative region {(start_1b, end_1b_exclusive)} is empty"
            )
        protected.update(range(start_0b, end_0b_exclusive))

    return [pos for pos in range(total_length) if pos not in protected]


def read_motif_from_csv(csv_path: str, row_idx: int) -> MotifInfo:
    """Read a motif, its 1-based start, and its length from a CSV row."""
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if row_idx < 0 or row_idx >= len(rows):
        raise IndexError(f"row index {row_idx} out of range; CSV has {len(rows)} rows")

    target_row = rows[row_idx]
    motif_key = '\ufeffmotif' if '\ufeffmotif' in target_row else 'motif'
    start_key = '\ufeffstart' if '\ufeffstart' in target_row else 'start'
    motif_seq = target_row[motif_key].strip().upper()
    start_pos = int(target_row[start_key])
    motif_len = len(motif_seq)
    return _normalize_motif_info((motif_seq, start_pos, motif_len))


def read_motifs_from_csv(csv_path: str) -> List[MotifInfo]:
    """Read all motif rows from a CSV while retaining each row's index."""
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    motifs = []
    for row in rows:
        motif_key = '\ufeffmotif' if '\ufeffmotif' in row else 'motif'
        start_key = '\ufeffstart' if '\ufeffstart' in row else 'start'
        motif_seq = row[motif_key].strip().upper()
        start_pos = int(row[start_key])
        motifs.append(_normalize_motif_info((motif_seq, start_pos, len(motif_seq))))
    if not motifs:
        raise ValueError(f"no motifs found in {csv_path}")
    return motifs


def build_fixed_initial_sequence(
    motif1_info: MotifInfo,
    motif2_info: MotifInfo,
    total_length: int = 40,
    random_aa_pool: List[str] = AMINO_ACIDS,
) -> str:
    """Build a fixed-length sequence while preserving both non-overlapping motifs."""
    motif1_seq, motif1_start_1b, motif1_len = _normalize_motif_info(motif1_info)
    motif2_seq, motif2_start_1b, motif2_len = _normalize_motif_info(motif2_info)
    validate_motif_layout(
        (
            (motif1_seq, motif1_start_1b, motif1_len),
            (motif2_seq, motif2_start_1b, motif2_len),
        ),
        total_length,
    )

    fixed_seq = [random.choice(random_aa_pool) for _ in range(total_length)]
    motif1_start_0b = motif1_start_1b - 1
    motif2_start_0b = motif2_start_1b - 1
    fixed_seq[motif1_start_0b:motif1_start_0b + motif1_len] = list(motif1_seq)
    fixed_seq[motif2_start_0b:motif2_start_0b + motif2_len] = list(motif2_seq)
    return ''.join(fixed_seq)


def mutate_with_conservative_protection(
    seq: str,
    pos: int,
    new_aa: str,
    conservative_regions: Sequence[Tuple[int, int]],
) -> str:
    """Mutate one zero-based position unless it is inside a protected region."""
    if not (0 <= pos < len(seq)):
        raise ValueError(f"mutation position {pos} out of range for length {len(seq)}")
    if new_aa not in AMINO_ACIDS:
        raise ValueError(f"amino acid {new_aa} is not in the standard list")

    for start_1b, end_1b_exclusive in conservative_regions:
        start_0b = int(start_1b) - 1
        end_0b_exclusive = int(end_1b_exclusive) - 1
        if start_0b < 0 or end_0b_exclusive > len(seq) or end_0b_exclusive <= start_0b:
            raise ValueError(
                f"invalid conservative region {(start_1b, end_1b_exclusive)} "
                f"for sequence length {len(seq)}"
            )
        if start_0b <= pos < end_0b_exclusive:
            return seq

    return seq[:pos] + new_aa + seq[pos + 1:]


def random_peptide(length):
    """Generate a random peptide sequence."""
    return ''.join(random.choices(AMINO_ACIDS, k=length))


def mutate(seq, pos, new_aa):
    """Mutate one zero-based position."""
    return seq[:pos] + new_aa + seq[pos + 1:]


def seq_to_tensor(seq, device):
    """Convert an amino acid sequence to an index tensor."""
    try:
        index = [AMINO_ACIDS.index(aa) for aa in seq]
    except ValueError as exc:
        raise ValueError(f"sequence contains an unknown amino acid: {seq}") from exc
    return torch.tensor(index, dtype=torch.long, device=device)
