def reward_function(seq):
    """
    Reward Function (for ADMET Evaluation of Therapeutic Peptides):

    Comprehensive Considerations:
    1. Positive charge (cell membrane affinity / antibacterial activity & membrane permeability)
    2. Hydrophobicity (membrane insertion ability; however, excessively high levels are toxic)
    3. Amino acid diversity (to avoid repetition and enhance stability)
    4. Amphiphilicity (balance between positive charge and hydrophobicity)
    5. Continuous hydrophobicity (to avoid aggregation caused by long stretches of hydrophobic regions)
    6. Penalty for toxicity risk (excessive hydrophobicity or aromatic groups)

    Design of reward functions specific to breast adenocarcinoma and lung adenocarcinoma:
    7. Charge distribution favorable for PS (phosphatidylserine) inversion, encouraging spacing between positively charged residues
    8. Mitochondrial targeting propensity
    9. Stable but not overly rigid α-helices (preferred for adenocarcinoma), with a penalty for Leu/Ile bias
    """

    length = len(seq)
    if length == 0:
        return 0.0

    # Set of Amino Acid Categories
    positive_aa = set("KRH") # Positively charged amino acids (membrane-penetrating / targeting ability)
    hydrophobic_aa = set("AILMFWV") # Hydrophobic amino acids (membrane affinity)
    aromatic_aa = set("FWY") # Aromatic amino acids (Excessive amounts may lead to toxicity)
    unstable_aa = set("GP") # Unstable or flexible amino acids (excessive amounts affect structure)
    heavy_hydrophobic = set("LIVFW") # Heavy hydrophobic amino acids (excessive amounts may lead to aggregation)

    # Count of Various Amino Acids
    pos_count = sum(aa in positive_aa for aa in seq)
    hydrophobic_count = sum(aa in hydrophobic_aa for aa in seq)
    aromatic_count = sum(aa in aromatic_aa for aa in seq)
    unstable_count = sum(aa in unstable_aa for aa in seq)

    # 1.Positive rewards are scaled proportionally to length, ranging from +3 to +7.
    pos_ratio = pos_count / length if length > 0 else 0.0
    positive_score = max(
        0.0,
        1.0 - abs(pos_ratio - 0.25) / 0.25
    )

    # 2.Hydrophobic Incentives (Moderate Incentive Level)
    # Ideal Range：30% ~ 50%
    hydrophobic_ratio = hydrophobic_count / length if length > 0 else 0.0
    hydrophobic_score = max(
        0.0,
        1.0 - abs(hydrophobic_ratio - 0.4) / 0.4
    )

    # 3.Sequence Diversity Reward
    # Sequence Diversity Reward
    diversity_score = len(set(seq)) / length if length > 0 else 0.0

    # 4.Amphiphilic Rewards (Positive Charge + Hydrophobicity) — Excessive hydrophobicity or aromaticity increases the risk of toxicity
    amphiphilic_score = positive_score * hydrophobic_score

    # 5.Continuous Hydrophobic Penalty (encourages an even distribution of hydrophobic amino acids and avoids long stretches of hydrophobic regions)
    stretch_penalty = 0.0
    current = 0
    for aa in seq:
        if aa in heavy_hydrophobic:
            current += 1
            if current > 3:
                stretch_penalty += 1
        else:
            current = 0

    stretch_penalty = max(0.0, (stretch_penalty - 3) / length if length > 0 else 0.0)
    
    # 6.Toxicity Penalty Term
    # Excess Aromatic & Unstable Amino Acids
    toxicity_penalty = (
        0.4 * (aromatic_count / length) +
        0.3 * (unstable_count / length) +
        0.3 * stretch_penalty
    )

    # 7. PS: Reward for Everting-Friendly Charge Distribution
    # Average Spacing Between Positively Charged Residues
    pos_positions = [i for i, aa in enumerate(seq) if aa in positive_aa]
    if len(pos_positions) > 1:
        avg_spacing = sum(
            pos_positions[i+1] - pos_positions[i]
            for i in range(len(pos_positions)-1)
        ) / (len(pos_positions)-1)
    else:
        avg_spacing = length

    spacing_score = max(0.0, 1.0 - abs(avg_spacing - 3.5) / 3.5)

    # 8. Mitochondrial Targeting Propensity
    # Proportional Offset for Arg
    arg_count = seq.count("R")
    lys_count = seq.count("K")
    if (arg_count + lys_count) > 0:
        arg_bias = arg_count / (arg_count + lys_count)
    else:
        arg_bias = 0

    arg_bias_score = max(0.0, 1.0 - abs(arg_bias - 0.6) / 0.6)

    arg_ratio = seq.count("R") / max(1, pos_count)

    # Consecutive occurrences of KR or RR are considered high-risk and are likely to be cut off.
    protease_risk = sum(
        seq[i:i+2] in ["KR", "RR", "RK"]
        for i in range(len(seq)-1)
    ) / length

    # We recommend 2–3 KR clusters of length 2–3; any more than that increases the risk of fragmentation.
    clusters = 0
    current_cluster = 0
    for aa in seq:
        if aa in set("KR"):
            current_cluster += 1
        else:
            if 2 <= current_cluster <= 3:
                clusters += 1
            current_cluster = 0
    if 2 <= current_cluster <= 3: clusters += 1
    cluster_score = 1.0 if 1 <= clusters <= 2 else 0.5 if clusters > 2 else 0.0

    # Treating “cleavage risk” as a modulation term
    # mito_score = arg_bias_score * (1.0 - protease_risk)
    # Version with soft constraints
    mitochondrial_targeting_score = (
        0.6 * arg_bias_score +
        0.4 * arg_ratio
    ) * (1.0 - protease_risk)

    # 9. Leu/Ile Bias Penalty
    bulky_hydro = set("LIV")
    bulky_ratio = sum(aa in bulky_hydro for aa in seq) / length
    bulky_penalty = max(0.0, bulky_ratio - 0.35)

    # Introducing a P residue at the middle of the sequence breaks up the excessively long α-helix.
    mid_section = seq[len(seq)//3 : 2*len(seq)//3]
    p_count = mid_section.count('P')
    
    if p_count == 1:
        proline_score = 1.0
    elif p_count > 1:
        proline_score = 0.5 # Too much proline can completely disrupt the structure.
    else:
        proline_score = 0.0 # Without Proline, it might be too rigid.

    # Total Rewards
    reward = (
        0.30 * positive_score +
        0.25 * hydrophobic_score +
        0.20 * amphiphilic_score +
        0.15 * diversity_score -
        0.30 * toxicity_penalty +
        0.10 * spacing_score +
        0.15 * cluster_score +
        0.15 * mitochondrial_targeting_score -
        0.10 * bulky_penalty +
        0.10 * proline_score
    )

    # Limit the scope of rewards to prevent numerical instability
    reward = max(0.0, reward)

    return reward