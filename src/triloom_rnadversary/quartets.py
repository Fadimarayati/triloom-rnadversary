"""Adversarial counterfactual quartet generators & curated biological RNA suite."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import numpy as np

from .eulerian_shuffle import eulerian_dinucleotide_shuffle, normalize_rna


class QuartetMechanism(str, Enum):
    """Biophysical mechanism tested by a counterfactual quartet."""

    COMPENSATORY_STEM_RESCUE = "compensatory_stem_rescue"
    UAUG_READING_FRAME_EPISTASIS = "uaug_reading_frame_epistasis"


DISRUPT_AND_RESCUE: dict[tuple[str, str], tuple[tuple[str, str], tuple[str, str]]] = {
    ("G", "C"): (("C", "C"), ("C", "G")),
    ("C", "G"): (("G", "G"), ("G", "C")),
    ("A", "U"): (("U", "U"), ("U", "A")),
    ("U", "A"): (("A", "A"), ("A", "U")),
    ("G", "U"): (("C", "U"), ("C", "G")),
    ("U", "G"): (("U", "C"), ("G", "C")),
}


@dataclass(frozen=True)
class CounterfactualQuartet:
    """Immutable 4-sequence counterfactual & shortcut-detection test case."""

    quartet_id: str
    family: str
    mechanism: QuartetMechanism
    wt_seq: str
    break_seq: str
    rescue_seq: str
    null_seq: str
    structure_dotbracket: str
    edited_positions: tuple[int, int]
    expected_wt_higher: bool = True
    description: str = ""
    metadata: dict[str, object] = field(default_factory=dict)

    def hamming_wt_break(self) -> int:
        return sum(a != b for a, b in zip(self.wt_seq, self.break_seq))

    def hamming_wt_rescue(self) -> int:
        return sum(a != b for a, b in zip(self.wt_seq, self.rescue_seq))


def parse_dotbracket_pairs(dotbracket: str) -> list[tuple[int, int]]:
    """Parse nested `()` and pseudoknot `[]` dot-bracket strings into sorted (i, j) pairs."""
    stack_paren: list[int] = []
    stack_brack: list[int] = []
    pairs: list[tuple[int, int]] = []
    for idx, ch in enumerate(dotbracket.strip()):
        if ch == "(":
            stack_paren.append(idx)
        elif ch == ")":
            if not stack_paren:
                raise ValueError(f"Unbalanced ')' at position {idx}.")
            pairs.append((stack_paren.pop(), idx))
        elif ch == "[":
            stack_brack.append(idx)
        elif ch == "]":
            if not stack_brack:
                raise ValueError(f"Unbalanced ']' at position {idx}.")
            pairs.append((stack_brack.pop(), idx))
    if stack_paren or stack_brack:
        raise ValueError("Unclosed base-pair brackets in dot-bracket string.")
    pairs.sort()
    return pairs


def dotbracket_to_contact_matrix(dotbracket: str) -> np.ndarray:
    """Convert dot-bracket structure into a symmetric binary (N, N) adjacency matrix."""
    n = len(dotbracket.strip())
    mat = np.zeros((n, n), dtype=np.float64)
    for i, j in parse_dotbracket_pairs(dotbracket):
        mat[i, j] = 1.0
        mat[j, i] = 1.0
    return mat


def generate_compensatory_stem_quartets(
    family: str,
    wt_seq: str,
    structure_dotbracket: str,
    max_quartets: int = 5,
    seed: int = 42,
    prefix_id: str = "STEM",
) -> list[CounterfactualQuartet]:
    """Programmatically build d=1 break / d=2 orthogonal-WC rescue quartets across stem base pairs."""
    s = normalize_rna(wt_seq)
    db = structure_dotbracket.strip()
    if len(s) != len(db):
        raise ValueError(f"Sequence length ({len(s)}) != structure length ({len(db)}).")

    pairs = parse_dotbracket_pairs(db)
    for i, j in pairs:
        if (s[i], s[j]) not in DISRUPT_AND_RESCUE:
            raise ValueError(f"Non-canonical base pair {s[i]}-{s[j]} at ({i}, {j}) in {family}.")

    rng = np.random.default_rng(seed)
    pair_set = set(pairs)
    scored_pairs: list[tuple[int, int, int]] = []
    for i, j in pairs:
        stack_neighbors = int((i - 1, j + 1) in pair_set) + int((i + 1, j - 1) in pair_set)
        gc_bonus = 1 if {s[i], s[j]} == {"G", "C"} else 0
        scored_pairs.append((stack_neighbors * 2 + gc_bonus, i, j))
    scored_pairs.sort(key=lambda t: (-t[0], t[1]))

    selected = scored_pairs[:max_quartets]
    quartets: list[CounterfactualQuartet] = []
    for q_idx, (_, i, j) in enumerate(selected, start=1):
        orig = (s[i], s[j])
        (brk_i, brk_j), (res_i, res_j) = DISRUPT_AND_RESCUE[orig]

        brk_list = list(s)
        brk_list[i] = brk_i
        brk_list[j] = brk_j
        break_seq = "".join(brk_list)

        res_list = list(s)
        res_list[i] = res_i
        res_list[j] = res_j
        rescue_seq = "".join(res_list)

        null_seq = eulerian_dinucleotide_shuffle(s, rng=rng)
        qid = f"{prefix_id}-{q_idx:02d}"
        desc = (
            f"{family}: pair ({i},{j}) {orig[0]}-{orig[1]} -> "
            f"break {brk_i}x{brk_j} (d=1) -> rescue {res_i}-{res_j} (d=2)"
        )
        quartets.append(
            CounterfactualQuartet(
                quartet_id=qid,
                family=family,
                mechanism=QuartetMechanism.COMPENSATORY_STEM_RESCUE,
                wt_seq=s,
                break_seq=break_seq,
                rescue_seq=rescue_seq,
                null_seq=null_seq,
                structure_dotbracket=db,
                edited_positions=(i, j),
                expected_wt_higher=True,
                description=desc,
            )
        )
    return quartets


def generate_uaug_epistasis_quartets(
    family: str,
    utr5_with_aug_tail: str,
    candidate_loci: list[int],
    seed: int = 101,
    prefix_id: str = "UAUG",
) -> list[CounterfactualQuartet]:
    """Generate translational reading-frame epistasis quartets in 5' UTR scanning leaders."""
    s = normalize_rna(utr5_with_aug_tail)
    main_aug = s.rfind("AUG")
    if main_aug < 12:
        raise ValueError("Expected main start codon 'AUG' near the 3' end of the 5' leader.")

    rng = np.random.default_rng(seed)
    db = "." * len(s)
    quartets: list[CounterfactualQuartet] = []

    for q_idx, pos in enumerate(candidate_loci, start=1):
        if (main_aug - pos) % 3 == 0:
            raise ValueError(f"Locus {pos} is in-frame with main AUG ({main_aug}); must be out-of-frame.")
        triplet = s[pos : pos + 3]
        if sum(a != b for a, b in zip(triplet, "AUG")) != 1:
            raise ValueError(f"Expected 1-nt near-cognate codon at {pos}, got '{triplet}'.")

        mut1_idx = next(pos + k for k in range(3) if s[pos + k] != "AUG"[k])
        brk_list = list(s)
        brk_list[pos : pos + 3] = list("AUG")
        break_seq = "".join(brk_list)

        stop_pos = pos + 6
        if stop_pos + 3 >= main_aug:
            raise ValueError(f"Insufficient spacing between uAUG at {pos} and main AUG at {main_aug}.")

        down_trip = break_seq[stop_pos : stop_pos + 3]
        chosen_stop: str | None = None
        mut2_idx = stop_pos
        for stop_cand in ("UGA", "UAA", "UAG"):
            diffs = [k for k in range(3) if down_trip[k] != stop_cand[k]]
            if len(diffs) == 1:
                chosen_stop = stop_cand
                mut2_idx = stop_pos + diffs[0]
                break
        if chosen_stop is None:
            raise ValueError(f"Codon '{down_trip}' at {stop_pos} is >1 edit from any stop codon.")

        res_list = list(break_seq)
        res_list[stop_pos : stop_pos + 3] = list(chosen_stop)
        rescue_seq = "".join(res_list)

        null_seq = eulerian_dinucleotide_shuffle(s, rng=rng)
        quartets.append(
            CounterfactualQuartet(
                quartet_id=f"{prefix_id}-{q_idx:02d}",
                family=family,
                mechanism=QuartetMechanism.UAUG_READING_FRAME_EPISTASIS,
                wt_seq=s,
                break_seq=break_seq,
                rescue_seq=rescue_seq,
                null_seq=null_seq,
                structure_dotbracket=db,
                edited_positions=(mut1_idx, mut2_idx),
                expected_wt_higher=True,
                description=(
                    f"{family}: out-of-frame uAUG created at nt {pos} (d=1 oORF repression) -> "
                    f"epistatic in-frame {chosen_stop} termination at nt {stop_pos} (d=2 rescue)"
                ),
            )
        )
    return quartets


def build_curated_benchmark_suite(seed: int = 2026) -> list[CounterfactualQuartet]:
    """Assemble the 20-quartet biological RNA counterfactual benchmark across 4 families."""
    suite: list[CounterfactualQuartet] = []

    # Family 1: Human Ferritin Light Chain (FTL) 5' UTR Iron-Responsive Element (27 nt, 10 WC/GU pairs)
    ftl_ire_seq = "GUUCUCGCUUCCAGUGUGAAGCGGAAC"
    ftl_ire_db  = "(((((.(((((......))))))))))"
    suite.extend(
        generate_compensatory_stem_quartets(
            family="Human_FTL_5UTR_IRE",
            wt_seq=ftl_ire_seq,
            structure_dotbracket=ftl_ire_db,
            max_quartets=5,
            seed=seed,
            prefix_id="IRE",
        )
    )

    # Family 2: Vibrio vulnificus `add` Adenine Riboswitch Aptamer (PDB 1Y26, 71 nt, 21 WC pairs)
    add_ribo_seq = "CGCUUCAUAUAAUCCUAAUGAUAUGGUUUUAGGAUUUCUACCAAGAGCCUUAAACGCUCUUGAUAUGAAGCG"[:0] + (
        "CGCUUCAUA" + "UAA" + "UCCUAA" + "UGAUAUGGU" + "UUAGGA" + "UUUCUACC" + "AAGAGC" + "CUUAAAC" + "GCUCUU" + "GA" + "UAUGAAGCG"
    )
    add_ribo_db = (
        "(((((((((" + "..." + "((((((" + "........." + "))))))" + "........" + "((((((" + "......." + "))))))" + ".." + ")))))))))"
    )
    suite.extend(
        generate_compensatory_stem_quartets(
            family="Adenine_Riboswitch_1Y26",
            wt_seq=add_ribo_seq,
            structure_dotbracket=add_ribo_db,
            max_quartets=5,
            seed=seed + 1,
            prefix_id="ADD",
        )
    )

    # Family 3: B. subtilis SAM-I Riboswitch P1/P2 regulatory helices (42 nt, 14 WC pairs)
    sam_p1_seq = "CUCUUAUCAAGA" + "GCAGAG" + "GGACUG" + "CUCUGC" + "GAAA" + "GAUAAGAG"
    sam_p1_db  = "((((((((...." + "((((((" + "......" + "))))))" + "...." + "))))))))"
    suite.extend(
        generate_compensatory_stem_quartets(
            family="SAM_I_Riboswitch_Helix",
            wt_seq=sam_p1_seq,
            structure_dotbracket=sam_p1_db,
            max_quartets=5,
            seed=seed + 2,
            prefix_id="SAM",
        )
    )

    # Family 4: 5' UTR Translational Scanning out-of-frame uAUG + Stop-Codon Epistasis Leaders
    clean_leaders = [
        ("AGGACCAAGACCUCAACCAGCAAGCCACCAUGGGC", 6),
        ("AGGCCAACGACCUCAGACAGCCAGCCACCAUGGCU", 6),
        ("AGGAACCAAGACUUAAACUCCAAGCCACCAUGGUG", 7),
        ("AGGACUACGGAUUGCAACACCAAGCCACCAUGAGC", 6),
        ("AGGCUCACAAGGCUCAACUACAAAGCCACCAUGGCC", 8),
    ]
    for idx, (ldr_seq, locus) in enumerate(clean_leaders, start=1):
        q = generate_uaug_epistasis_quartets(
            family="Human_5UTR_Scanning_Leader",
            utr5_with_aug_tail=ldr_seq,
            candidate_loci=[locus],
            seed=seed + 10 + idx,
            prefix_id=f"UAUG{idx}",
        )[0]
        suite.append(
            CounterfactualQuartet(
                quartet_id=f"UAUG-{idx:02d}",
                family=q.family,
                mechanism=q.mechanism,
                wt_seq=q.wt_seq,
                break_seq=q.break_seq,
                rescue_seq=q.rescue_seq,
                null_seq=q.null_seq,
                structure_dotbracket=q.structure_dotbracket,
                edited_positions=q.edited_positions,
                expected_wt_higher=q.expected_wt_higher,
                description=q.description,
            )
        )

    return suite
