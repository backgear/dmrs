"""Exhaustive ordered-statistics decoding in NumPy: the reference the Rust decoder was checked against."""

import itertools

import numpy as np

from ..regret import Candidate, _basis, _final_args, _final_scores, _table


def decode_np(llr, Gb, order=3, top_k=5, *, sp=None, codeword_boost=None, final=None, max_final_boost=None):
    """llr: (m,) positive = black = bit 1. Gb: (K, m) generator over GF(2). -> [Candidate(regret, codeword)].

    `codeword_boost` (None, an (nd, 256) table, or a callable `(index, byte) -> nats`) and `final` (a callable
    `text -> nats`, which needs `sp`) rank by adjusted regret; see docs/boosts.md. This reference scores every
    pattern and applies `final` to every distinct codeword, so `max_final_boost` is only checked, not used.
    """
    if top_k < 1:
        raise ValueError("order must be 0..4 and top_k must be positive")
    K, m, G_sys, full_perm, hard_sys, y_sys, rel_sys = _basis(llr, Gb, order)
    if K % 8:
        raise ValueError("generator rows must be whole data codewords")
    nd = K // 8
    tab = _table(codeword_boost, nd)
    fmax = _final_args(sp, final, max_final_boost)
    if sp is not None and sp.nd != nd:
        raise ValueError("sp does not match the generator")
    max_possible_score = float(np.sum(np.abs(y_sys)))
    patterns = []
    for o in range(order + 1):
        for comb in itertools.combinations(range(K), o):
            patterns.append((float(np.sum(rel_sys[list(comb)])), comb))
    patterns.sort(key=lambda item: item[0])
    results, seen = [], set()
    nc = m // 8
    for cost, comb in patterns:
        info = hard_sys[:K].copy()
        if comb: info[list(comb)] ^= 1
        cw_sys = (info @ G_sys) & 1
        signs = np.where(cw_sys == 1, 1.0, -1.0)
        regret = max_possible_score - float(np.dot(signs, y_sys))
        cw_orig = np.zeros(m, dtype=np.uint8); cw_orig[full_perm] = cw_sys
        cw = tuple(int(np.packbits(cw_orig[i * 8:(i + 1) * 8])[0]) for i in range(nc))
        if cw not in seen:
            rank = regret if tab is None else regret - 2.0 * float(tab[np.arange(nd), cw[:nd]].sum())
            seen.add(cw); results.append((Candidate(regret, cw, rank), (cost, len(comb), comb)))
    # Ignore sub-nanonat summation noise when deciding which candidates tie.
    if final is not None:
        results = _final_scores([c for c, _ in results], [t for _, t in results], sp, final, fmax, {})
    else:
        results.sort(key=lambda item: round(item[0].rank, 9))
    return [c for c, _ in results[:top_k]]
