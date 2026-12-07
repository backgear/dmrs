import itertools
import numpy as np

# Your exact sample LLR matrix (positive = white = bit 0, negative = black = bit 1)
llr = np.array([
    [ 0.  ,  0.  ,  0.  ,  0.  ,  0.  ,  0.  ,  0.  ,  0.  ],  # 0 data
    [ 0.  ,  0.  ,  0.  ,  0.  ,  0.  ,  0.  ,  0.  ,  0.  ],  # 1 data
    [ 2 ,  3.42,  3.42,  3.42,  3.42,  0.  ,  0.  ,  0.  ],  # 2 data
    [-2.5 , -2.5 ,  0.  ,  0.  ,  0.  ,  0.  ,  0.  ,  0.  ],  # 3 parity
    [ 0.  ,  0.  ,  0.  ,  0.  ,  0.  ,  0.  ,  0.  ,  0.  ],  # 4 parity
    [ 0.  ,  1.  ,  0.  ,  0.  ,  0.  , -2.5 ,  3.42, -2.5 ],  # 5 parity
    [ 3.42,  -3.42, -2.5 , -2.5 , -2.5 ,  3.42, -2.5 ,  3.42],  # 6 parity
    [ 0.  ,  0.  ,  3.42,  3.42, -2.5 ,  3.42, -2.5 , -2.5 ],  # 7 parity
], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Build Exact 24 x 64 Binary Generator Matrix G_b for 10x10 Data Matrix
# ---------------------------------------------------------------------------
GF_EXP = np.zeros(512, dtype=np.uint8)
GF_LOG = np.zeros(256, dtype=np.uint8)
x = 1
for i in range(255):
    GF_EXP[i] = x
    GF_LOG[x] = i
    x <<= 1
    if x & 0x100:
        x ^= 0x12D
for i in range(255, 512):
    GF_EXP[i] = GF_EXP[i - 255]

def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return int(GF_EXP[int(GF_LOG[a]) + int(GF_LOG[b])])

G_COEFFS = [1]
for i in range(1, 6):
    root = int(GF_EXP[i])
    nxt = [0] * (len(G_COEFFS) + 1)
    for j, c in enumerate(G_COEFFS):
        nxt[j] ^= c
        nxt[j + 1] ^= gf_mul(c, root)
    G_COEFFS = nxt

def rs_encode_3_to_5(d0: int, d1: int, d2: int):
    rem = [0, 0, 0, 0, 0]
    for byte in (d0, d1, d2):
        fb = byte ^ rem[0]
        rem = rem[1:] + [0]
        if fb:
            for j in range(5):
                rem[j] ^= gf_mul(G_COEFFS[j + 1], fb)
    return [d0, d1, d2] + rem

def build_binary_generator() -> np.ndarray:
    """
    24 x 64 matrix over GF(2): each row encodes one single-bit unit vector
    across the 3 data codewords into all 8 codewords (64 bits).
    """
    G_b = np.zeros((24, 64), dtype=np.uint8)
    for bit_idx in range(24):
        d = [0, 0, 0]
        d[bit_idx // 8] = 1 << (7 - (bit_idx % 8))
        cw8 = rs_encode_3_to_5(d[0], d[1], d[2])
        for cw_i, byte_val in enumerate(cw8):
            for b in range(8):
                G_b[bit_idx, cw_i * 8 + b] = (byte_val >> (7 - b)) & 1
    return G_b


# ---------------------------------------------------------------------------
# 2. Ordered Statistics Decoding (OSD) with Regret-Sorted Flip Search
# ---------------------------------------------------------------------------
def decode_osd(llr_matrix: np.ndarray, max_order: int = 3, top_k: int = 5):
    """
    Finds the top_k valid RS(8, 3) codewords with minimum continuous LLR regret,
    even when >50% of bits are 0.0 and some confident bits are wrong.
    """
    y = llr_matrix.reshape(64)
    reliabilities = np.abs(y)
    # Hard decision: positive = white = 0, negative = black = 1
    hard_bits = (y < 0).astype(np.uint8)

    # Sort columns from most reliable bit to least reliable bit
    perm = np.argsort(-reliabilities, kind="stable")
    y_perm = y[perm]
    hard_perm = hard_bits[perm]
    rel_perm = reliabilities[perm]

    G_b = build_binary_generator()
    G_perm = G_b[:, perm].copy()  # shape (24, 64)

    # Find 24 linearly independent columns from left to right (Most Reliable Basis)
    basis_cols = []
    pivot_row = 0
    for col in range(64):
        if pivot_row == 24:
            break
        # Find a row >= pivot_row with a 1 in this column
        ones = np.where(G_perm[pivot_row:, col] == 1)[0]
        if len(ones) == 0:
            continue
        r = pivot_row + int(ones[0])
        if r != pivot_row:
            G_perm[[pivot_row, r]] = G_perm[[r, pivot_row]]
        # Eliminate this column from all other rows
        for other_r in range(24):
            if other_r != pivot_row and G_perm[other_r, col] == 1:
                G_perm[other_r] ^= G_perm[pivot_row]
        basis_cols.append(col)
        pivot_row += 1

    # Reorder so the 24 independent basis columns sit at indices 0..23: [I_24 | P]
    non_basis_cols = [c for c in range(64) if c not in set(basis_cols)]
    col_order = basis_cols + non_basis_cols
    G_sys = G_perm[:, col_order]         # [I_24 | P]
    full_perm = perm[col_order]          # maps sys_idx -> original 0..63 bit index
    hard_sys = hard_perm[col_order]
    y_sys = y_perm[col_order]
    rel_sys = rel_perm[col_order]

    # Precompute max possible correlation score for regret calculation
    max_possible_score = float(np.sum(np.abs(y_sys)))

    # Generate flip patterns on the 24 basis bits sorted by increasing flip regret
    patterns = []
    for order in range(max_order + 1):
        for comb in itertools.combinations(range(24), order):
            flip_cost = float(np.sum(rel_sys[list(comb)]))
            patterns.append((flip_cost, comb))
    patterns.sort(key=lambda item: item[0])

    results = []
    seen_cws = set()

    for _, comb in patterns:
        info_bits = hard_sys[:24].copy()
        if comb:
            info_bits[list(comb)] ^= 1

        # Reconstruct all 64 bits via GF(2) matrix multiply: info_bits @ G_sys
        cw_sys = (info_bits @ G_sys) & 1

        # Compute exact continuous LLR regret across ALL 64 bits
        signs = np.where(cw_sys == 0, 1.0, -1.0)
        score = float(np.dot(signs, y_sys))
        regret = max_possible_score - score

        # Un-permute back to original 8x8 codeword layout
        cw_orig = np.zeros(64, dtype=np.uint8)
        cw_orig[full_perm] = cw_sys
        cw_bytes = tuple(int(np.packbits(cw_orig[i * 8:(i + 1) * 8])[0]) for i in range(8))

        if cw_bytes not in seen_cws:
            seen_cws.add(cw_bytes)
            results.append((regret, cw_bytes))

    results.sort(key=lambda item: item[0])
    return results[:top_k]


if __name__ == "__main__":
    top_matches = decode_osd(llr, max_order=3, top_k=100)
    for rank, (regret, cw) in enumerate(top_matches, 1):
        ascii_preview = "".join(chr(b - 1) if 1 <= b <= 128 else f"[{b}]" for b in cw[:3])
        print(f"#{rank} | Total Regret={regret:6.2f} | Codewords={list(cw)} | Data ASCII={ascii_preview!r}")
