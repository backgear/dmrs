"""Does the regret-ordered list contain the truth, and where? AWGN channel, native decoder."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import qr_corpus as qc  # noqa: E402
import qr_soft as qs  # noqa: E402


def main():
    rng = np.random.default_rng(11)
    print("sigma margin | rank1 | in list not rank1 | absent/empty | median len | capped")
    for sigma in (0.5, 0.6, 0.7, 0.8):
        for margin in (4.0, 10.0):
            rank = []
            lens, caps = [], 0
            for i in range(150):
                version = int(rng.integers(1, 7))
                text, black = qc.make_symbol(rng, version, "LMQH"[i % 4])
                x = np.where(black, 1.0, -1.0) + rng.normal(0, sigma, black.shape)
                ev = 2 * x / sigma ** 2
                want, _, _ = qs.truth_data(version, black)
                lst, cap = qs.decode_list(version, ev, margin=margin, limit=20)
                caps += cap
                lens.append(len(lst))
                r = next((j for j, f in enumerate(lst) if f[3] == want), None)
                rank.append(r)
            n = len(rank)
            r1 = sum(r == 0 for r in rank)
            inl = sum(r is not None and r > 0 for r in rank)
            print(f"{sigma:.1f} {margin:5.1f} | {r1:3d} | {inl:3d} | {n - r1 - inl:3d} | "
                  f"{int(np.median(lens))} | {caps}", flush=True)


if __name__ == "__main__":
    main()
