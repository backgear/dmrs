"""Boundary steps on the blue-tape fixture, for docs/steps.md.

    python tools/make_steps_figure.py

Locates the 18x18 code in tests/fixtures/images/blue-tape.png, resamples it upright at S pixels per module, and
writes two SVGs to docs/_static/:

- steps-arrows.svg: the code with a split black/white circle on each boundary that supports a transition.
  The white half faces the brighter module; diameter grows gently with the transition's likelihood lead over
  the best alternative, with fixed bounds for legibility. Boundaries nearer "same color" get no mark.
  Modules the tape's edge cuts are hatched: they and their boundaries say nothing.
- steps-evidence.svg: per-module evidence from Maps and from steps, side by side, shaded by P(white), with
  modules that have no evidence in a flat tint. Both border rings are hatched to keep the interior
  comparison consistent; the known pattern is not displayed as measured evidence.
"""
import argparse
import base64
from pathlib import Path

import cv2
import numpy as np

import dmrs
from dmrs.steps import boundary_steps
from dmrs.reference.steps import _boundary_loglik

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "images" / "blue-tape.png"
N, S, PAD = 18, 32, 1  # symbol size, pixels per module in the figure, modules of quiet zone shown
SI = 12  # pixels per module in the embedded photo; the photo has about 9
FL = 12


def upright(place):
    """The code resampled so module (r, c) covers [SI*(c+PAD), SI*(c+PAD+1)) x [SI*(r+PAD), ...)."""
    side = (N + 2 * PAD) * SI
    X, Y = np.meshgrid(np.arange(side) + 0.5, np.arange(side) + 0.5)
    u = X / SI - PAD - N / 2
    v = Y / SI - PAD - N / 2
    A = place._A
    mx = (A[0, 0] * u + A[0, 1] * v + A[0, 2]).astype(np.float32)
    my = (A[1, 0] * u + A[1, 1] * v + A[1, 2]).astype(np.float32)
    return cv2.remap(place._crop, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def png_uri(img):
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def transition_mark(x, y, brighter_after, horizontal, confidence):
    """White faces the brighter neighbor; bounded diameter shows relative transition confidence."""
    radius = 4 + 5 * (1 - np.exp(-max(0., confidence) / 3))
    angle = (0 if horizontal else 90) + (0 if brighter_after else 180)
    return (f'<g transform="translate({x:.2f} {y:.2f}) rotate({angle})">'
            f'<circle r="{radius:.2f}" fill="white" stroke="white" stroke-width="2.5"/>'
            f'<path d="M0,{-radius:.2f} A{radius:.2f},{radius:.2f} 0 0 0 0,{radius:.2f} Z" fill="#111"/>'
            f'<circle r="{radius:.2f}" fill="none" stroke="#222" stroke-width="0.7"/>'
            '</g>')


def arrows_svg(place):
    img = upright(place)
    side = (N + 2 * PAD) * S
    pairs, mid, s, scale, noise, keep, region = boundary_steps(place._crop, place._A, N)
    ll = _boundary_loglik(s, scale, noise)
    out = [f'<image href="{png_uri(img)}" x="0" y="0" width="{side}" height="{side}"/>']
    out.append('<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" '
               'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="#d62728" stroke-width="2"/>'
               '</pattern></defs>')
    for i in np.flatnonzero(region == -1):
        r, c = divmod(int(i), N)
        out.append(f'<rect x="{(c + PAD) * S}" y="{(r + PAD) * S}" width="{S}" height="{S}" fill="url(#hatch)" '
                   f'opacity="0.8"/>')
    marks = 0
    for i in np.flatnonzero(keep):
        t = s[i] / scale[i]
        if abs(t) < 0.5:
            continue  # nearer "same" than a transition: no mark
        r, c = mid[i]
        x, y = (c + PAD + 0.5) * S, (r + PAD + 0.5) * S
        transition = ll[i, 0, 1] if t > 0 else ll[i, 1, 0]
        alternative = max(ll[i, 0, 0], ll[i, 1, 0] if t > 0 else ll[i, 0, 1])
        # Adjacent columns differ by one; adjacent rows differ by N.
        horizontal = pairs[i, 1] - pairs[i, 0] == 1
        out.append(transition_mark(x, y, t > 0, horizontal, transition - alternative))
        marks += 1
    return side, out, marks


def evidence_svg(place):
    grids = [("Maps", place.weights("maps")), ("Steps", place.weights("steps"))]
    cell, gap, top = 12, 28, 22
    W = 2 * N * cell + gap
    out = ['<defs><pattern id="supplied-border" width="5" height="5" patternUnits="userSpaceOnUse">'
           '<rect width="5" height="5" fill="#eee"/>'
           '<path d="M-1,1 L1,-1 M0,5 L5,0 M4,6 L6,4" stroke="#999" stroke-width="0.7"/>'
           '</pattern></defs>']
    for k, (name, w) in enumerate(grids):
        x0 = k * (N * cell + gap)
        aside = int((w[1:-1, 1:-1] == 0).sum())
        out.append(f'<text x="{x0 + N * cell / 2}" y="{top - 8}" font-size="{FL + 1}" text-anchor="middle">'
                   f'{name}: {aside} of {(N - 2) ** 2} set aside</text>')
        for r in range(N):
            for c in range(N):
                e = w[r, c]
                fixed = r in (0, N - 1) or c in (0, N - 1)
                if fixed:
                    fill = "url(#supplied-border)"
                elif e == 0:
                    fill = "#cfe3f5"
                else:
                    v = round(255 / (1 + np.exp(-np.clip(e, -30, 30))))
                    fill = f"rgb({v},{v},{v})"
                out.append(f'<rect x="{x0 + c * cell}" y="{top + r * cell}" width="{cell}" height="{cell}" '
                           f'fill="{fill}" stroke="#bbb" stroke-width="0.3"/>')
    H = top + N * cell + 40
    out.append(f'<text x="0" y="{H - 22}" font-size="{FL}" fill="#444">shade: P(white); pale blue: no evidence</text>')
    out.append(f'<text x="0" y="{H - 6}" font-size="{FL}" fill="#444">hatched border: supplied pattern, not measured</text>')
    return W, H, out


def wrap(W, H, title, body):
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
                      f'font-family="sans-serif" role="img">', f"<title>{title}</title>",
                      f'<rect width="{W}" height="{H}" fill="white"/>', *body, "</svg>"]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrows-only", action="store_true", help="leave the module-evidence figure unchanged")
    args = parser.parse_args()
    image = cv2.imread(str(FIXTURE))
    place = dmrs.locate(image, N, (92, 89), 8.7, maps=dict(white_span=9, chroma_max=28.0), strategy="phase")
    side, body, marks = arrows_svg(place)
    H = side + 52
    legend = [transition_mark(12, side + 14, True, True, 3),
              transition_mark(34, side + 14, True, False, 3),
              f'<text x="50" y="{side + 18}" font-size="{FL}">white half faces brighter neighbor</text>',
              transition_mark(12, side + 38, True, True, .2),
              transition_mark(34, side + 38, True, True, 6),
              f'<text x="50" y="{side + 42}" font-size="{FL}">larger: stronger transition evidence (bounded scale)</text>',
              f'<rect x="408" y="{side + 8}" width="12" height="12" fill="url(#hatch)"/>',
              f'<text x="426" y="{side + 18}" font-size="{FL}">cut by the tape edge</text>']
    (ROOT / "docs" / "_static" / "steps-arrows.svg").write_text(
        wrap(max(side, 600), H, "Split circles show dark-light transitions across boundaries; size indicates confidence",
             body + legend))
    if not args.arrows_only:
        W, H2, ev = evidence_svg(place)
        (ROOT / "docs" / "_static" / "steps-evidence.svg").write_text(
            wrap(W, H2, "Module evidence from Maps and from boundary steps on the blue-tape label", ev))
    print(f"{marks} transition circles")


if __name__ == "__main__":
    main()
