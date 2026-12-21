"""Compare recomputed results (reports/) with the reference results (resultats_reference/).

Every numeric value of the JSON files present in both folders is compared with a relative
tolerance (1 % by default, --tol option). Hardware-related differences (floating-point
arithmetic, multi-threaded TensorFlow) usually stay well below it.

Usage: python scripts/verifier.py [--tol 0.01]
"""

import json
import math
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF, NOUV = os.path.join(RACINE, "resultats_reference"), os.path.join(RACINE, "reports")
TOL = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 0.01


def feuilles(x, chemin=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from feuilles(v, f"{chemin}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from feuilles(v, f"{chemin}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield chemin, float(x)


def main():
    n_fich = n_val = n_ecart = 0
    for dossier, _, fichiers in os.walk(REF):
        for f in sorted(fichiers):
            if not f.endswith(".json"):
                continue
            ref = os.path.join(dossier, f)
            nouv = os.path.join(NOUV, os.path.relpath(ref, REF))
            if not os.path.exists(nouv):
                print(f"missing: {os.path.relpath(nouv, RACINE)}")
                continue
            with open(ref, encoding="utf-8") as f:
                a = dict(feuilles(json.load(f)))
            with open(nouv, encoding="utf-8") as f:
                b = dict(feuilles(json.load(f)))
            n_fich += 1
            for k, v in a.items():
                if k not in b or (math.isnan(v) and math.isnan(b[k])):
                    continue
                n_val += 1
                if abs(b[k] - v) > TOL * max(abs(v), 1e-9) and abs(b[k] - v) > 1e-6:
                    n_ecart += 1
                    if n_ecart <= 50:
                        cle = f"{os.path.relpath(ref, REF)}{k}"
                        print(f"difference {cle}: reference {v:.6g}, obtained {b[k]:.6g}")
    print(f"{n_fich} files, {n_val} values compared, {n_ecart} differences above {TOL:.0%}")
    sys.exit(1 if n_ecart else 0)


if __name__ == "__main__":
    main()
