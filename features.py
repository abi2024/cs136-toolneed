"""features.py - one row per question: the count k and surface features s_n.

AI-written plumbing (Claude, Dec 7 2026). Disclose. Computes no model.

Reads the authors' files (chengez/Tool-Cognition-Action, pinned commit):
  raw_data/<data>/<model>/{necessary,unnecessary}_{called,Notcalled}.json  -> k, T
  raw_data/<data>/math_arithmetic.json                                     -> family
Writes <out>/questions.csv with columns:
  group, row_in_group  : which authors' file the question is in, and its position.
                         The authors' extraction saves hidden states per group file
                         in file order, so (group, row_in_group) joins to h_n.
  id, expression, family, k, T
  n_operands, max_digits, n_plus, n_minus, n_times, n_mod, has_paren   (= s_n)
No standardisation and no label cut here: tau and scaling belong in models.py.

Usage:  python features.py --tca /workspace/vendor/tca --model_name Qwen3-4B --out <run folder>
"""
import argparse, csv, json, os, re

GROUPS = ["necessary_called", "necessary_Notcalled", "unnecessary_called", "unnecessary_Notcalled"]
FEATURES = ["n_operands", "max_digits", "n_plus", "n_minus", "n_times", "n_mod", "has_paren"]


def surface_features(expr):
    """Every operator in this dataset is written with spaces around it and there is
    no unary minus (checked on all 4,000 expressions, Dec 7), so plain counts work."""
    numbers = re.findall(r"\d+", expr)
    return {
        "n_operands": len(numbers),
        "max_digits": max(len(x) for x in numbers),
        "n_plus": expr.count(" + "),
        "n_minus": expr.count(" - "),
        "n_times": expr.count(" * "),
        "n_mod": expr.count(" % "),
        "has_paren": int("(" in expr),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tca", required=True, help="folder of the authors' repo")
    ap.add_argument("--data_name", default="math_arithmetic_union")
    ap.add_argument("--model_name", default="Qwen3-4B")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    base = os.path.join(a.tca, "raw_data", a.data_name)
    with open(os.path.join(base, "math_arithmetic.json")) as f:
        family = {r["expression"]: r["family"] for r in json.load(f)}

    rows = []
    for g in GROUPS:
        with open(os.path.join(base, a.model_name, g + ".json")) as f:
            for i, r in enumerate(json.load(f)):
                md = r["metadata"]
                rows.append({"group": g, "row_in_group": i, "id": r["id"],
                             "expression": md["expression"], "family": family[md["expression"]],
                             "k": md["correct_count"], "T": md["total_samples"],
                             **surface_features(md["expression"])})

    # Sanity checks: fail loudly rather than write a wrong table.
    assert len({r["id"] for r in rows}) == len(rows), "duplicate question ids"
    assert len({r["expression"] for r in rows}) == len(family), "questions missing vs math_arithmetic.json"
    for r in rows:
        assert 0 <= r["k"] <= r["T"], r["id"]
        assert r["n_operands"] == r["n_plus"] + r["n_minus"] + r["n_times"] + r["n_mod"] + 1, r["expression"]

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "questions.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
