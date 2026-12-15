"""Fit three fixed character probes with group-disjoint out-of-fold scores."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.sparse import hstack
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

D = Path(__file__).resolve().parent


def read(path):
    return [json.loads(row) for row in path.read_text(encoding="utf8").splitlines()]


def folds(keys, x, y):
    roots = list(range(len(keys)))

    def root(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    seen = {}
    for i, k in enumerate(keys):
        for tag, value in enumerate((y[k]["product"], x[k]["image"], x[k]["query"])):
            owner = seen.setdefault((tag, value), i)
            roots[root(i)] = root(owner)
    return [root(i) for i in range(len(keys))]


def compute(data, seed=20261214):
    x = {r["id"]: r for r in read(data / "inputs.jsonl")}
    y = {r["id"]: r for r in read(data / "references.jsonl") if r["task"] == "single"}
    pairs = [r for r in read(data / "pairs.jsonl") if r["kind"] == "request"]
    keys = list(y)
    target = np.array([y[k]["label"] for k in keys])
    feature = {f: np.array([x[k][f] for k in keys]) for f in ["query", "product_text"]}
    gr = folds(keys, x, y)
    rows = {k: dict(id=k) for k in keys}
    for num, (tr, te) in enumerate(
        GroupKFold(5, shuffle=True, random_state=seed).split(keys, target, gr)
    ):
        for field in ("product", "image", "query"):
            vals = y if field == "product" else x
            assert not set(vals[keys[i]][field] for i in tr) & set(
                vals[keys[i]][field] for i in te
            )
        trm, tem = [], []
        for f in feature:
            vec = TfidfVectorizer(
                analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True
            )
            trm.append(vec.fit_transform(feature[f][tr]))
            tem.append(vec.transform(feature[f][te]))
        for name, u, v in [
            ("request", trm[0], tem[0]),
            ("listing", trm[1], tem[1]),
            ("both", hstack(trm), hstack(tem)),
        ]:
            model = LogisticRegression(
                C=1.0, solver="liblinear", max_iter=1000, random_state=seed
            )
            model.fit(u, target[tr])
            for i, p in zip(te, model.predict_proba(v)[:, 1]):
                k = keys[i]
                rows[k].update(fold=num)
                rows[k][name] = float(p)
    assert len(set(gr)) == 720 and all(
        rows[p["a"]]["fold"] == rows[p["b"]]["fold"] for p in pairs
    )
    results = {}
    for name in ("request", "listing", "both"):
        probs = [r[name] for r in rows.values()]
        preds = [int(p > 0.5) for p in probs]
        both = [
            int(rows[p["a"]][name] > 0.5 and rows[p["b"]][name] <= 0.5) for p in pairs
        ]
        results[name] = dict(
            records=len(keys),
            correct=int(sum(preds == target)),
            balanced=float(balanced_accuracy_score(target, preds)),
            auc=float(roc_auc_score(target, probs)),
            joint=sum(both),
            pairs=len(pairs),
            one_char=sum(z for z, p in zip(both, pairs) if p["single_char"]),
            strictly_ordered=sum(
                rows[p["a"]][name] > rows[p["b"]][name] for p in pairs
            ),
        )
    return list(rows.values()), results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=D.parents[1] / "CardShift-CN-data")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows, main = compute(a.data)
    with (a.out / "oof.jsonl").open("w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    seeds = {str(t): compute(a.data, t)[1] for t in range(20261215, 20261220)}
    (a.out / "probes.json").write_text(
        json.dumps({"main": main, "additional_seeds": seeds}, indent=2) + "\n"
    )
    print(json.dumps(main))
