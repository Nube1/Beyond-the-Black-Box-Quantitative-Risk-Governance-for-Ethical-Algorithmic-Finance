"""Re-evaluate two record edits with fold-specific empirical overlap."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import score_sensitivity as ss

def evaluate(data_dir):
    _, X, y, _, _ = ss.ba.design(ss.bab.load(data_dir))
    X = X.drop(columns=ss.ba.cols(X, ["SEX"])).fillna(0)
    matrix = ss.core.clean(X)
    records = list(ss.RECORDS.values())
    footprint = sum((ss.holds(X, fields).astype(int) << j) for j, fields in enumerate(records))
    rows = []
    for seed in range(5):
        for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            model = ss.core.model(seed, len(y)).fit(matrix.iloc[train], y[train])
            threshold = np.quantile(model.predict_proba(matrix.iloc[train])[:, 1], 1-y.mean())
            original = model.predict_proba(matrix.iloc[test])[:, 1]
            keys = X[["PRODUCT", "PAYMENT_DAY", "QUANT_BANKING_ACCOUNTS"]].copy()
            keys["pattern"] = footprint
            frequencies = keys.iloc[train].value_counts()
            for name, fields in (("homephone", records[0]), ("all", sum(records, []))):
                edited = X.iloc[test].copy()
                edited.loc[:, fields] = 0
                scores = model.predict_proba(ss.core.clean(edited))[:, 1]
                edited_keys = keys.iloc[test].copy()
                edited_keys["pattern"] = footprint[test] & ~1 if name == "homephone" else 0
                if name == "all":
                    edited_keys["QUANT_BANKING_ACCOUNTS"] = 0
                matched = frequencies.reindex(pd.MultiIndex.from_frame(edited_keys), fill_value=0).values >= 5
                eligible = ss.holds(X.iloc[test], fields)
                rows.append(pd.DataFrame(dict(edit=name, customer=test, support=matched,
                    change=scores-original, up=(original<threshold)&(scores>=threshold),
                    down=(original>=threshold)&(scores<threshold)))[eligible])
    results = {}
    for edit, data in pd.concat(rows).groupby("edit"):
        supported = data.groupby("customer").support.all()
        for subset, kept in (("all", data), ("supported", data[data.customer.isin(supported[supported].index)])):
            results[edit+"_"+subset] = dict(n=int(kept.customer.nunique()), **(100*kept[["change","up","down"]].mean()).to_dict())
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()
    (Path(ss.ROOT)/"results"/"mask_support.json").write_text(json.dumps(evaluate(args.data_dir), indent=2))
