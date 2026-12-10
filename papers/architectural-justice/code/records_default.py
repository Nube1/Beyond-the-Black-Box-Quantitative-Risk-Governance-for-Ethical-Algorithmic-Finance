"""Brazil: observed bad rate by number of formal-footprint records (Figure 2b, Section 8).

Reads results/brazil_oof.csv.gz (columns y = default, d = records held, 0-8), written by
run_audits.py. Writes results/brazil_default_by_records.csv and
paper/records_results.tex. Counts under 300 are left out, as in Figure 2b.

    python code/records_default.py
"""
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
MIN_N = 300


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def main():
    o = pd.read_csv(ROOT / "results" / "brazil_oof.csv.gz", usecols=["y", "d"])
    overall = o["y"].mean()
    t = o.groupby("d")["y"].agg(n="size", bad="sum").reset_index()
    t = t[t["n"] >= MIN_N].copy()
    t["rate"] = t["bad"] / t["n"]
    t["lo"], t["hi"] = wilson(t["bad"].values, t["n"].values)
    t["above_overall"] = t["lo"] > overall            # interval entirely above the overall rate
    t.to_csv(ROOT / "results" / "brazil_default_by_records.csv", index=False)

    one = t[t["d"] == 1].iloc[0]
    rest = t[t["d"] > 1]
    rates = t.sort_values("d")["rate"].values
    summary = dict(overall=overall, one_rate=one["rate"], one_lo=one["lo"], one_hi=one["hi"],
                   rest_min=rest["rate"].min(), rest_max=rest["rate"].max(),
                   rest_d=[int(rest["d"].min()), int(rest["d"].max())],
                   only_one_above=bool(t["above_overall"].sum() == 1 and one["above_overall"]),
                   monotone_decreasing=bool(np.all(np.diff(rates) <= 0)))
    (ROOT / "results" / "brazil_default_by_records.json").write_text(json.dumps(summary, indent=1))

    pc = lambda x: f"{100 * x:.1f}"
    macros = {"RecOverall": pc(overall), "RecOne": f"{pc(one['rate'])} [{pc(one['lo'])}, {pc(one['hi'])}]",
              "RecRestMin": pc(summary["rest_min"]), "RecRestMax": pc(summary["rest_max"]),
              "RecRestFrom": str(summary["rest_d"][0]), "RecRestTo": str(summary["rest_d"][1])}
    tex = "% Written by code/records_default.py -- do not edit by hand.\n" + "".join(
        f"\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())
    (ROOT / "paper" / "records_results.tex").write_text(tex)
    print(t.round(4).to_string(index=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
