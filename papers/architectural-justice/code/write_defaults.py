"""Write paper/results_defaults.tex: every result macro starts as a red placeholder.

Each *_results.tex file written by the analysis scripts redefines these with
\\renewcommand, so a number that has not been computed shows up in red in the PDF
instead of breaking the build.  Run after any script that adds new macros:

    python code/write_defaults.py [paper_dir ...]
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def write(paper_dir):
    paper_dir = pathlib.Path(paper_dir)
    names = set()
    for f in sorted(paper_dir.glob("*_results.tex")):
        names.update(re.findall(r"\\renewcommand\{\\([A-Za-z]+)\}", f.read_text()))
    lines = ["% Written by code/write_defaults.py: every result macro starts as a red placeholder.",
             r"\providecommand{\pending}[1]{\textcolor{red}{[#1]}}"]
    lines += [r"\providecommand{\%s}{\pending{not computed}}" % n for n in sorted(names)]
    (paper_dir / "results_defaults.tex").write_text("\n".join(lines) + "\n")
    print(f"{paper_dir}/results_defaults.tex: {len(names)} macros")


if __name__ == "__main__":
    for d in (sys.argv[1:] or [ROOT / "paper"]):
        write(d)
