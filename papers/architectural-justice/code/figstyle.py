"""figstyle.py -- one print style for every figure in the paper.

Written for reproduction in a printed journal or textbook:
  * figures are drawn at their printed width (full text width 6.3 in; one column 3.5 in), so
    font sizes in the file are the sizes on the page: 8.5 pt titles and axis labels, 7.5 pt
    legends and notes, 7 pt tick labels, nothing smaller;
  * colours come from the Okabe-Ito palette, which stays distinguishable for the common forms of
    colour-vision deficiency, and no distinction relies on colour alone: every series also has its
    own marker shape, fill, hatch or line style, so the figures read correctly in greyscale;
  * PNG at 600 dpi, the minimum Springer asks for combination artwork (lines with text).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FULL_W = 6.3          # printed text width, inches
COL_W = 3.5           # one column, inches
DPI = 600

# Okabe-Ito
BLACK, ORANGE, SKY, GREEN, YELLOW, BLUE, VERMILLION, PURPLE = (
    "#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7")
GREY = "#7f7f7f"; LIGHT = "#d9d9d9"; ALARM = "#B2182B"

# protected group (women / younger) and the rest: colour AND marker AND fill differ
GROUP = {1: dict(color=VERMILLION, marker="o", mfc=VERMILLION, hatch=None, label="Women"),
         0: dict(color=BLUE, marker="s", mfc="white", hatch="////", label="Men")}

# model variants: one colour and one marker each
VARIANT = {"base": dict(color=BLACK, marker="o", label="Baseline (all variables)"),
           "dropgroup": dict(color=VERMILLION, marker="^", label="Group attribute removed"),
           "noprot": dict(color=ORANGE, marker="v", label="All protected variables removed"),
           "qrgf": dict(color=BLUE, marker="s", label="QRGF (+ AD-3)"),
           "eo": dict(color=PURPLE, marker="D", label="Equalized Odds + seed vote")}

# datasets: colour, marker and line style
DATASET = {"brazil": dict(color=VERMILLION, marker="o", ls="-"),
           "taiwan": dict(color=BLUE, marker="s", ls="--"),
           "german": dict(color=BLACK, marker="^", ls=":"),
           "usa": dict(color=GREEN, marker="D", ls="-.")}


def apply():
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.direction": "out",
        "ytick.direction": "out", "lines.linewidth": 1.3, "lines.markersize": 4.5,
        "legend.frameon": False, "legend.handlelength": 2.2, "hatch.linewidth": 0.6,
        "axes.titlelocation": "left", "axes.titleweight": "normal", "axes.titlepad": 6,
        "savefig.dpi": DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "ps.fonttype": 42})


def title(ax, letter, text):
    """Panel title with its letter in bold at the start, left-aligned over the panel."""
    ax.set_title(r"$\mathbf{" + letter + "}$   " + text)
