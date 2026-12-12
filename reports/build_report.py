"""Builds the consolidated project PDF from the executed notebook + saved artifacts.
Usage: python build_report.py "Member 1 name (roll)" "Member 2 name (roll)"   (names optional)"""
import sys, base64, io, os, json
import numpy as np, pandas as pd
import nbformat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether)

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "..", "notebooks", "01_end_to_end_pipeline.ipynb")
OUT = os.path.join(HERE, "Final_Project_Report.pdf")
FIG = os.path.join(HERE, "figs"); os.makedirs(FIG, exist_ok=True)
M1 = sys.argv[1] if len(sys.argv) > 1 else "Member 1 (Roll No.)"
M2 = sys.argv[2] if len(sys.argv) > 2 else "Member 2 (Roll No.)"

# ----------------------------------------------------------------------------- plotly JSON -> matplotlib
def dec(v):
    if isinstance(v, dict) and "bdata" in v:
        a = np.frombuffer(base64.b64decode(v["bdata"]), dtype=np.dtype(v["dtype"]))
        return a.reshape(tuple(int(s) for s in v["shape"].split(","))) if "shape" in v else a
    return np.asarray(v) if isinstance(v, (list, tuple)) else v

def cc(c, default=None):
    if not isinstance(c, str): return default
    if c.startswith("rgb"):
        v = [float(x) for x in c[c.index("(")+1:c.index(")")].split(",")[:3]]
        return tuple(x/255 for x in v)
    return c

PAL = ["#000000", "#555555", "#888888", "#AAAAAA", "#333333", "#777777", "#BBBBBB", "#222222"]
LSTY = ["-", "--", ":", "-.", "-", "--", ":"]

def render(fig, path, size=(7.2, 3.7)):
    lay = fig.get("layout", {})
    title = lay.get("title"); title = title.get("text") if isinstance(title, dict) else title
    data = fig["data"]
    horiz = any(t.get("type") == "bar" and t.get("orientation") == "h" for t in data)
    n_cat = max([len(dec(t.get("y" if horiz else "x", []))) for t in data if t.get("type") == "bar"] + [0])
    h = size[1] + (0.18 * max(0, n_cat - 8) if horiz else 0.0)
    f, ax = plt.subplots(figsize=(size[0], h))
    for i, t in enumerate(data):
        ty = t.get("type"); col = PAL[i % len(PAL)]
        lab = t.get("name")
        if ty == "histogram":
            ax.hist(dec(t["x"]), bins=t.get("nbinsx", 50), color="#555555", edgecolor="white", lw=.3)
        elif ty == "bar":
            x, y = dec(t["x"]), dec(t["y"])
            mc = t.get("marker", {}).get("color")
            cols = ["#000000" if (isinstance(v, (int, float)) and v > 0) else "#999999" for v in x] if horiz and mc is not None else col
            if horiz:
                ax.barh([str(v) for v in y], x, color=cols if isinstance(cols, list) else "#555555", label=lab)
            else:
                ax.bar([str(v) for v in x], y, color="#555555", label=lab)
                txt = t.get("text")
                if txt is not None:
                    for k, s in enumerate(list(txt)):
                        ax.text(k, y[k], str(s).replace("<br>", "\n"), ha="center", va="bottom", fontsize=5.5)
                plt.setp(ax.get_xticklabels(), rotation=35 if n_cat > 4 else 0, ha="right" if n_cat > 4 else "center", fontsize=6.5)
        elif ty == "scatter":
            x, y = dec(t["x"]), dec(t["y"])
            ls = LSTY[i % len(LSTY)] if len(data) > 1 else {"dash": "--", "dot": ":"}.get((t.get("line") or {}).get("dash"), "-")
            lw = (t.get("line") or {}).get("width", 1.6) / 2.2
            mode = t.get("mode", "lines")
            kw = dict(label=lab, color=col)
            if t.get("fill"):
                ax.fill_between(x, y, alpha=.25, color=col, label=lab)
            ax.plot(x, y, ls=ls, lw=max(lw, .8), marker="o" if "markers" in mode else None, ms=3, **kw) if "lines" in mode or "markers" in mode else None
        elif ty == "heatmap":
            z = dec(t["z"]); xs = [str(v) for v in dec(t["x"])]; ys = [str(v) for v in dec(t["y"])]
            neg = np.nanmin(z) < 0
            im = ax.imshow(np.ma.masked_invalid(z.astype(float)), cmap="Greys", vmin=-1 if neg else None, vmax=1 if neg else None, aspect="auto")
            ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs, rotation=60, ha="right", fontsize=6)
            ax.set_yticks(range(len(ys))); ax.set_yticklabels(ys, fontsize=6)
            if z.size <= 30 or z.shape[0] <= 4:
                for a in range(z.shape[0]):
                    for b in range(z.shape[1]):
                        ax.text(b, a, f"{z[a, b]:,.0f}" if z.max() > 5 else f"{z[a, b]:.2f}", ha="center", va="center", fontsize=11, color="black")
            else:
                for a in range(z.shape[0]):
                    for b in range(z.shape[1]):
                        ax.text(b, a, "" if np.isnan(z[a, b]) else f"{z[a, b]:.2f}", ha="center", va="center", fontsize=4.5)
            f.colorbar(im, ax=ax, fraction=.03)
    for s in lay.get("shapes", []):
        if s.get("type") == "line":
            if s.get("x0") == s.get("x1") and not horiz: ax.axvline(s["x0"], ls="--", c="k", lw=.9)
            elif s.get("y0") == s.get("y1"): ax.axhline(s["y0"], ls="--", c="k", lw=.9)
            elif s.get("x0") == s.get("x1"): ax.axvline(s["x0"], ls="--", c="k", lw=.9)
    for a in lay.get("annotations", []):
        if a.get("text") and ("y" in a) and a.get("yref") in (None, "y") and a.get("xref") == "x domain":
            ax.text(.99, a["y"], a["text"], transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6)
    xt = (lay.get("xaxis") or {}).get("title"); yt = (lay.get("yaxis") or {}).get("title")
    xt = xt.get("text") if isinstance(xt, dict) else xt; yt = yt.get("text") if isinstance(yt, dict) else yt
    if xt and not horiz: ax.set_xlabel(xt, fontsize=8)
    if xt and horiz: ax.set_xlabel(xt, fontsize=8)
    if yt: ax.set_ylabel(yt, fontsize=8)
    if (lay.get("xaxis") or {}).get("type") == "log": ax.set_xscale("log")
    if (lay.get("yaxis") or {}).get("tickformat") == ".0%":
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    if horiz: ax.invert_yaxis()
    ax.tick_params(labelsize=7)
    if title: ax.set_title(title.replace("<br>", " "), fontsize=8.5, fontweight="bold")
    if len([t for t in data if t.get("name")]) > 1 and data[0].get("type") != "heatmap":
        ax.legend(fontsize=5.8, frameon=False, loc="best")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    f.tight_layout(); f.savefig(path, dpi=170); plt.close(f)
    return path

nb = nbformat.read(NB, 4)
figs = {}
for i, c in enumerate(nb.cells):
    if c.cell_type != "code": continue
    for o in c.outputs:
        d = o.get("data", {})
        if "application/vnd.plotly.v1+json" in d:
            f = d["application/vnd.plotly.v1+json"]
            t = (f.get("layout", {}).get("title") or {}); t = t.get("text") if isinstance(t, dict) else t
            figs[(i, t)] = f

def fig_by(substr, cell=None):
    for (i, t), f in figs.items():
        if t and substr in t and (cell is None or i == cell):
            safe = "".join(ch if ch.isalnum() else "_" for ch in substr)[:40]
            return render(f, os.path.join(FIG, f"c{i}_{safe}.png"), size=(4.2, 3.4) if "Confusion" in t else (7.2, 4.6) if "ROC" in t or "precision" in t.lower() or "Correlation heatmap" in t or "Odds" in t else (7.2, 3.7))
    raise KeyError(substr)


# ----------------------------------------------------------------------------- PDF helpers (Times, black only)
BLK = colors.black
F, FB, FI = "Times-Roman", "Times-Bold", "Times-Italic"
B = ParagraphStyle("B", fontName=F, fontSize=11.5, leading=15, textColor=BLK, spaceAfter=5)
H1 = ParagraphStyle("H1", fontName=FB, fontSize=17, leading=21, textColor=BLK, spaceBefore=4, spaceAfter=8)
H2 = ParagraphStyle("H2", fontName=FB, fontSize=13, leading=16, textColor=BLK, spaceBefore=8, spaceAfter=4, keepWithNext=1)
CAP = ParagraphStyle("CAP", fontName=FI, fontSize=9.5, leading=11.5, textColor=BLK, alignment=1, spaceAfter=7)
CELL = ParagraphStyle("CELL", fontName=F, fontSize=10, leading=12, textColor=BLK)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName=FB)
W = A4[0] - 4.4 * cm

def P(t, st=B): return Paragraph(t, st)
def bullets(items):
    return [Paragraph("&bull;&nbsp; " + x, ParagraphStyle("bl", parent=B, leftIndent=14, firstLineIndent=-10, spaceAfter=3)) for x in items]

def table(rows, widths=None):
    data = [[Paragraph(str(c), CELLB if r == 0 else CELL) for c in row] for r, row in enumerate(rows)]
    n = len(rows[0]); widths = widths or [W / n] * n
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, BLK), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t

def img(path, w=W, cap=None):
    from PIL import Image as PI
    iw, ih = PI.open(path).size
    out = [Image(path, width=w, height=w * ih / iw)]
    if cap: out.append(P(cap, CAP))
    return KeepTogether(out)

def img_pair(p1, p2, c1=None, c2=None):
    from PIL import Image as PI
    w = W / 2 - 4
    def one(p, c):
        iw, ih = PI.open(p).size
        return [Image(p, width=w, height=w * ih / iw), Paragraph(c or "", CAP)]
    t = Table([[one(p1, c1), one(p2, c2)]], colWidths=[W / 2, W / 2])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    return t

lb = pd.read_csv(os.path.join(HERE, "leaderboard.csv"))
tr = pd.read_csv(os.path.join(HERE, "..", "data", "processed", "cleaned_train.csv.gz"), usecols=["TARGET"])
va = pd.read_csv(os.path.join(HERE, "..", "data", "processed", "cleaned_val.csv.gz"), usecols=["TARGET"])
te = pd.read_csv(os.path.join(HERE, "..", "data", "processed", "cleaned_test.csv.gz"), usecols=["TARGET"])
split_rows = [["Part", "Rows", "Defaults", "Default rate"]] + [[n, f"{len(d):,}", f"{int(d.TARGET.sum()):,}", f"{d.TARGET.mean():.2%}"] for n, d in [("Train (70%)", tr), ("Validation (15%)", va), ("Test (15%)", te)]]

C = lambda t: ParagraphStyle("c", fontName=FB if t else F, fontSize=18 if t == 2 else 15, leading=26, alignment=1, textColor=BLK)
st = []
# ---- cover: partner names, project name, course name only
st += [Spacer(1, 6.5 * cm),
       Paragraph(M1, ParagraphStyle("n1", fontName=F, fontSize=16, leading=24, alignment=1, textColor=BLK)),
       Paragraph(M2, ParagraphStyle("n2", fontName=F, fontSize=16, leading=24, alignment=1, textColor=BLK)), Spacer(1, 1.8 * cm),
       Paragraph("Home Credit Default Risk", ParagraphStyle("pt", fontName=FB, fontSize=26, leading=32, alignment=1, textColor=BLK)), Spacer(1, 1.2 * cm),
       Paragraph("Data Science", ParagraphStyle("cn", fontName=F, fontSize=16, leading=22, alignment=1, textColor=BLK)), PageBreak()]

# ---- work distribution
who = {"p1a": M1.split(" (")[0], "p1b": M2.split(" (")[0]}
wd = [["Part", "Done by"],
      ["Phase 1a: data loading, missing values", M1.split(" (")[0]], ["Phase 1b: anomalies, outliers, data split", M2.split(" (")[0]],
      ["Phase 2: EDA and tests", M1.split(" (")[0]], ["Phase 3: features, pipeline, imbalance", M2.split(" (")[0]],
      ["Phase 4: models", M1.split(" (")[0]], ["Phase 5: evaluation and explainability", M2.split(" (")[0]],
      ["Phase 6: GitHub, README, report", "Both"]]
st += [P("Work Distribution", H1), table(wd, [W * .65, W * .35]), PageBreak()]

# ---- summary
st += [P("Summary", H1)] + bullets([
    "We predict which Home Credit applicants will struggle to repay (TARGET = 1).",
    "Only 8.07% of applicants default, so we do not use accuracy as the main metric.",
    "We split the data first, then fit every cleaning step on the training part only.",
    "Best model: L1 logistic regression, test ROC-AUC 0.752. Logistic models and Random Forest are about tied.",
    "Strongest risk signals: external credit scores, age, years employed, education."]) + [Spacer(1, 6)]

# ---- PHASE 1
st += [P("Phase 1: Data Cleaning", H1), P("Data received", H2),
       table([["File", "Expected", "Received"], ["application_train.csv", "307,511 x 122", "307,511 x 122"], ["application_test.csv", "48,744 x 121", "48,744 x 121"]], [W * .4, W * .3, W * .3]),
       P("Problems found and fixed", H2),
       table([["Problem", "What we found", "Fix"],
              ["DAYS_EMPLOYED = 365243", "55,374 rows (18%); default rate 5.4% vs 8.7%", "Flag column, then set to NaN"],
              ["Negative day counts", "All DAYS_ columns", "Converted to positive years"],
              ["XNA / Unknown labels", "Gender, family status, organization", "Set to NaN"],
              ["Missing values", "71 of 123 columns", "See below"],
              ["Huge incomes", "Max 117,000,000; median 148,500", "Winsorize 1-99%, then log"]], [W * .27, W * .43, W * .30]),
       P("Missing values", H2)] + bullets([
    "Structural: OWN_CAR_AGE is empty when there is no car; years employed is empty for pensioners.",
    "MAR: occupation is missing mostly for pensioners and the unemployed.",
    "Housing columns are 50-70% missing and not random, so we keep a missing count.",
    "Drop columns above 60% missing (17 columns). Others: median plus a missing flag; categories get 'Missing'."]) + [
    img(fig_by("Distribution of per-column missing percentage"), W * .62, "Missing percentage per column (train)."),
    P("Train, validation and test split", H2),
    P("We split 70/15/15 with stratification before fitting anything.", B),
    table(split_rows, [W * .34, W * .22, W * .22, W * .22]), PageBreak()]

# ---- PHASE 2
st += [P("Phase 2: EDA and Statistical Tests", H1), P("Class imbalance", H2),
       P("Accuracy = &pi; x TPR + (1 - &pi;) x TNR, with &pi; = 0.08. Predicting 'repay' for everyone gives 91.9% accuracy and finds no defaulters, so accuracy is not valid here. We use ROC-AUC, precision, recall, F1, log-loss and Brier score.", B),
       img(fig_by("Class balance of TARGET"), W * .5, "TARGET classes (11.4 to 1)."),
       P("Main findings", H2)] + bullets([
    "Defaulters have lower external scores (EXT_SOURCE_3 median 0.38 vs 0.55).",
    "Defaulters are younger (39 vs 43 years) and have shorter jobs (3.4 vs 4.6 years).",
    "Lower secondary education defaults 11.0%; higher education 5.5%.",
    "Working clients default 9.5%; pensioners 5.4%."]) + [
    img_pair(fig_by("Age (years)"), fig_by("EXT_SOURCE_3"), "Age by TARGET.", "EXT_SOURCE_3 by TARGET."),
    img_pair(fig_by("Default rate by NAME_EDUCATION_TYPE"), fig_by("Default rate by NAME_INCOME_TYPE"), "Default rate by education.", "Default rate by income type."),
    P("Statistical tests", H2),
    table([["Feature", "Test", "Effect size"], ["EXT_SOURCE_3", "Mann-Whitney", "0.680"], ["EXT_SOURCE_1", "Mann-Whitney", "0.665"], ["EXT_SOURCE_2", "Mann-Whitney", "0.653"],
           ["AGE_YEARS", "Mann-Whitney", "0.583"], ["OCCUPATION_TYPE", "Chi-square", "V = 0.079"], ["ORGANIZATION_TYPE", "Chi-square", "V = 0.074"]], [W * .4, W * .3, W * .3]),
    P("All p-values are near 0 because the data is large, so we compare effect sizes.", B),
    P("Correlation and multicollinearity", H2),
    img(fig_by("Top-10 positive and negative correlations"), W * .8, "Top correlations with TARGET."),
    img(fig_by("Correlation heatmap"), W * .72, "Correlation heatmap of the strongest features.")] + bullets([
    "Most negative: EXT_SOURCE_MEAN (-0.22), EXT_SOURCE_3 (-0.18).",
    "63 feature pairs have |r| above 0.9 (housing columns, OBS_30 and OBS_60).",
    "VIF: OBS_30/OBS_60 about 310, AMT_CREDIT and AMT_GOODS_PRICE about 39."]) + [PageBreak()]

# ---- PHASE 3
st += [P("Phase 3: Feature Engineering and Pipeline", H1), P("New features (13)", H2),
       table([["Feature", "Idea"],
              ["CREDIT_INCOME_RATIO", "Loan size compared with income"], ["ANNUITY_INCOME_RATIO", "Share of income going to the instalment"],
              ["CREDIT_TERM_MONTHS", "Credit divided by annuity (loan length)"], ["CREDIT_GOODS_RATIO", "Loan compared with goods price"],
              ["EMPLOYED_AGE_RATIO", "Years employed divided by age"], ["INCOME_PER_PERSON", "Income per family member"],
              ["CHILDREN_RATIO", "Children per family member"], ["EXT_SOURCE_MEAN / PROD", "Average and product of the 3 external scores"],
              ["DOCUMENT_COUNT", "Number of documents provided"], ["BUREAU_ENQUIRY_TOTAL", "Total credit bureau enquiries"],
              ["BUILDING_MISSING_COUNT", "Missing housing values per client"], ["INCOME_TO_OCC_MEDIAN", "Income compared with the occupation median (median from train only)"]], [W * .38, W * .62]),
       P("Pipeline", H2)] + bullets([
    "One scikit-learn ColumnTransformer, fitted on the training data only.",
    "Money columns: winsorize, log, median impute plus flag, RobustScaler.",
    "Other numbers: winsorize, median impute plus flag, RobustScaler.",
    "Low-cardinality categories (up to 10 levels): One-Hot Encoding.",
    "High-cardinality categories (ORGANIZATION_TYPE, OCCUPATION_TYPE): frequency encoding fitted on the training fold.",
    "Result: 117 features become 224 columns."]) + [
    P("Class imbalance", H2),
    P("We use class_weight = balanced (default clients weigh 11.4 times more). We did not use SMOTE because it would have to run inside every fold and is slow. The threshold is tuned on validation data later.", B), PageBreak()]

# ---- PHASE 4
st += [P("Phase 4: Models", H1), P("OLS (why it fails)", H2)] + bullets([
    "About 15% of predictions are below 0.",
    "Residual variance grows with the fitted value (Breusch-Pagan p near 0).",
    "Removing the 20 largest incomes flips the income coefficient."]) + [
    img_pair(fig_by("OLS 'probabilities'"), fig_by("Residual variance grows"), "OLS predictions leave 0 to 1.", "Residual variance vs fitted value."),
    P("Logistic regression", H2),
    table([["Model", "Best C", "Validation AUC", "Note"], ["Vanilla (C = 1e6)", "-", "0.7528", "Almost no penalty"],
           ["Ridge (L2)", "0.1", "0.7529", "Shrinks coefficients"], ["Lasso (L1)", "0.1", "0.7528", "Keeps 144 of 224, zeroes 80"]], [W * .27, W * .15, W * .25, W * .33]),
    P("Without a penalty, AMT_CREDIT, AMT_GOODS_PRICE and AMT_ANNUITY get large coefficients that point in different directions. A strong Ridge penalty shrinks all three toward zero.", B),
    img_pair(fig_by("Coefficient shrinkage"), fig_by("Sparsity of Lasso"), "Ridge shrinkage as C falls.", "Lasso keeps fewer features as C falls."),
    P("Trees", H2),
    P("Decision tree: depth 6 chosen (validation AUC 0.731); deeper trees overfit. Random Forest: 150 trees, depth 12, validation AUC 0.752.", B),
    img_pair(fig_by("Decision tree: bias"), fig_by("Random-forest impurity importance"), "Tree depth vs AUC.", "Random Forest importance."), PageBreak()]

# ---- PHASE 5
st += [P("Phase 5: Evaluation and Explainability", H1), P("Model comparison (held-out test)", H2)]
rows = [["Model", "CV AUC (mean +/- std)", "Test AUC", "P / R / F1 at 0.50", "Tuned threshold", "P / R / F1 tuned", "Log-loss", "Brier"]]
short = {"LogReg L1/Lasso": "L1 Lasso logistic (C=0.1, balanced)", "LogReg vanilla (C=1e6, no": "Vanilla logistic (no class weight)", "LogReg L2/Ridge": "L2 Ridge logistic (C=0.1, balanced)",
         "LogReg vanilla (C=1e6, class": "Vanilla logistic (balanced)", "Random Forest": "Random Forest (150 trees, depth 12)", "Decision Tree": "Decision Tree (depth 6)"}
def nm(x):
    for k, v in short.items():
        if x.startswith(k): return v
    return x
for _, r in lb.iterrows():
    rows.append([nm(r["Model Name"]), r["ROC-AUC 5-fold CV (mean ± std)"].replace("±", "+/-"), f"{r['ROC-AUC held-out test']:.4f}", r["P / R / F1 @ 0.50"], f"{r['tuned threshold']:.3f}", r["P / R / F1 @ tuned"], f"{r['Log-Loss']:.3f}", f"{r['Brier']:.3f}"])
st += [table(rows, [W * .22, W * .15, W * .08, W * .15, W * .09, W * .15, W * .08, W * .08])] + [Spacer(1, 4)] + bullets([
    "Logistic models and Random Forest are tied (differences are smaller than the CV spread).",
    "We pick Lasso because it is simple and easy to explain.",
    "Balanced models catch more defaulters but give worse probabilities (log-loss 0.59 vs 0.25)."]) + [
    img(fig_by("Combined ROC curves"), W * .85, "ROC curves on the test set."),
    img(fig_by("Combined precision"), W * .85, "Precision-recall curves on the test set."),
    P("Threshold", H2),
    table([["Choice", "Threshold", "Defaulters caught", "Precision"], ["Default", "0.50", "68.1%", "16.1%"], ["Best F1 (validation)", "0.665", "41.2%", "23.7%"], ["Lowest cost (miss costs 5x)", "0.700", "35.1%", "25.9%"]], [W * .38, W * .18, W * .26, W * .18]),
    P("Odds ratios (Lasso model)", H2),
    img(fig_by("Odds ratios"), W * .8, "Odds ratios (OR - 1). Right = riskier."),
    table([["Raises risk", "OR", "Lowers risk", "OR"], ["AMT_GOODS_PRICE", "2.09", "EXT_SOURCE_1", "0.36"], ["FLAG_DOCUMENT_3", "1.51", "Academic degree", "0.54"],
           ["CREDIT_GOODS_RATIO", "1.49", "AMT_ANNUITY", "0.56"], ["Lower secondary education", "1.29", "EXT_SOURCE_3", "0.60"]], [W * .34, W * .12, W * .42, W * .12]),
    P("One unit is one IQR of the scaled feature. Example: a better EXT_SOURCE_1 cuts the odds of default by about 64%.", B),
    P("Error analysis", H2),
    img_pair(fig_by("Confusion matrix"), fig_by("Default rate per model-risk decile"), "Confusion matrix at threshold 0.67.", "Default rate by score decile.")] + bullets([
    "The riskiest 10% of scores default at 27.1% (3.4 times the average).",
    "Missed defaulters look like good clients (EXT_SOURCE_MEAN 0.48 vs 0.27 for caught ones).",
    "Recall by income type: working 48%, pensioners 20%."]) + [PageBreak()]

# ---- PHASE 6
st += [P("Phase 6: Documentation", H1), P("GitHub repository", H2),
       table([["File or folder", "Content"], ["README.md", "Setup, dataset download, leaderboard"], ["requirements.txt", "Pinned library versions"], [".gitignore", "Contains data/"],
              ["notebooks/", "End-to-end notebook"], ["src/", "Reusable cleaning and pipeline code"], ["reports/", "Leaderboard, predictions, this report"], ["slides/", "Viva slides"]], [W * .35, W * .65]),
       P("Conclusions", H2)] + bullets([
    "Data problems were fixed without leakage.",
    "Accuracy is misleading at 8% defaults; we used AUC and related metrics.",
    "OLS fails for a binary target; Ridge and Lasso make logistic regression stable.",
    "Performance is near 0.75 AUC with this single table; other Home Credit tables could improve it."])

doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                        title="Home Credit Default Risk", author="")
doc.build(st)
print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")
