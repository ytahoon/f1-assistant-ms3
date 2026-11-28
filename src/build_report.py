"""Build the analytical PDF from the freshly executed notebook and its result files."""
from pathlib import Path
import base64
import hashlib
import json
import math
from xml.sax.saxutils import escape

import nbformat
import numpy as np
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether, Image,
)

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
DEST = ROOT / "ACL_MS1_Enhanced_Report.pdf"
NB = ROOT / "Notebook0_Enhanced_Recovered.ipynb"
SUMMARY = json.loads((R / "analysis_summary.json").read_text())
VERIFY = json.loads((R / "execution_verification.json").read_text())
SELECT = SUMMARY["selection"]
MANIFEST = json.loads((R / "figure_manifest.json").read_text())
nb = nbformat.read(NB, as_version=4)
assert VERIFY["all_cells_passed"] and VERIFY["code_cells_passed"] == 182
assert not [o for c in nb.cells for o in c.get("outputs", []) if o.get("output_type") == "error"]

font_dir = Path("/usr/share/fonts/truetype/dejavu")
if (font_dir / "DejaVuSans.ttf").exists():
    for name, filename in [("Body", "DejaVuSans.ttf"), ("BodyBold", "DejaVuSans-Bold.ttf"),
                           ("BodyItalic", "DejaVuSans-Oblique.ttf")]:
        font_path = font_dir / filename
        if not font_path.exists():
            font_path = font_dir / "DejaVuSans.ttf"
        pdfmetrics.registerFont(TTFont(name, str(font_path)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyBold", italic="BodyItalic", boldItalic="BodyBold")
else:
    pdfmetrics.registerFontFamily("Body", normal="Helvetica", bold="Helvetica-Bold", italic="Helvetica-Oblique")
    pdfmetrics.registerFontFamily("BodyBold", normal="Helvetica-Bold")
    pdfmetrics.registerFontFamily("BodyItalic", normal="Helvetica-Oblique")

NAVY = colors.HexColor("#18374C")
TEAL = colors.HexColor("#168C8C")
INK = colors.HexColor("#253642")
MUTED = colors.HexColor("#526674")
PALE = colors.HexColor("#EDF3F6")
GOLD = colors.HexColor("#D88E35")
PAGE_W, PAGE_H = A4
MARGIN = 43
WIDTH = PAGE_W - 2 * MARGIN

styles = {
    "title": ParagraphStyle("Title", fontName="BodyBold", fontSize=29, leading=35, textColor=NAVY, spaceAfter=17),
    "subtitle": ParagraphStyle("Subtitle", fontName="Body", fontSize=13, leading=19, textColor=MUTED, spaceAfter=14),
    "h1": ParagraphStyle("Section", fontName="BodyBold", fontSize=17, leading=23, textColor=NAVY, spaceAfter=14),
    "h2": ParagraphStyle("Subsection", fontName="BodyBold", fontSize=11.4, leading=16, textColor=TEAL, spaceBefore=8, spaceAfter=6, keepWithNext=True),
    "body": ParagraphStyle("BodyText", fontName="Body", fontSize=9.4, leading=13.8, textColor=INK, spaceAfter=8),
    "small": ParagraphStyle("Small", fontName="Body", fontSize=8.1, leading=11.7, textColor=MUTED, spaceAfter=6),
    "caption": ParagraphStyle("Caption", fontName="Body", fontSize=8.5, leading=12, textColor=INK, spaceAfter=6),
    "cell": ParagraphStyle("TableCell", fontName="Body", fontSize=8.0, leading=11, textColor=INK),
    "head": ParagraphStyle("TableHead", fontName="BodyBold", fontSize=8.0, leading=11, textColor=colors.white),
    "note": ParagraphStyle("Note", fontName="Body", fontSize=9, leading=13.5, textColor=NAVY),
}


def clean(value):
    return str(value).replace("\u2013", "-").replace("\u2014", " - ").replace("\u2011", "-").replace("\u2212", "-")


def plain(value):
    return escape(clean(value)).replace("\n", "<br/>")


def para(text, style="body"):
    return Paragraph(clean(text), styles[style])


def table(headers, rows, widths=None, font_size=None):
    cellstyle = styles["cell"]
    if font_size:
        cellstyle = ParagraphStyle("TableSmall", parent=cellstyle, fontSize=font_size, leading=font_size+3)
    content = [[Paragraph(plain(v), styles["head"]) for v in headers]]
    content += [[Paragraph(plain(v), cellstyle) for v in row] for row in rows]
    widths = widths or [WIDTH / len(headers)] * len(headers)
    result = Table(content, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, 0), .5, TEAL),
    ]))
    return result


def note(text):
    result = Table([[para(text, "note")]], colWidths=[WIDTH])
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE),
        ("BOX", (0, 0), (-1, -1), .6, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    return result


def csv(name):
    # Preserve intentional labels such as "None" (no removed group / no missing inputs).
    return pd.read_csv(R / (name + ".csv"), keep_default_na=False)


def fmt(value, digits=4):
    return f"{float(value):.{digits}f}"


def refs(*names):
    mapping = {f["name"]: i + 1 for i, f in enumerate(MANIFEST)}
    return "Figures " + ", ".join(str(mapping[n]) for n in names)


class ReportDoc(BaseDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name == "Section":
            title = flowable.getPlainText()
            key = "section_" + str(self.page) + "_" + str(len(title))
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(title, key, 0, False)


def page_decoration(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(TEAL)
    canvas.rect(MARGIN, PAGE_H - 38, WIDTH, 2, fill=1, stroke=0)
    canvas.setFillColor(MUTED)
    canvas.setFont("BodyBold", 7.5)
    canvas.drawString(MARGIN, PAGE_H - 28, "TEAM 112  |  FORMULA 1 PODIUM PREDICTION")
    canvas.setFont("Body", 7)
    canvas.drawString(MARGIN, 25, "ACL Milestone 1 | Supplied 1950-2024 dataset | Verified 2 November 2026")
    canvas.drawRightString(PAGE_W - MARGIN, 25, str(doc.page))
    canvas.restoreState()


story = []


def add(text, style="body"):
    story.append(para(text, style))


def section(title):
    if story:
        story.append(PageBreak())
    add(title, "h1")


# Cover.
story += [Spacer(1, 45), para("Formula 1<br/>Podium Prediction<br/>Companion", "title"),
          para("Milestone 1 - Analytical Report<br/>Team 112 | Supplied dataset only", "subtitle"), Spacer(1, 8)]
nn_test = next(row for row in SUMMARY["test_results"] if row["Model"] == SELECT["model"])
story.append(table(["Verified workflow", "Result"], [
    ["Fresh execution", f"{VERIFY['code_cells_passed']} code cells passed; {VERIFY['elapsed_seconds']:.2f} seconds; no execution warnings"],
    ["Complete figure coverage", f"All {SUMMARY['figure_count']} notebook figures reproduced in the appendix"],
    ["Selected model", "Shallow neural network, hidden layers 32 and 16"],
    ["Selected representation", "9 numeric inputs + 8 missing-value flags = 17 prepared inputs"],
    ["Decision threshold", "0.43, selected using validation F1"],
    ["Later-period PR-AUC / F1", f"{nn_test['PR-AUC']:.4f} / {nn_test['F1']:.4f}"],
], [170, WIDTH-170]))
story += [Spacer(1, 18), note(
    "<b>Milestone dataset and protocol.</b> All analyses use only the 14 supplied 1950-2024 CSVs. "
    "Training fits preprocessing and weights; validation selects inputs, configurations and thresholds; "
    "2022-2024 test results are reported with those choices fixed. All 182 analysis/model code cells "
    "are unchanged from the uploaded enhanced notebook."), Spacer(1, 16)]
add("The report follows the executed notebook: audits and cleaning; three relational-data questions; pre-race features; "
    "chronological evaluation; model and preprocessing experiments; explainability; and inference. All results below "
    "come from the new execution, rather than from the earlier submission's saved tables.")
add("Associations and feature explanations describe data patterns or model reliance. They do not establish causal effects.", "small")

section("1. Prediction task, data and evaluation scope")
add("One row represents one driver entering one race, identified by <b>(raceId, driverId)</b>. "
    "The binary target is <b>positionOrder &lt;= 3</b>: podium versus no podium. Predicting exact finishing position is outside scope.")
add("Prediction occurs <b>after qualifying and before the race starts</b>. Current-race finishing order, points, status, laps, "
    "race timings, fastest laps and pit stops are excluded from inputs. Completed-race outcomes may be used to answer the "
    "three retrospective analytical questions and to construct strictly lagged history.")
add(f"The supplied dataset contains 14 linked tables. There are <b>{SUMMARY['raw_result_rows']:,}</b> detailed result entries "
    f"and <b>{SUMMARY['unique_driver_race_rows']:,}</b> unique historical driver-race pairs. Modeling uses 2003-2024: "
    f"<b>{SUMMARY['modeling_rows']:,}</b> appearances. Earlier races remain available for descriptive analysis and historical form.")
split = pd.DataFrame(SUMMARY["split_summary"]).set_index("split").reindex(["Training", "Validation", "Test"])
story.append(table(["Split", "Years", "Races", "Appearances"], [
    [name, f"{int(row.first_year)}-{int(row.last_year)}", str(int(row.races)), f"{int(row.driver_appearances):,}"]
    for name, row in split.iterrows()
], [94, 117, 95, WIDTH-306]))
story.append(Spacer(1, 10))
add("Whole races stay within one split. Training fits imputers, scalers, encoders and model weights. "
    "Validation selects preprocessing order, feature version, model configuration, neural checkpoint and decision threshold. "
    "The current code freezes its selections before calculating the final 2022-2024 metrics.")
add("<b>Rolling pre-race simulation:</b> an earlier completed race in a validation/test period may contribute to history for "
    "a later race. This is permitted past information at that later cutoff; it never refits preprocessing or model weights. "
    "The setup is not a one-time forecast of every future race using only information available at the end of 2021.")
add(refs("features_173", "features_chronological_split", "features_missingness_and_class_balance") + " support the coverage, chronological periods and class balance.", "small")

section("2. Data cleaning and auditing")
add("All cleaning uses DataFrame copies. SHA-256 checks compare all 14 raw CSVs before and after the run; the source bytes "
    "remain unchanged. Each table has non-null unique primary-key checks and checks that its foreign-key values exist in referenced tables. "
    "The final audit reports zero missing/repeated primary keys, invalid references and remaining literal missing-value sentinels.")
cl = csv("cleaning_summary")
story.append(table(["Table", "Rows retained", "Columns: before to after"], [
    [row["File"], f"{int(row['Rows after']):,}", f"{int(row['Columns before'])} to {int(row['Columns after'])}"]
    for _, row in cl.iterrows()
], [190, 124, WIDTH-314]))
story.append(Spacer(1, 8))
add("Literal \\N values become missing. Dates become datetime values, clock times become time objects and durations become numeric seconds. "
    "Elapsed race time is kept separate from text beginning with '+' that denotes a gap. Two supported missing positions are recovered only when "
    "numeric positionText agrees with positionOrder; 258 fastest-lap rank zeros become missing.")
add("Grid zero is unavailable/nonstandard in analysis; it is not treated as the best starting position. Missing qualifying sessions and race timings "
    "are preserved rather than invented. Before/after missingness compares shared columns, so deleting a sparse unused column is not called imputation.")
add("<b>Historical repeats:</b> 85 repeated driver-race pairs produce 91 excess entries. Keep the complete entry with smallest positionOrder; ties "
    "prefer the smallest positive grid, then resultId. Grid and constructor remain attached to that entry. This resolves 16 historical constructor "
    "conflicts by one reproducible rule; it is a convention, not a claim to reconstruct every shared-drive event. Repeated pairs lie outside the modeling window.")
add(f"<b>Flagged measurements:</b> retain {SUMMARY['flagged_laps']} questionable lap records and {SUMMARY['flagged_timing']} timing records without "
    "unsupported corrections. Their review flags remain visible. These current-race measurements are excluded from predictors; retention does not establish accuracy.")
add("Figures 1-9 contain the cleaning EDA and before/after visual comparisons.", "small")

section("3. Question 1 - Front-row conversion and eras")
add("<b>Question:</b> which circuits most often convert a front-row start into a podium, and do circuit rankings change across the 2014 boundary?")
add("Join the coherent driver-race result to races, circuits and status. Use recorded <b>grid 1 or 2</b>, not qualifying position. "
    "A zero-lap withdrawal/non-qualifier identifiable from status or positionText is excluded; zero laps alone is insufficient. "
    "The grain is one estimated driver-race start. Missing/nonpositive grid positions cannot enter a grid-based comparison.")
qa = csv("q1_start_audit")
story.append(table(["Start definition audit", "Count"], qa.astype(str).values.tolist(), [WIDTH-95, 95]))
add("Qualifying position and recorded grid differ in <b>2,422 of 10,407</b> matched positive-grid appearances. Penalties and other changes "
    "make this a material distinction. Conversion is podium finishes divided by front-row starts, with denominators shown.")
overall = csv("q1_overall")
story.append(table(["Highest observed overall conversion", "Podiums / starts", "Rate"], [
    [row.circuit_name, f"{int(row.podiums)} / {int(row.starts)}", f"{row.rate_pct:.2f}%"]
    for row in overall.head(7).itertuples()
], [WIDTH-145, 90, 55]))
add("These perfect rates come from small samples and should not be interpreted as reliable guarantees.")
ranks = csv("q1_ranking_comparison")
shown = ranks.loc[ranks.circuit_name.isin(["Circuit de Monaco", "Suzuka Circuit", "Yas Marina Circuit", "Circuit of the Americas"])]
story.append(table(["Common circuit", "Rank: before / after", "Rate: before / after", "Starts: before / after"], [
    [r["circuit_name"], f"{int(r['Before 2014 rank'])} / {int(r['2014–2024 rank'])}",
     f"{r['Before 2014 rate (%)']:.2f}% / {r['2014–2024 rate (%)']:.2f}%",
     f"{int(r['Before 2014 starts'])} / {int(r['2014–2024 starts'])}"] for _, r in shown.iterrows()
], [153, 98, 139, WIDTH-390]))
story.append(Spacer(1, 6))
add("<b>Answer:</b> rankings change on the same set of circuits: Monaco moves from 23rd to 1st and Suzuka from 3rd to 2nd. "
    "Monaco has the highest recent conversion among common circuits with at least 10 starts in both periods. This comparison "
    "describes era association; it does not identify a causal effect of hybrid rules. Excluding repeated historical pairs changes "
    "some earlier estimates, including Bremgarten from 70.00% to 87.50%; modern estimates are unchanged.")
add(refs("q1_qualifying_vs_grid", "02_q1_overall", "02_q1_era_comparison") + "; complete ranking and duplicate-sensitivity CSVs accompany the notebook.", "small")

section("4. Question 2 - Home-country advantage")
add("<b>Question:</b> do drivers reach the podium more often in their home country after controlling for starting position?")
add("Join results to races/circuits and driver nationalities. Standardize country labels and explicitly map nationalities, including "
    "dual-nationality cases, East German and Rhodesian. A dual-nationality appearance can count as home in either mapped country, "
    "without duplicating the row. Exclude identifiable nonstarts and unavailable grids.")
add("Compute Home/Away podium rates within each exact grid position. Restrict to grids with both groups, then use the same "
    "pooled appearance weights for both. Thus a difference cannot arise merely because one group has more front-row appearances. "
    "This adjusts grid, not driver ability, team strength or season.")
story.append(table(["Adjusted comparison", "Podium rate"], [
    ["Home", f"{SUMMARY['q2_home_rate']:.3f}%"], ["Away", f"{SUMMARY['q2_away_rate']:.3f}%"],
    ["Home minus Away", f"{SUMMARY['q2_difference']:+.3f} percentage points"],
    ["Common-support appearances", f"{SUMMARY['q2_appearances']:,}"],
    ["95% race-bootstrap interval", f"[{SUMMARY['q2_interval'][0]:+.3f}, {SUMMARY['q2_interval'][1]:+.3f}] percentage points"],
], [260, WIDTH-260]))
story.append(Spacer(1, 10))
add("<b>Answer:</b> this adjusted descriptive analysis does not show a clear overall home podium advantage. The observed "
    "difference is small and negative, and its interval spans zero. It is not evidence that racing at home causes better or worse performance.")
add("Uncertainty uses 300 bootstrap resamples of entire races, because entries in one race are related. Within resamples, grid rates "
    "are recalculated using the original pooled weights where both groups remain represented. Sparse strata, mapping conventions "
    "and changes in the population limit interpretation.")
sens = csv("q2_sensitivity")
story.append(table(["Sensitivity analysis", "Home", "Away", "Difference (pp)", "Appearances"], [
    [r.analysis, f"{r.Home_pct:.3f}%", f"{r.Away_pct:.3f}%", f"{r.difference_pp:+.3f}", f"{int(r.appearances):,}"]
    for r in sens.itertuples()
], [220, 68, 68, 80, WIDTH-436]))
story.append(Spacer(1, 8))
add("The Indianapolis sensitivity removes only the 1950-1960 Indianapolis 500 entries, preserving later F1 races at that circuit. "
    "The additional single-entry analysis checks whether shared-drive conventions determine the conclusion.")
add(refs("02_q2_grid_control", "q2_adjusted_difference_uncertainty") + " show within-grid rates and uncertainty.", "small")

section("5. Question 3 - Mechanical-retirement rates")
add("<b>Question:</b> which constructors have the highest mechanical-retirement rate in 2014-2021 versus 2022-2024?")
add("Join coherent results to race years, constructor names and status descriptions. Count estimated <b>car starts</b>, not races: "
    "two starting cars contribute two starts. Identifiable nonstarts are removed. A constructor ID is kept separate across renames.")
add("The numerator contains explicitly identified component-failure labels such as Engine, Gearbox, Hydraulics, Brakes and Power Unit. "
    "Accident, driver and regulation outcomes are excluded. Finished and '+n Laps' statuses indicate finishing, not mechanical retirement. "
    "Ambiguous component and unspecified causes remain separate; all status labels have a saved classification policy.")
q3 = csv("q3_constructor_rates")
top_rows = []
for period in sorted(q3.period.unique()):
    for r in q3.loc[q3.period.eq(period)].sort_values(["rate_pct", "starts"], ascending=False).head(4).itertuples():
        top_rows.append([period, r.constructor_name, f"{int(r.mechanical)} / {int(r.starts)}", f"{r.rate_pct:.2f}%"])
story.append(table(["Period", "Constructor", "Failures / starts", "Rate"], top_rows, [98, 173, 120, WIDTH-391]))
story.append(Spacer(1, 8))
add("<b>Conservative-policy answer:</b> Lotus F1 leads 2014-2021 at <b>13/75 = 17.33%</b>; Alfa Romeo leads 2022-2024 at "
    "<b>10/88 = 11.36%</b>. These are identified-status estimates, not externally verified underlying failure rates.")
policies = pd.DataFrame(SUMMARY["q3_policies"])
story.append(table(["Period", "Classification policy", "Highest constructor", "Rate"], [
    [r.period, r.policy, r.highest_constructor, f"{r.rate_pct:.2f}%"] for r in policies.itertuples()
], [95, 184, 154, WIDTH-433]))
story.append(Spacer(1, 8))
uncertain = q3.groupby("period").uncertain.sum()
add("<b>The sensitivity is part of the answer.</b> Adding Suspension changes the earlier leader to Caterham at 21.21%. "
    "The expanded component policy raises Alfa Romeo to 12.50% in the later period. There are "
    + "; ".join(f"{int(v)} unclear outcomes in {p}" for p, v in uncertain.items())
    + ". These remain in the denominator but not in the main failure count. Some zero-lap failures cannot be separated from first-lap "
      "retirements, and component damage can follow a crash; the supplied labels cannot resolve every case.")
add(refs("02_q3_constructor_rates", "q3_classification_sensitivity") + " visualize the rates and policy sensitivity.", "small")

section("6. Final features and pre-race validity")
add("Training-only coverage, plots, correlations and experiments support the candidate features. Modeling starts in 2003, "
    "where qualifying availability is consistently high. The selected version removes constructor identity and retains the "
    "original nine numeric features. Eight flags indicate numeric features that had missing training values; past_races_used "
    "has no missing training values and no flag. Final input width is 17.")
features = [
    ["grid_for_analysis", "Positive recorded starting grid", "Known before the race; zero is unavailable"],
    ["qualifying_position", "Final qualifying rank", "Qualifying has completed"],
    ["recent_podium_rate", "Podium percentage in up to 5 earlier driver appearances", "Current outcome shifted out before rolling"],
    ["recent_avg_finish", "Mean positionOrder over those earlier appearances", "Uses only earlier completed races"],
    ["past_races_used", "Number of earlier appearances used, capped at 5", "Measures historical support"],
    ["driver_points_before_race", "Driver championship points", "After the previous race in this season"],
    ["driver_standing_before_race", "Driver championship rank", "After the previous race in this season"],
    ["constructor_points_before_race", "Constructor championship points", "After the previous race in this season"],
    ["constructor_standing_before_race", "Constructor championship rank", "After the previous race in this season"],
]
story.append(table(["Numeric feature", "Meaning", "Cutoff justification"], features, [180, 164, WIDTH-344], font_size=7.7))
story.append(Spacer(1, 8))
add("Feature evidence shows better grid/qualifying ranks and stronger recent form or standings associated with more podiums in training. "
    "Correlated inputs can substitute for one another; association alone does not prove marginal predictive value. Group ablation tests this later.")
add("<b>Candidate additions:</b> constructor form first aggregates its cars to one constructor-race row, then shifts and rolls over "
    "five earlier races. Relative Q1 pace is the percentage above the fastest recorded Q1 time in that same completed qualifying session. "
    "Both have training evidence, but neither is assumed useful until compared empirically. The selected final model uses neither addition.")
add(refs("features_173", "features_181", "features_185", "features_188", "features_191", "features_candidate_evidence", "features_correlations") + " provide the feature evidence.", "small")

section("7. Leakage safeguards and preprocessing")
add("<b>History:</b> sort appearances chronologically; shift each driver's outcome by one before rolling over five appearances. "
    "For constructor form, combine its cars within each race before shifting. This prevents the current teammate's result from entering "
    "a pre-race feature. Form can cross seasons; championship standings reset at each season boundary.")
add("<b>Standings:</b> match to the immediately previous recorded race of the same season. Season-opening points are zero; "
    "unknown ranks and other unavailable values remain missing until training-only imputation. Source dates are asserted earlier than prediction dates.")
add("<b>Controlled leakage checks:</b> change every driver's current-race outcome, including teammates, and recompute history; "
    "that race's history must remain unchanged. Change all future outcomes and verify that earlier/current history remains unchanged. "
    "Both checks pass. These tests support the implemented historical features; they are not a blanket proof that any future feature is safe.")
add("<b>Selected preprocessing:</b> fill numeric gaps using training medians, then standardize using means and standard deviations "
    "from the filled training values. Missing indicators are constructed separately and stay binary. The same fitted ColumnTransformer "
    "and model pipeline are used for validation, test and inference. Constructor one-hot encoding belongs to the compared full baseline "
    "but is absent from the chosen final representation.")
imputation = csv("imputation_comparison")
col0 = imputation.columns[0]
story.append(table(["Numeric feature", "Training gaps", "Gaps after filling"], [
    [r[col0], str(int(r["Missing before"])), str(int(r["Missing after"]))] for _, r in imputation.iterrows()
], [WIDTH-180, 90, 90], font_size=7.8))
story.append(Spacer(1, 8))
add("Filling may add a concentration at the median. Standardization changes centers, scales and units; it does not recover true missing "
    "values, remove data drift or guarantee normally distributed inputs. No preprocessing parameter is fitted to validation/test rows.")
add(refs("features_missingness_and_class_balance", "features_before_after_preprocessing") + " show missingness and changes in range/distribution.", "small")

section("8. Statistical baseline and shallow neural network")
add("All model families are compared on the same appearances and prepared columns within each feature version. Logistic regression "
    "is the simplest statistical baseline. More complex models must justify their extra flexibility using validation evidence.")
story.append(table(["Family", "How it predicts", "Configuration and limitations"], [
    ["Logistic regression", "Weighted additive inputs followed by a sigmoid probability", "C=0.1, 1 or 10; max_iter=1000. Simple and interpretable, but can miss nonlinear interactions."],
    ["Random forest", "Averages probabilities from decision trees", "300 trees; depth/leaf settings (8,5), (5,10), (unrestricted,3). Learns interactions, but can overfit and drift across seasons."],
    ["Shallow neural network", "One or two ReLU hidden layers; Adam updates weights; binary probability output", "Hidden widths (32,16) or (16), alpha=0.01, batch=128, learning rate=0.001. Needs scaling and careful validation; less directly interpretable."],
], [100, 173, WIDTH-273]))
story.append(Spacer(1, 8))
add("The network uses scikit-learn MLPClassifier, a standard shallow-network implementation. Each partial_fit adds one epoch. "
    "Validation PR-AUC chooses the checkpoint, with up to 200 epochs and patience 20; the best checkpoint is restored. "
    "The original two-layer configuration selects epoch 31. Feature and ablation copies use fixed epoch budgets for controlled comparisons.")
attempts = csv("model_attempts_validation")
story.append(table(["Visible configuration", "Val PR-AUC", "Val F1", "Threshold", "Best epoch"], [
    [r["Attempt"], fmt(r["PR-AUC"]), fmt(r["F1"]), f"{r['Threshold']:.2f}", str(int(r["Best epoch"]))]
    for _, r in attempts.iterrows()
], [190, 83, 73, 77, WIDTH-423]))
story.append(Spacer(1, 8))
add("<b>Selection metrics:</b> trapezoidal PR-AUC is primary because podiums are relatively uncommon. F1 is secondary, balancing "
    "precision and recall at a chosen threshold. ROC-AUC measures ranking across classes; precision and recall expose the error tradeoff. "
    "Average precision and log loss are supplementary. Average precision is not treated as identical to trapezoidal PR-AUC.")
add("Thresholds are searched from 0.05 to 0.95 using validation F1; ties favor a value nearer 0.50. "
    "Test results are not used in this search. " + refs("models_eight_attempts", "models_neural_learning_curves") + " show the attempts and learning curves.", "small")

section("9. Controlled preprocessing and feature experiments")
add("<b>Preprocessing order:</b> hold the original full inputs, two-layer neural configuration, seed, epoch budget and threshold fixed. "
    "Compare filling before scaling with scaling observed values before filling. Both learn their settings from training only.")
order = csv("preprocessing_results")
story.append(table(["Order", "Training numeric SD", "Val PR-AUC", "Val F1"], [
    [r["Order"], f"{r['Training numeric SD']:.3f}", fmt(r["PR-AUC"]), fmt(r["F1"])] for _, r in order.iterrows()
], [190, 123, 96, WIDTH-409]))
story.append(Spacer(1, 8))
add("Fill then scale wins the primary PR-AUC comparison, even though scale then fill has slightly higher F1. The average numeric "
    "training standard deviation changes because the scaler is fitted with versus without the imputed median observations. "
    "These are two separately reported preprocessing-order results, not a claim of universally superior imputation.")
add("<b>Feature trials:</b> compare five planned versions across all eight configurations, producing 40 validation results. "
    "Within each neural configuration the epoch budget remains fixed. The chart reports the best configuration per family/version; "
    "the original full/reduced comparison is also explicitly preserved.")
confirmation = csv("feature_confirmation")
best = confirmation.sort_values(["PR-AUC", "F1", "Inputs"], ascending=[False, False, True]).drop_duplicates("Feature set")
story.append(table(["Planned feature version", "Best family / configuration", "Inputs", "Val PR-AUC"], [
    [r["Feature set"], r["Model"] + " / " + r["Attempt"], str(int(r["Inputs"])), fmt(r["PR-AUC"])] for _, r in best.iterrows()
], [177, 187, 54, WIDTH-418]))
story.append(Spacer(1, 8))
add("The <b>original reduced set</b> remains the winning planned version. Candidate constructor form and relative Q1 pace have "
    "plausible training associations, but their tested additions do not beat its best validation PR-AUC. This is evidence against "
    "automatically retaining every additional feature. Removal of constructor identity improved the reference neural configuration "
    "from approximately 0.7461 to 0.7638.")
add("The repeated validation comparisons can themselves overfit the validation period. The search is limited and reported; "
    "it does not establish that the chosen setup is optimal across seasons, seeds or an unexamined future dataset.")
add(refs("experiments_baseline_ablation", "experiments_preprocessing_order", "experiments_feature_confirmation") + " show the controlled comparisons.", "small")

section("10. Final feature-group ablation and frozen choices")
add("Ablation retrains after removing one complete group, including its missingness indicators and any encoded category columns. "
    "Keep the reference configuration, seed, epoch budget and threshold fixed. Positive PR-AUC drop means removing a group hurts; "
    "a negative drop means removal helps. It measures contribution conditional on the other retained inputs.")
baseline_ablation = csv("baseline_group_ablation")
story.append(table(["Baseline group removed", "Prepared inputs", "Val PR-AUC", "PR-AUC drop"], [
    [r["Removed group"], str(int(r["Inputs"])), fmt(r["PR-AUC"]), f"{r['PR-AUC drop']:+.4f}"]
    for _, r in baseline_ablation.iterrows()
], [210, 95, 100, WIDTH-405]))
story.append(Spacer(1, 10))
add("The selected 17-input setup receives a second ablation check using its own final neural network. It excludes constructor "
    "identity and the candidate groups, so only retained groups are removed below.")
ablation = csv("final_group_ablation")
story.append(table(["Selected-model group removed", "Val PR-AUC", "PR-AUC drop", "Val F1"], [
    [r["Removed group"], fmt(r["PR-AUC"]), f"{r['PR-AUC drop']:+.4f}", fmt(r["F1"])] for _, r in ablation.iterrows()
], [220, 95, 98, WIDTH-413]))
story.append(Spacer(1, 8))
largest = ablation.loc[ablation["Removed group"].ne("None")].sort_values("PR-AUC drop", ascending=False).iloc[0]
add(f"In the selected representation, removing <b>{plain(largest['Removed group'])}</b> has the largest measured PR-AUC drop "
    f"({largest['PR-AUC drop']:.4f}). Recent driver form has a much smaller marginal contribution because other inputs share information. "
    "This is not a causal ranking, and the neural-network perturbation also changes the retrained input representation.")
add("The selected version, configurations, preprocessing order and thresholds are serialized in frozen_selection.json before "
    "the final evaluation. Its hash is unchanged afterward. This verifies the implemented selection order. Development-history limitations are stated in Section 14.")

section("11. Model comparison across all three splits")
add("Every final model uses the same 17 prepared inputs and matching rows. Thresholds are fixed using validation F1: "
    "neural network 0.43, random forest 0.48, logistic regression 0.40. The following values are recalculated in the fresh run.")
scores = csv("complete_modeling_report")
family_names = {"Neural network": "Neural", "Random forest": "Forest", "Logistic regression": "Logistic"}
rows = []
for family in ["Logistic regression", "Random forest", "Neural network"]:
    for split_name in ["Training", "Validation", "Test"]:
        row = scores.loc[scores.Model.eq(family) & scores.Dataset.eq(split_name)].iloc[0]
        rows.append([family_names[family], split_name] + [fmt(row[k]) for k in ["ROC-AUC", "PR-AUC", "F1", "Precision", "Recall"]])
story.append(table(["Model", "Split", "ROC-AUC", "PR-AUC", "F1", "Precision", "Recall"], rows,
                   [69, 82, 72, 72, 68, 74, WIDTH-437]))
story.append(Spacer(1, 8))
selected_val = scores.loc[scores.Model.eq("Neural network") & scores.Dataset.eq("Validation")].iloc[0]
add(f"<b>Decision:</b> retain the validation-selected neural network (validation PR-AUC <b>{selected_val['PR-AUC']:.4f}</b>). "
    f"Its later-period PR-AUC is <b>{nn_test['PR-AUC']:.4f}</b> and F1 is <b>{nn_test['F1']:.4f}</b>. "
    "The random forest has slightly higher test PR-AUC, which does not trigger reselection. The lower neural test PR-AUC "
    "than validation shows incomplete transfer to these later seasons; it does not identify a single cause.")
pred = csv("selected_test_predictions")
actual = pred.podium.to_numpy().astype(bool)
positive = pred.probability.to_numpy() >= SELECT["thresholds"]["Neural network"]
tn, fp = int((~actual & ~positive).sum()), int((~actual & positive).sum())
fn, tp = int((actual & ~positive).sum()), int((actual & positive).sum())
story.append(table(["Actual / predicted", "No podium", "Podium"], [["Actual no podium", tn, fp], ["Actual podium", fn, tp]],
                   [220, 140, WIDTH-360]))
story.append(Spacer(1, 8))
add(f"At threshold 0.43, the network identifies <b>{tp}</b> of <b>{tp+fn}</b> podiums, misses {fn}, and makes {fp} false podium "
    f"predictions. Precision = {tp}/({tp}+{fp}) = {tp/(tp+fp):.4f}; recall = {tp}/({tp}+{fn}) = {tp/(tp+fn):.4f}. "
    "Binary predictions are per driver and need not produce exactly three positive labels per race.")
extra = scores.loc[scores.Dataset.eq("Test")]
story.append(table(["Supplementary test metrics", "Average precision", "Log loss"], [
    [r["Model"], fmt(r["Average precision"]), fmt(r["Log loss"])] for _, r in extra.iterrows()
], [250, 135, WIDTH-385]))
story.append(Spacer(1, 6))
add(refs("evaluation_validation_test_curves", "evaluation_final_confusion_matrices", "evaluation_final_model_comparison", "evaluation_test_seasons") +
    ". Year-specific performance is a diagnostic and is not used for further tuning.", "small")

section("12. Global and local model explainability")
add("Explain the final selected neural network, rather than substituting an easier model. All explanations concern model behavior, "
    "not causal effects on race outcomes. Correlated features can share or substitute for importance.")
permutation = csv("permutation_summary")
story.append(table(["Raw input", "Mean validation PR-AUC decrease", "Repeat SD"], [
    [r["Feature"], fmt(r["PR-AUC decrease"]), fmt(r["Variation"])] for _, r in permutation.head(6).iterrows()
], [270, 149, WIDTH-419]))
story.append(Spacer(1, 8))
add("Permutation importance shuffles raw features through the fitted pipeline 10 times. Qualifying position, grid and recent podium "
    "rate lead the measured decreases. Shuffling can create unrealistic combinations, and the repeat SD is variability across shuffles, "
    "not a population confidence interval.")
add("Kernel SHAP uses 50 training background rows and 100 validation appearances, with 300 sampled coalitions and the probability "
    "output. The sample retains the original appearance, includes a complete high-probability example selected without its true label, "
    "and otherwise follows the fixed random sample. Feature contributions and the background baseline are checked to reconstruct "
    "the model probability within 1e-6. The beeswarm and original-input grouping provide global summaries.")
local = pd.DataFrame(SUMMARY["local_explanations"])
story.append(table(["Local appearance", "Race", "Model probability", "Actual outcome"], [
    [r["Driver"], f"{int(r['Year'])} {r['Race']}", f"{r['Model probability']:.4%}", "Podium" if r["Actual podium"] else "No podium"]
    for _, r in local.iterrows()
], [130, 208, 100, WIDTH-438]))
story.append(Spacer(1, 8))
high = local.iloc[0]
add(f"For Max Verstappen's 2021 Abu Dhabi appearance, the baseline probability is {high['SHAP baseline']:.4f} and "
    f"the final probability is {high['Model probability']:.4f}. Recent podium rate, qualifying and grid have the largest positive "
    "grouped contributions; the history-count contribution is negative. For Nikita Mazepin's Saudi Arabian appearance, qualifying, "
    "grid and recent podium rate pull the prediction downward. Local waterfall and force plots show the decomposition.")
add("An additive reconstruction check does not prove causal correctness, uniqueness, or freedom from SHAP approximation error. "
    "Encoded numeric values and missingness indicators can still be perturbed into artificial combinations; results depend on the background and correlated inputs.")
add(refs("xai_permutation_importance", "xai_shap_summary", "xai_shap_grouped", "xai_local_waterfall", "xai_original_appearance_force") + " provide the global and local evidence.", "small")

section("13. LIME fidelity and inference demonstrations")
add("LIME explains the same two appearances using numeric values in original units and categorical missingness flags. "
    "The wrapper restores raw gaps before calling the exact fitted pipeline, and equality checks verify the original predictions. "
    "Its local weights belong to a simpler surrogate and are not the neural network's weights or exact probability contributions.")
lime = pd.DataFrame(SUMMARY["lime_setup_comparison"])
short_example = {"High predicted probability": "Verstappen", "Original appearance": "Mazepin"}
story.append(table(["Appearance", "LIME setup", "Approximation", "Point error", "Local R2"], [
    [short_example[r["Example"]], r["Setup"].replace("Continuous local; width ", "Local width "),
     fmt(r["LIME approximation"]), fmt(r["Absolute approximation error"]), fmt(r["LIME R2"])] for _, r in lime.iterrows()
], [88, 171, 93, 83, WIDTH-435]))
story.append(Spacer(1, 8))
add("The lab-style surrogate fits the high-probability appearance poorly: neural probability about 0.8667 versus local approximation "
    "about 0.3843. Sampling continuously around the instance reduces its point error, but neighborhood R2 remains weak. "
    "A small point error is not the same as faithful behavior over the neighborhood. A linear surrogate may produce values outside 0-1. "
    "Retain every trial and use SHAP as the main local decomposition; LIME remains a qualified supplementary comparison.")
add(refs("xai_lime_high_probability", "xai_lime_original", "xai_lime_continuous_local") + " visualize the reported LIME setups.", "small")
add("Inference interface", "h2")
add("predict_podium accepts the nine engineered pre-race numeric inputs in their original units. It reuses the fitted pipeline, "
    "creates missingness flags consistently, returns probability/class/threshold/filled fields and never fits a new model. "
    "Unknown outcome fields, nonscalar values, infinite values and invalid history/rate ranges are rejected. Grid zero is treated as unavailable.")
inference = csv("inference_examples")
firstcol = inference.columns[0]
story.append(table(["Demonstration", "Probability", "Decision", "Unavailable inputs"], [
    [r[firstcol], f"{float(r['podium_probability']):.4%}", r["prediction"], r["filled_features"]] for _, r in inference.iterrows()
], [118, 85, 83, WIDTH-286]))
story.append(Spacer(1, 8))
add("The partial record omits qualifying position and recent average finish. Imputation permits a prediction; it does not recover "
    "their true values. Reloaded model-bundle predictions match the fitted model, missing-marker checks pass and outcome fields "
    "are rejected. These two demonstrations are interface checks, not an accuracy estimate. Live data is not fetched; callers must "
    "compute historical inputs strictly before the target race.")

section("14. Reproducibility and material limitations")
add(f"A new Python process and a fresh in-process IPython/Jupyter kernel executed every code cell in order: "
    f"<b>{VERIFY['code_cells_passed']} passed</b> in <b>{VERIFY['elapsed_seconds']:.2f} seconds</b>, with no execution errors or warnings. "
    "The executor uses no inherited notebook variables and avoids requiring a local TCP port. The interactive equivalent is Restart Kernel, then Run All.")
add("The tested environment uses Python " + VERIFY["python"] + ". Exact direct dependency versions are recorded in "
    "requirements-tested.txt and the complete installed environment in environment-freeze.txt. The project bundle includes the 14 original CSVs, "
    "source checksums, executed notebook, fitted model, result tables, figure files, execution evidence and rebuild scripts.")
story.append(table(["Package", "Tested version"], [[name, value] for name, value in SUMMARY["versions"].items()], [280, WIDTH-280]))
story.append(Spacer(1, 8))
limitations = [
    ("Development history", "Earlier notebook versions also reported 2022-2024 scores. This implementation excludes these rows from fitting and selection. Reproducing fixed results is not test-guided tuning; any prior test-influenced choices would compromise independence. The code cannot establish all earlier decisions, and a newly first-view holdout is not claimed."),
    ("Repeated validation use", "Eight configurations and five feature versions reuse the same validation period. Selected performance can be optimistic for other periods or seeds."),
    ("Historical coverage and identity", "Qualifying availability and formats change. Shared-drive conventions and constructor renames affect historical summaries and form."),
    ("Estimated starts and failure labels", "Zero-lap failures, crash damage and ambiguous statuses prevent a fully verified mechanical-retirement census."),
    ("Missing or disputed measurements", "Imputation uses training patterns, not historical truth. Flagged timing/lap measurements remain unresolved and are excluded from predictors."),
    ("Race incidents and changing seasons", "Unobserved weather, strategy and incidents plus temporal drift limit transfer. Independent labels do not enforce exactly three podium predictions."),
    ("XAI limitations", "Perturbations, correlated features and background choice affect explanations. LIME fidelity is weak; no causal claims are made."),
]
for title, text in limitations:
    add("<b>" + title + ":</b> " + text)
add("Execution verification is local to this package. It does not publish a revised Kaggle notebook, update GitHub or modify the course submission. "
    "The notebook's first link identifies an earlier published version; accessible submission links must point to the intended code/report version.")

section("15. Deliverable coverage and evidence map")
coverage = [
    ["Run-all, sectioned notebook", "182 code cells freshly executed; all sections present", "Execution and output evidence verified here"],
    ["Before/after EDA and auditing", "Section 2; Figures 1-9; audit and cleaning CSVs", "All 14 structural/type audits pass"],
    ["Three joined analytical answers", "Sections 3-5; Figures 10-16", "Grain, missingness, start policy and uncertainty stated"],
    ["Unique leakage-safe modeling table", "Sections 6-7; modeling_table.csv; history mutation tests", "One driver-race row; pre-race source checks pass"],
    ["Required model families and metrics", "Sections 8 and 11; Figures 27-28 and 32-35", "Three families; five named metrics on all splits"],
    ["Experiments", "Sections 9-10; Figures 29-31", "Eight visible configurations, 40 feature results, group ablation, two order results"],
    ["Global and local XAI", "Sections 12-13; Figures 36-43", "Permutation, SHAP, LIME; poor fidelity and noncausality disclosed"],
    ["Complete/partial inference", "Section 13; inference_examples.csv; saved bundle", "Both examples and reload checks pass"],
    ["Matching analytical report", "This PDF and its 43-figure appendix", "Figures extracted from this fresh notebook execution"],
    ["Accessible Kaggle/GitHub links", "External publication step; see README", "Not performed by running or generating this package"],
    ["Training/validation/test protocol", "Sections 1, 10, 11 and 14", "Train-only fitting; validation-only choices; fixed test evaluation; prior reporting disclosed"],
]
story.append(table(["Requirement", "Evidence", "Status / boundary"], coverage, [135, 200, WIDTH-335], font_size=7.7))
story.append(Spacer(1, 10))
add("Sources and traceability", "h2")
add("1. Course document: MS1 Description.pdf, Project Objectives, Deliverables, What to expect at the evaluation, and Notebook/report requirements.<br/>"
    "2. Course background: Introduction for Formula 1 Beginners.pdf.<br/>"
    "3. Supplied Formula 1 World Championship (1950-2024) ZIP: all 14 CSVs, preserved byte for byte.<br/>"
    "4. Notebook0_Enhanced_Recovered.ipynb: computational source of truth for every result and appendix figure. "
    "Result filenames and figure cell numbers are included for inspection.", "small")
add("Revision scope: only four explanatory markdown cells differ from the uploaded notebook. All 182 code cells, "
    "the nine selected numeric features, the eight model configurations and the split boundaries remain unchanged. "
    "No external dataset or additional season is used.", "small")
add("All five listed evaluation metrics are included: ROC-AUC, PR-AUC, F1, precision and recall. The brief names three metrics explicitly "
    "in its metric table but later refers to five; the added precision and recall make the reported comparison explicit.", "small")


section("16. Evaluation walkthrough - explain and defend")
add("Use the notebook's actual plots, counts and controlled comparisons when answering. "
    "Every team member should understand the following points; memorizing a model score is insufficient.")
questions = [
    ("What does the system predict?", "One driver's podium/no-podium outcome for one race, after qualifying and before the start. positionOrder <= 3 defines the target. Current-race points, status and timing are outcomes, so they cannot be predictors."),
    ("Why does the historical duplicate rule keep a whole row?", "Shared drives can create several car entries for one driver-race. The best-finish rule, with grid/result-ID tie-breaks, preserves a coherent recorded grid, constructor and outcome. It is a convention with sensitivity checks; these repeated pairs are outside the modeling window."),
    ("How are the three analytical rates constructed?", "Front-row conversion is podiums per estimated grid-1/2 start, compared on the same circuits across eras. Home/Away rates are compared at the same grid using common weights. Mechanical failures are explicitly classified outcomes per estimated car start, with alternative status policies. Always show counts and limitations."),
    ("Why is historical form available before a race?", "Driver outcomes are shifted before rolling; constructor cars are aggregated by race before shifting; standings come from the previous race in the same season. Changing current/future outcomes leaves the relevant pre-race history unchanged. Earlier completed test races can update later history without fitting weights."),
    ("What are the three splits for?", "Training learns medians, scaling and model weights. Validation selects feature versions, configurations, checkpoints, order and thresholds. Test evaluates fixed choices. Whole races remain together. Earlier test reporting is disclosed; test-guided changes across revisions would still compromise independence."),
    ("Why compare these models and feature sets?", "Logistic regression supplies a simple statistical baseline. Random forest and the shallow 32-16 network learn nonlinear patterns. Eight configurations and five feature versions yield 40 validation comparisons. Removing constructor identity improves the reference network's PR-AUC from about 0.7461 to 0.7638; candidate additions do not improve the winning version."),
    ("Why PR-AUC, F1 and a 0.43 threshold?", "Podiums are uncommon, making precision-recall ranking useful. PR-AUC is primary; F1 is secondary. F1 balances precision and recall at a threshold, selected using validation. The neural threshold is 0.43. Report ROC-AUC, precision and recall too; trapezoidal PR-AUC is not identical to average precision."),
    ("Why keep the neural winner if forest test PR-AUC is higher?", "The winner was selected using validation. Replacing it after inspecting test results would use the test for selection. The neural test PR-AUC is about 0.7078 and F1 about 0.6730; those scores describe performance rather than selecting another model."),
    ("What does ablation show?", "Retrain after removing a complete group, with fixed reference settings. Positive PR-AUC drop means removal hurt; negative drop means removal helped. Correlated inputs can substitute for each other, so the conclusion is conditional. The two preprocessing-order experiments separately hold other choices fixed."),
    ("How do permutation, SHAP and LIME differ?", "Permutation measures deterioration after shuffling an input. SHAP allocates a predicted probability relative to a background. LIME fits an approximate local surrogate. The additive SHAP check passes; LIME's weak neighborhood fit remains disclosed. None demonstrates causation."),
    ("What do complete and partial inference demonstrate?", "The saved training-fitted pipeline handles engineered pre-race inputs in original units, returns probability and a fixed-threshold decision, and handles missing inputs consistently. It rejects outcome fields. These examples verify the interface, not future accuracy; callers must provide correctly lagged history."),
    ("Why do the analytical questions include test years?", "They are required retrospective descriptions of completed races, including the 2022-2024 reliability comparison. That does not make current-race outcomes available as predictors, nor authorize choosing models from test scores. Keep the descriptive questions and predictive selection roles clear."),
]
for question, answer in questions:
    add(question, "h2")
    add(answer)
add("Submission check: publish this same revision as an accessible Kaggle notebook and GitHub repository, "
    "and submit this matching PDF. File preparation does not publish those links or demonstrate a team member's oral understanding.", "small")


# Figure appendix: use the exact PNGs embedded in the freshly executed notebook.
captions = {
    "cleaning_010": "Recorded grid distribution before cleaning. Zero is a sentinel/nonstandard start, not a superior grid position.",
    "cleaning_036": "Results missingness before and after supported position recovery and rank-zero handling. Unobserved race timings are not invented.",
    "cleaning_040": "Driver missingness before cleaning. Sparse unused identifiers are distinguished from required keys and names.",
    "cleaning_062": "Race missingness before cleaning, including historical session schedules. Missing schedules do not justify dropping valid race outcomes.",
    "cleaning_081": "Race-level qualifying coverage changes over seasons. Historical qualifying availability must be checked rather than assumed uniform.",
    "cleaning_122": "The full recorded lap-duration range after conversion to seconds. Extreme values remain visible; this is not an automatic deletion rule.",
    "cleaning_130": "The full recorded pit-stop-duration range. Conversion gives numeric units without claiming every measurement is accurate.",
    "cleaning_134": "Cleaned schemas add duration/analysis fields and remove unused fields. A lower column count is not a measure of recovered data.",
    "cleaning_136": "Missing-cell comparison on shared columns only. Removed fields cannot masquerade as successful missing-value filling.",
    "q1_qualifying_vs_grid": "Qualifying and starting grid differ for 2,422 of 10,407 matched positive-grid appearances; the grid defines front-row starts.",
    "02_q1_overall": "Highest observed front-row conversion rates with podium/start counts. Perfect rates are supported by only a few appearances.",
    "02_q1_era_comparison": "Same-circuit front-row conversion across the 2014 boundary. The ranking table also records common-circuit ranks and denominators.",
    "02_q2_grid_control": "Home/Away podium rates within grid positions 1-10. The standardized calculation uses all positions represented in both groups.",
    "q2_adjusted_difference_uncertainty": "The adjusted home-minus-away difference and whole-race bootstrap interval. The interval includes zero; this is not causal evidence.",
    "02_q3_constructor_rates": "Conservative identified mechanical retirements divided by estimated car starts for each constructor and period.",
    "q3_classification_sensitivity": "Alternative classifications of ambiguous component labels can change the earlier-period leader. Assumptions remain explicit.",
    "features_173": "Appearance-level availability of grid, qualifying rank and Q1 time motivates the modeling window; earlier historical data is not discarded wholesale.",
    "features_181": "Training-only podium rates by grid and qualifying rank. Better positions show higher podium rates, supporting their candidacy.",
    "features_185": "Driver podium percentage over earlier appearances versus current outcomes, using shifted history only.",
    "features_188": "Training association between previous-race driver championship rank and subsequent podium rate.",
    "features_191": "Training association between previous-race constructor rank and driver podium rate; current-race standings are excluded.",
    "features_chronological_split": "Whole seasons and races stay together in separate training, validation and test periods.",
    "features_candidate_evidence": "Training evidence for candidate constructor form and relative Q1 pace. The later controlled trials decide whether to retain them.",
    "features_missingness_and_class_balance": "Training-only missingness and class balance. Podiums are a minority class, motivating precision-recall evaluation.",
    "features_correlations": "Training correlations summarize associations, not causal effects or guaranteed incremental value.",
    "features_before_after_preprocessing": "Histograms before and after training-fitted filling/scaling show changed units and distributions, not recovered true missing observations.",
    "models_eight_attempts": "Eight separately visible model configurations evaluated using validation PR-AUC and F1 on matching baseline inputs.",
    "models_neural_learning_curves": "Neural training/validation loss and validation PR-AUC. Checkpoint selection uses validation rather than test outcomes.",
    "experiments_baseline_ablation": "Baseline feature-group removal can help or hurt. Constructor-identity removal improves this neural configuration; negative drops are retained.",
    "experiments_preprocessing_order": "Two controlled preprocessing orders. Fill then scale has higher primary PR-AUC; scale then fill has slightly higher F1.",
    "experiments_feature_confirmation": "Five planned feature versions compared across all model families. Forty configuration results support the displayed family maxima.",
    "evaluation_validation_test_curves": "Validation and later-period precision-recall/ROC curves for all three final families with fixed choices.",
    "evaluation_final_confusion_matrices": "All final-model test confusion matrices at their validation-selected thresholds. These are per-driver binary decisions.",
    "evaluation_final_model_comparison": "Training, validation and test metrics for the same final rows/inputs. Another family's test score does not trigger reselection.",
    "evaluation_test_seasons": "Selected-model performance varies by season. This is a post-selection diagnostic on previously evaluated test years.",
    "xai_permutation_importance": "Raw-feature permutation through the fitted pipeline; bars show mean PR-AUC decreases and repeat standard deviations.",
    "xai_shap_summary": "Global SHAP summary on the explained validation sample. Contributions refer to predicted podium probability, not causal changes.",
    "xai_shap_grouped": "SHAP contributions grouped to original inputs, combining a numeric input and its missingness indicator where present.",
    "xai_local_waterfall": "The high-probability validation example's SHAP baseline and contributions reconstruct the selected neural probability.",
    "xai_original_appearance_force": "Local SHAP for the original sampled appearance. Poor grid, qualifying and recent podium history contribute downward.",
    "xai_lime_high_probability": "Lab-style LIME for the high-probability example. Its poor local approximation is disclosed rather than treated as the model's decomposition.",
    "xai_lime_original": "Lab-style LIME for the original appearance. Low local R2 and an out-of-range surrogate prediction limit interpretation.",
    "xai_lime_continuous_local": "Continuous sampling around the same high-probability appearance reduces point error, while neighborhood fidelity remains weak.",
}
assert set(captions) == {f["name"] for f in MANIFEST}
extracted = R / "notebook_figures"
extracted.mkdir(exist_ok=True)
embedded = []
for cell_number, cell in enumerate(nb.cells, 1):
    for output in cell.get("outputs", []):
        if "image/png" in output.get("data", {}):
            embedded.append((cell_number, base64.b64decode(output["data"]["image/png"])))
assert len(embedded) == len(MANIFEST) == 43
report_manifest = []
section("Figure appendix - all 43 notebook figures")
add("Every figure below is the exact PNG embedded in the newly executed notebook, in notebook order. "
    "Captions identify its source cell and analytical purpose. No figures are omitted or replaced with diagrams generated for the report.", "small")
for number, ((cell_number, png), item) in enumerate(zip(embedded, MANIFEST), 1):
    image_path = extracted / f"figure_{number:02d}_{item['name']}.png"
    image_path.write_bytes(png)
    with PILImage.open(image_path) as im:
        width_px, height_px = im.size
    width = WIDTH
    height = width * height_px / width_px
    if height > 548:
        width *= 548 / height
        height = 548
    title = item["title"].replace("\n", " ")
    caption = para(f"<b>Figure {number}. {plain(title)}</b><br/>" + plain(captions[item["name"]]), "caption")
    source = para(f"Source: freshly executed notebook, cell {cell_number} (counting all cells from 1).", "small")
    story.append(KeepTogether([caption, Image(str(image_path), width=width, height=height), Spacer(1, 3), source, Spacer(1, 15)]))
    report_manifest.append({"figure": number, "name": item["name"], "cell_1based": cell_number,
                            "png_sha256": hashlib.sha256(png).hexdigest(), "path": str(image_path.relative_to(ROOT)),
                            "title": title, "caption": captions[item["name"]], "width_px": width_px, "height_px": height_px})

doc = ReportDoc(str(DEST), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                topMargin=57, bottomMargin=45, title="Team 112 - F1 Milestone 1 Analytical Report",
                author="Team 112", subject="Supplied-dataset milestone revision; all 43 notebook figures and evaluation walkthrough")
doc.addPageTemplates(PageTemplate(id="AllPages", frames=[Frame(MARGIN, 45, WIDTH, PAGE_H-102, leftPadding=0,
    rightPadding=0, topPadding=0, bottomPadding=0)], onPage=page_decoration))
doc.build(story)
(R / "report_figure_manifest.json").write_text(json.dumps(report_manifest, indent=2, ensure_ascii=False))
print("Created", DEST)
print("Notebook images included:", len(report_manifest))
