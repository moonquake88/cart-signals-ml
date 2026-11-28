from pathlib import Path
import csv

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parent / "results"
SPECS = {"primary": "Primary (exclude PageValues)", "with_pagevalues": "Include PageValues",
         "without_analytics": "Exclude all three analytics metrics"}
INK = colors.HexColor("#202020")
GOLD = colors.HexColor("#FFCC00")
LINE = colors.HexColor("#D5D1C9")


def load(spec, name):
    with (ROOT / spec / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def format_number(row, key):
    text = row[key]
    return f"{float(text):g}" if text else "—"


styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="Copy", fontName="Helvetica", fontSize=9.5,
                          leading=13, textColor=INK, alignment=TA_LEFT, spaceAfter=7))
styles.add(ParagraphStyle(name="Heading", fontName="Helvetica-Bold", fontSize=11,
                          leading=14, textColor=INK, spaceBefore=8, spaceAfter=5))
styles.add(ParagraphStyle(name="Caption", fontName="Helvetica", fontSize=8,
                          leading=10, textColor=colors.HexColor("#454545"), spaceAfter=6))


def table(data, widths):
    value = Table(data, colWidths=widths, hAlign="LEFT")
    value.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.7),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, 0), 1.8, GOLD),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, LINE),
    ]))
    return value


def main():
    primary = load("primary", "cv_summary.csv")
    scores = {r["model"]: float(r["mean_cv_ap"]) for r in primary}
    lasso = next(r for r in primary if r["model"] == "Lasso")
    screened = next(r for r in primary if r["model"] == "Screened Ridge")
    selected = max(primary[1:], key=lambda r: float(r["mean_cv_ap"]))
    folds = load("primary", "retention_by_fold.csv")
    lasso_counts = [int(r["retained"]) for r in folds if r["model"] == "Lasso"]
    grid = [["Model", "Mean CV AP", "Fold SD", "Model C", "Screen C", "Retained"]]
    for r in primary:
        grid.append([r["model"], f"{float(r['mean_cv_ap']):.4f}", f"{float(r['sd_cv_ap']):.4f}",
                     format_number(r, "model_C"), format_number(r, "screen_C"),
                     format_number(r, "full_train_retained")])
    sensitivity = [["Feature specification", "CV winner", "Mean CV AP", "Lasso retained"]]
    for spec, label in SPECS.items():
        summary = load(spec, "cv_summary.csv")
        top = max(summary[1:], key=lambda r: float(r["mean_cv_ap"]))
        sparse = next(r for r in summary if r["model"] == "Lasso")
        sensitivity.append([label, top["model"], f"{float(top['mean_cv_ap']):.4f}",
                            f"{int(float(sparse['full_train_retained']))} / {int(float(sparse['full_train_available']))}"])
    doc = SimpleDocTemplate(str(ROOT / "Member_B_Brief.pdf"), pagesize=(8.5*inch, 11*inch),
                            leftMargin=48, rightMargin=48, topMargin=32, bottomMargin=28,
                            title="Cart Signals | Member 2 Results")
    story = [
        Paragraph("Cart Signals: logistic models and screening", styles["Title"]),
        Paragraph("DSC5001 · Member 2 · Training-set results", styles["Caption"]),
        Paragraph("Shared five-fold validation", styles["Heading"]),
        Paragraph("The locked stratified 80/20 split (seed 5001) assigns 9,864 sessions to training "
                  "(1,526 purchases) and 2,466 to the final test. Each fold learns its own encodings, "
                  "numeric scaling and, where applicable, lasso screening. Settings maximize mean "
                  "average precision (AP). The selected settings are then refit on all training rows.",
                  styles["Copy"]),
        table(grid, [130, 80, 63, 67, 72, 77]),
        Spacer(1, 8),
        Paragraph(f"<b>{selected['model']}</b> led the logistic models in CV (AP "
                  f"{float(selected['mean_cv_ap']):.4f}). Compared with unpenalized logistic regression, "
                  f"CV AP changed by {scores['Ridge']-scores['Logistic']:+.4f} for ridge and "
                  f"{scores['Lasso']-scores['Logistic']:+.4f} for lasso. Screening changed CV AP by "
                  f"{scores['Screened Ridge']-scores['Ridge']:+.4f} relative to all-feature ridge. "
                  "These are validation differences. The team will estimate test AP differences "
                  "and paired bootstrap intervals on the held-out data.", styles["Copy"]),
        Paragraph("Lasso coefficient paths and retained columns", styles["Heading"]),
        Paragraph(f"At C = {format_number(lasso, 'model_C')}, lasso retained "
                  f"{format_number(lasso, 'full_train_retained')} of {format_number(lasso, 'full_train_available')} "
                  f"encoded columns on the full training refit ({min(lasso_counts)}–{max(lasso_counts)} "
                  f"across folds). Screened ridge kept {format_number(screened, 'full_train_retained')} "
                  "columns. Counts exclude the intercept.", styles["Copy"]),
        Image(str(ROOT / "primary" / "lasso_path.png"), width=396, height=208),
        Paragraph("Training-set sensitivity checks", styles["Heading"]),
        table(sensitivity, [188, 101, 100, 100]),
        Spacer(1, 5),
        Paragraph("PageValues uses transaction value. Its higher CV AP is reported as a sensitivity result.",
                  styles["Caption"]),
        Paragraph("Source: UCI Online Shoppers Purchasing Intention Dataset (Sakar &amp; Kastro, 2018). "
                  "Split and preprocessing from Member A.", styles["Caption"]),
    ]
    doc.build(story)


if __name__ == "__main__":
    main()
