from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "figures"
ART_DIR = REPO_ROOT / "artifacts"
OUT_DIR = REPO_ROOT / "reports"


def img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def find_browser() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    for cmd in ("msedge", "microsoft-edge", "google-chrome", "chromium"):
        hit = shutil.which(cmd)
        if hit:
            return hit
    return None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sum_df = pd.read_csv(ART_DIR / "final_fold10_summary_y_primary.csv").set_index("model")
    aux_df = pd.read_csv(ART_DIR / "final_fold10_aux_summary.csv")
    eq_df = pd.read_csv(ART_DIR / "final_clinical_decision_metrics.csv")
    eq10 = eq_df.loc[(eq_df["partition"] == "Fold_10") & (eq_df["operating_point"] == "Spec_90")].set_index("model")
    with (ART_DIR / "confounder_ptfv1_qtc.json").open(encoding="utf-8") as f:
        corr = json.load(f)
    with (ART_DIR / "xai_d1_attribution_mass.json").open(encoding="utf-8") as f:
        xai = json.load(f)

    f1_uri = img_data_uri(FIG_DIR / "fig1_v1_ptfv1_anatomy.png")
    f2_uri = img_data_uri(FIG_DIR / "fig2_ptbxl_plus_agreement.png")
    f3_uri = img_data_uri(FIG_DIR / "fig3_benchmark_roc_shap.png")

    def row_p(key: str, label: str, extra: str = "") -> str:
        r = sum_df.loc[key]
        sens90 = f"{100*float(eq10.loc[key,'sens']):.1f}%" if key in eq10.index else "—"
        brier = f"{float(r['f10_brier_platt']):.4f}" if pd.notna(r["f10_brier_platt"]) else "—"
        hl = " class='hl'" if key == "d1_mt" else (" class='champ'" if key == "D4_Hybrid_LogReg_Logit" else "")
        return (
            f"<tr{hl}>"
            f"<td class='name'>{label}{extra}</td>"
            f"<td class='num' dir='ltr'>{r['cv_oof_auroc']:.3f} ({r['cv_oof_auprc']:.3f})</td>"
            f"<td class='num' dir='ltr'><b>{r['f10_auroc']:.3f}</b> [{r['f10_auroc_lo']:.2f}–{r['f10_auroc_hi']:.2f}]</td>"
            f"<td class='num' dir='ltr'>{r['f10_auprc']:.3f}</td>"
            f"<td class='num' dir='ltr'>{sens90}</td>"
            f"<td class='num' dir='ltr'>{brier}</td>"
            f"</tr>"
        )

    lvh_xgb = aux_df.loc[(aux_df["target"] == "y_aux_lvh") & (aux_df["model"] == "FS4_XGBoost")].iloc[0]
    mi_hyb = aux_df.loc[(aux_df["target"] == "y_aux_mi") & (aux_df["model"] == "Hybrid_FS4_d2")].iloc[0]
    mi_fs5 = aux_df.loc[(aux_df["target"] == "y_aux_mi") & (aux_df["model"] == "FS5_LightGBM")].iloc[0]
    neg_med = xai["d1_mt_v1_ig_mass_f18_pos"]["p_term_neg_v1"]["median_pct"]
    prho = corr["f18_partial_spearman_adj"]["r"]
    pp = corr["f18_partial_spearman_adj"]["p"]

    html = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8" />
<title>ECG Atrial PTFV1 &amp; QTc Benchmark — One-Pager</title>
<style>
  @page {{ size: A4 portrait; margin: 0mm; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 210mm; min-height: 296mm;
    font-family: "Vazirmatn", "Segoe UI", "Tahoma", sans-serif;
    background: #FFFFFF; color: #0F172A;
    font-size: 6.9pt; line-height: 1.28;
  }}
  .page {{
    width: 210mm; height: 296mm;
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .header {{
    background: #0E1116; color: #F8FAFC;
    padding: 3.6mm 7mm 3.0mm 7mm;
    border-bottom: 1.0mm solid #00E676;
    display: flex; justify-content: space-between; align-items: center;
  }}
  .header h1 {{
    font-size: 12.0pt; font-weight: 800; letter-spacing: -0.1px; margin-bottom: 0.7mm;
  }}
  .header .sub {{
    font-size: 7.0pt; color: #CBD5E1; direction: ltr; text-align: right;
    font-family: "IBM Plex Mono", "Consolas", monospace;
  }}
  .header .author {{
    text-align: left; direction: ltr; font-size: 6.6pt; color: #E2E8F0; line-height: 1.35;
  }}
  .header .author b {{ color: #00E676; font-size: 7.6pt; }}
  .header .author a {{ color: #93C5FD; text-decoration: none; }}
  .body {{
    padding: 2.2mm 6mm 1.6mm 6mm;
    flex: 1; display: flex; flex-direction: column; justify-content: space-between; gap: 1.5mm;
  }}
  .intro {{
    background: #F8FAFC; border-right: 1.0mm solid #0072B2;
    padding: 1.7mm 3.0mm; border-radius: 1mm; font-size: 6.75pt; color: #1E293B; line-height: 1.28;
  }}
  .kpis {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 2.0mm;
  }}
  .kpi {{
    border: 0.25mm solid #CBD5E1; border-top: 0.8mm solid #0072B2;
    border-radius: 1.2mm; padding: 1.3mm 1.8mm; text-align: center; background: #FFFFFF;
  }}
  .kpi.g {{ border-top-color: #009E73; }}
  .kpi.o {{ border-top-color: #D55E00; }}
  .kpi.p {{ border-top-color: #0E1116; }}
  .kpi .val {{
    font-family: "IBM Plex Mono", "Consolas", monospace;
    font-size: 10.2pt; font-weight: 800; color: #0F172A; direction: ltr;
  }}
  .kpi .lbl {{ font-size: 5.95pt; color: #475569; margin-top: 0.25mm; line-height: 1.22; }}
  .fig-card {{
    border: 0.22mm solid #E2E8F0; border-radius: 1.2mm;
    padding: 1.0mm 1.6mm 0.9mm 1.6mm; background: #FFFFFF;
  }}
  .fig-card img {{
    width: 100%; max-width: 100%; height: auto; display: block; object-fit: contain; margin: 0 auto;
  }}
  .fig-card.f1 img {{ max-height: 53mm; }}
  .fig-card.f2 img {{ max-height: 41mm; }}
  .fig-card.f3 img {{ max-height: 42mm; }}
  .cap {{
    font-size: 5.9pt; color: #475569; margin-top: 0.5mm; line-height: 1.24;
  }}
  .cap b {{ color: #0F172A; }}
  table {{
    width: 100%; border-collapse: collapse; font-size: 6.15pt; margin-top: 0.4mm;
  }}
  th {{
    background: #0F172A; color: #F8FAFC; font-weight: 700;
    padding: 1.0mm 1.5mm; text-align: right; border: 0.15mm solid #334155;
  }}
  th.num, td.num {{ text-align: center; font-family: "IBM Plex Mono", "Consolas", monospace; }}
  td {{
    padding: 0.8mm 1.5mm; border: 0.15mm solid #CBD5E1; color: #0F172A;
  }}
  tr:nth-child(even) td {{ background: #F8FAFC; }}
  tr.hl td {{ background: #ECFDF5 !important; }}
  tr.champ td {{ background: #EFF6FF !important; }}
  .sec-title {{
    font-size: 6.9pt; font-weight: 800; color: #0F172A;
    border-bottom: 0.4mm solid #0072B2; padding-bottom: 0.4mm; margin-bottom: 0.4mm;
  }}
  .notes {{
    display: grid; grid-template-columns: 1.3fr 1fr; gap: 2.0mm; font-size: 5.95pt; color: #334155; line-height: 1.26;
  }}
  .note-box {{
    background: #F8FAFC; border: 0.2mm solid #E2E8F0; border-radius: 1mm; padding: 1.2mm 2.0mm;
  }}
  .footer {{
    background: #0E1116; color: #E2E8F0;
    padding: 2.0mm 7mm; font-size: 6.5pt;
    border-top: 0.8mm solid #FF5A36;
    display: flex; justify-content: space-between; align-items: center; gap: 3mm;
  }}
  .footer .cta {{ color: #FFFFFF; font-weight: 700; }}
  .footer .meta {{ direction: ltr; font-family: "IBM Plex Mono", "Consolas", monospace; font-size: 6.45pt; color: #93C5FD; white-space: nowrap; }}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div>
      <h1>بنچمارک استخراج ۵۰۰ هرتز PTFV1، QTc و مدل‌سازی LAO/LAE</h1>
      <div class="sub">PTB-XL &amp; PTB-XL+ (N=13,377 post-QC sinus ECGs) · Zero-Leakage Protocol · v1.0.0</div>
    </div>
    <div class="author">
      <b>Kamyar Entezari</b><br/>
      Medical Student · Bio-AI &amp; ML<br/>
      <a href="https://github.com/kamyar-entezari/ecg-atrial-ptfv1-qtc-benchmark">github.com/kamyar-entezari</a><br/>
      ORCID: 0009-0008-0516-0376
    </div>
  </div>

  <div class="body">
    <div class="intro">
      با الهام از خطوط پژوهشی مرتبط با <span dir="ltr"><b>QTc</b></span> و <span dir="ltr"><b>PTFV1</b></span>، یک پایپ‌لاین کاملاً تکرارپذیر با نمونه‌برداری <span dir="ltr"><b>500 Hz</b></span> روی دیتاست <span dir="ltr">PTB-XL</span> (با تفکیک سخت‌گیرانه سطح بیمار و قفل‌ماندن فولد ۱۰ تا ارزیابی نهایی) طراحی شد.
      استخراج ویژگی‌های دهلیزی و <span dir="ltr">QTc Hodges</span> در برابر سه مرجع <span dir="ltr">PTB-XL+</span> اعتبارسنجی گردید و آستانه‌های ثابت بالینی (<span dir="ltr">4000 / 5000 µV·ms</span>) با مدل‌های جدولی تفسیرپذیر، شبکه‌های عمیق موج خام و ترکیب هیبرید مقایسه شدند.
      همبستگی ضعیف اما بسیار معنادار میان <span dir="ltr">PTFV1</span> و <span dir="ltr">QTc Hodges</span> حتی پس از تعدیل سن، جنس، ضربان قلب، <span dir="ltr">LVH</span> و <span dir="ltr">BBB</span> (<span dir="ltr">partial ρ = {prho:.3f}, p = {pp:.1e}</span>) تایید شد و ممیزی <span dir="ltr">XAI</span> نشان داد شبکه دقیقاً به انتهای منفی موج P در لید <span dir="ltr">V1</span> متمرکز می‌شود.
    </div>

    <div class="kpis">
      <div class="kpi g">
        <div class="val">0.912 [0.87–0.95]</div>
        <div class="lbl">Fold 10 AUROC — مدل خام <span dir="ltr">d1_mt</span> (در برابر <span dir="ltr">PTFV1: 0.623</span>)</div>
      </div>
      <div class="kpi o">
        <div class="val">{neg_med:.1f}%</div>
        <div class="lbl">میانه وزن <span dir="ltr">|IG_V1|</span> روی بخش انتهایی منفی موج P (<span dir="ltr">n=219</span>)</div>
      </div>
      <div class="kpi">
        <div class="val">69.6% vs 30.4%</div>
        <div class="lbl">حساسیت در <span dir="ltr">Spec = 90%</span> روی فولد ۱۰ (<span dir="ltr">d1_mt</span> vs <span dir="ltr">PTFV1</span>)</div>
      </div>
      <div class="kpi p">
        <div class="val">{mi_hyb['f10_auroc']:.3f} vs {mi_fs5['f10_auroc']:.3f}</div>
        <div class="lbl">تست پرقدرت <span dir="ltr">MI</span> فولد ۱۰ (<span dir="ltr">Hybrid</span> در برابر سقف <span dir="ltr">FS5</span>)</div>
      </div>
    </div>

    <div class="fig-card f1">
      <img src="{f1_uri}" alt="Fig 1 V1 PTFV1 anatomy" />
      <div class="cap"><b>شکل ۱ — آناتومی استخراج ۵۰۰ هرتز PTFV1 و تفسیرپذیری عصبی:</b> ضربان میانه‌ی هم‌ترازشده‌ی <span dir="ltr">Lead II</span> (مرجع <span dir="ltr">P_on/P_off</span> و <span dir="ltr">QTc</span>) و <span dir="ltr">Lead V1</span> بزرگ‌نمایی‌شده همراه با هاشور انتهای منفی موج P و نوار حرارتی <span dir="ltr">Integrated Gradients</span> مدل <span dir="ltr">d1_mt</span> (کاملاً OOF، مبنای ایزوالکتریک <span dir="ltr">0 µV</span>).</div>
    </div>

    <div class="fig-card f2">
      <img src="{f2_uri}" alt="Fig 2 Agreement and distribution" />
      <div class="cap"><b>شکل ۲ — اعتبارسنجی در برابر <span dir="ltr">PTB-XL+ (12SL)</span> و توزیع بالینی:</b> نمودارهای <span dir="ltr">Bland–Altman</span> برای <span dir="ltr">PTFV1 negprod</span> بدون ماسک (<span dir="ltr">r=0.745, ICC=0.724</span>) و <span dir="ltr">QTc Hodges</span> (<span dir="ltr">r=0.830</span>، اختلاف ثابت <span dir="ltr">−27 ms</span> به‌دلیل روش مماس در برابر بازگشت به خط پایه)، در کنار توزیع <span dir="ltr">Violin/Box</span> و آستانه‌های ۴٬۰۰۰ و ۵٬۰۰۰ <span dir="ltr">µV·ms</span>.</div>
    </div>

    <div class="fig-card f3">
      <img src="{f3_uri}" alt="Fig 3 Fold 10 ROC PR and SHAP" />
      <div class="cap"><b>شکل ۳ — ارزیابی نهایی روی فولد ۱۰ (قفل‌شده، <span dir="ltr">n+=23</span>) و <span dir="ltr">SHAP</span>:</b> (الف) منحنی <span dir="ltr">ROC</span> همراه با نقاط ثابت <span dir="ltr">PTFV1 &gt; 4000 / 5000</span> و آزمون‌های جفتی <span dir="ltr">DeLong</span>؛ (ب) <span dir="ltr">Precision–Recall</span> و خلاصه کالیبراسیون <span dir="ltr">Platt</span> فولد ۹؛ (ج) رتبه‌بندی <span dir="ltr">SHAP</span> برای <span dir="ltr">FS4 XGBoost</span> که در آن اجزای <span dir="ltr">PTFV1</span>، <span dir="ltr">P_dur</span>، <span dir="ltr">P_disp</span>، سن و <span dir="ltr">QTc</span> در صدر قرار دارند.</div>
    </div>

    <div>
      <div class="sec-title">جدول خلاصه نتایج کلیدی (<span dir="ltr">y_primary: LAO/LAE</span> — ۸-فولد CV [<span dir="ltr">n+=219</span>] و فولد ۱۰ قفل‌شده [<span dir="ltr">n+=23</span>] + کنترل‌های پرقدرت)</div>
      <table>
        <thead>
          <tr>
            <th>مدل / خط مبنا</th>
            <th class="num">F1–8 OOF AUROC (AP)</th>
            <th class="num">Fold 10 AUROC [95% CI]</th>
            <th class="num">F10 AUPRC</th>
            <th class="num">Sens @ Spec 90%</th>
            <th class="num">F10 Brier</th>
          </tr>
        </thead>
        <tbody>
          {row_p('PTFV1_cont', 'PTFV1 پیوسته (تک‌بیومارکر)')}
          {row_p('FS4_XGBoost', 'FS4 XGBoost (۲۵ ویژگی Track A)')}
          {row_p('D4_Hybrid_LogReg_Logit', 'D4 Hybrid LogReg ★ ', '<span style="font-size:6pt;color:#0072B2">(پیش‌ثبت‌شده)</span>')}
          {row_p('d1_mt', 'd1_mt — CNN موج خام ۵۰۰ Hz ', '<span style="font-size:6pt;color:#009E73">(برنده F10)</span>')}
          {row_p('FS5_LogReg_Spline', 'FS5 PTB-XL+ (سقف تجاری UNIG+12SL)')}
          <tr>
            <td class="name">کنترل‌های پرقدرت: <span dir="ltr">LVH (n+=96)</span> / <span dir="ltr">MI (n+=226)</span></td>
            <td class="num" dir="ltr">LVH {lvh_xgb['cv_auroc']:.3f} | MI {mi_hyb['cv_auroc']:.3f}</td>
            <td class="num" dir="ltr">LVH <b>{lvh_xgb['f10_auroc']:.3f}</b> | MI <b>{mi_hyb['f10_auroc']:.3f}</b></td>
            <td class="num" dir="ltr">{lvh_xgb['f10_auprc']:.3f} / {mi_hyb['f10_auprc']:.3f}</td>
            <td class="num">—</td>
            <td class="num">—</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="notes">
      <div class="note-box">
        <b>ممیزی مخدوش‌گرها:</b> حذف کامل <span dir="ltr">LVH/RVH</span> دقت <span dir="ltr">D4 Hybrid</span> را افزایش داد (<span dir="ltr">0.9096</span> در برابر <span dir="ltr">0.8295</span> در <span dir="ltr">LVH+</span>) و نشان داد سیگنال واقعاً دهلیزی است. عملکرد در <span dir="ltr">Age &lt; 60</span> (<span dir="ltr">0.971</span>) به‌مراتب بالاتر از <span dir="ltr">Age ≥ 60</span> (<span dir="ltr">0.835</span>) است.
      </div>
      <div class="note-box">
        <b>محدودیت‌ها و شفافیت:</b> برچسب <span dir="ltr">LAO/LAE</span> گزارش <span dir="ltr">ECG</span> در <span dir="ltr">PTB-XL</span> است نه <span dir="ltr">LAVI</span> اکوکاردیوگرافی؛ فولد ۱۰ (<span dir="ltr">n+=23</span>) بازه‌ی اطمینان پهن دارد. در <span dir="ltr">d1_mt</span> اسلایس <span dir="ltr">28 ms</span> ابتدای <span dir="ltr">QRS</span> نیز <span dir="ltr">19.5%</span> وزن میانه <span dir="ltr">|IG|</span> را دارد. ابزار صرفاً پژوهشی است.
      </div>
    </div>
  </div>

  <div class="footer">
    <div class="cta">آمادگی کامل برای همکاری داوطلبانه در طراحی، توسعه و اعتبارسنجی این پایپ‌لاین روی داده‌ی بالینی و اکوکاردیوگرافی واقعی.</div>
    <div class="meta">github.com/kamyar-entezari/ecg-atrial-ptfv1-qtc-benchmark · k.entezari22@gmail.com</div>
  </div>
</div>
</body>
</html>
"""

    html_path = OUT_DIR / "one_pager.html"
    pdf_path = OUT_DIR / "one_pager.pdf"
    html_path.write_text(html, encoding="utf-8")
    print(f"  Saved HTML -> {html_path}")

    browser = find_browser()
    if browser:
        for flag in ("--headless=new", "--headless"):
            cmd = [
                browser,
                flag,
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path.resolve()}",
                html_path.resolve().as_uri(),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if pdf_path.exists() and pdf_path.stat().st_size > 10_000:
                print(f"  Saved PDF  -> {pdf_path} ({pdf_path.stat().st_size/1024:.1f} KB) via {Path(browser).name}")
                break
        else:
            print(f"  WARN: Browser export returned code={res.returncode}. Open {html_path} and press Ctrl+P -> Save as PDF (A4, Margins=None, Background graphics=ON).")
    else:
        print(f"  No Edge/Chrome found automatically. Open {html_path} in any browser and print to PDF (A4, Margins=None, Background graphics=ON).")

    # Optional page-count sanity check
    if pdf_path.exists():
        try:
            from pypdf import PdfReader
            n_pg = len(PdfReader(str(pdf_path)).pages)
            print(f"  PDF page count check -> {n_pg} page(s) {'[OK]' if n_pg == 1 else '[CHECK OVERFLOW!]'}")
        except Exception:
            pass


if __name__ == "__main__":
    main()