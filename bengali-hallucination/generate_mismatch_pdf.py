#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mismatch Analysis: submission vs true labels
Generates a categorized PDF report of all mismatched rows.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import subprocess

# ─── Auto-install missing dependencies ──────────────────────────────────────
def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

try:
    import pandas as pd
except ImportError:
    install("pandas"); import pandas as pd

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, PageBreak, KeepTogether
    )
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
except ImportError:
    install("reportlab")
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, PageBreak, KeepTogether
    )
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT

try:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
except ImportError:
    pass

import os
import re
from pathlib import Path
from datetime import datetime

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE = Path(r"c:\Buet\IUT DATATHONE\bengali-hallucination")
SUBMISSION_CSV  = BASE / "submission (3).csv"
TEST_CSV        = BASE / "test set.csv"
TRUE_CSV        = BASE / "true_level.csv"
OUTPUT_PDF      = BASE / "mismatch_report.pdf"

# ─── Load a Unicode font that supports Bengali ──────────────────────────────
# Priority: project-local NotoSansBengali → system Noto → fallback
FONT_NAME = "NotoSansBengali"
FONT_LOADED = False

# Project-local font (downloaded alongside this script)
_LOCAL_FONT = BASE / "NotoSansBengali-Regular.ttf"

candidate_dirs = [
    str(BASE),                                                              # project folder ← checked first
    r"C:\Windows\Fonts",
    r"C:\Users\Asus\AppData\Local\Microsoft\Windows\Fonts",
    str(Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts"),
]
font_candidates = [
    "NotoSansBengali-Regular.ttf",
    "NotoSansBengali[wdth,wght].ttf",  # variable-font variant name on disk
    "NotoSans-Regular.ttf",
    # Arial / Calibri do NOT support Bengali — intentionally excluded
]

def find_font():
    for d in candidate_dirs:
        for f in font_candidates:
            p = os.path.join(d, f)
            if os.path.isfile(p):
                return p
    return None

font_path = find_font()
if font_path:
    try:
        pdfmetrics.registerFont(TTFont(FONT_NAME, font_path))
        FONT_LOADED = True
        print(f"[OK] Font loaded: {font_path}")
    except Exception as e:
        print(f"[WARN] Could not load font {font_path}: {e}")

if not FONT_LOADED:
    FONT_NAME = "Helvetica"
    print("[WARN] No Bengali-capable font found — Bengali text will not render correctly.")
    print("       Place NotoSansBengali-Regular.ttf in:", BASE)

# ─── Category Classification ─────────────────────────────────────────────────
# Keywords in Bengali (and some English) to classify questions.
# Order matters – first match wins.

CATEGORIES = [
    "With Context",
    "Without Context",
]

TOPIC_CATEGORIES = [
    "Arts, Culture, Media & Sports",
    "Bangla Language & Literature",
    "General Knowledge (GK) & Miscellaneous",
    "Geography, Economy & Environment",
    "History, Biography & Liberation War",
    "Polity, Law & Institutions",
    "Science, Tech & Mathematics",
]

# Bengali keyword patterns for each topic category
TOPIC_PATTERNS = {
    "Bangla Language & Literature": [
        r"ভাবার্থ", r"শাব্দিক অর্থ", r"বাংলা", r"কবিতা", r"উপন্যাস",
        r"সাহিত্য", r"লেখক", r"কবি", r"প্রবাদ", r"বাগধারা", r"ছন্দ",
        r"ব্যাকরণ", r"বিভক্তি", r"সন্ধি", r"সমাস", r"শব্দ", r"ভাষা",
        r"রবীন্দ্র", r"নজরুল", r"জসীম", r"বঙ্কিম", r"মাইকেল",
        r"বিদ্যাসাগর", r"ফররুখ", r"সুনীল", r"হুমায়ূন", r"শরৎচন্দ্র",
        r"অনুবাদ", r"চরণ", r"পংক্তি", r"গল্প", r"নাটক", r"প্রহসন",
        r"বিশেষণ", r"ক্রিয়া", r"বিশেষ্য", r"সর্বনাম", r"অব্যয়",
        r"উপসর্গ", r"প্রত্যয়", r"ধাতু", r"সমার্থক", r"বিপরীত",
        r"অর্থ কী", r"এর অর্থ", r"শব্দের অর্থ",
    ],
    "History, Biography & Liberation War": [
        r"মুক্তিযুদ্ধ", r"স্বাধীনতা", r"১৯৭১", r"মুজিব", r"বঙ্গবন্ধু",
        r"ভাষা আন্দোলন", r"একুশে", r"মুজিবনগর", r"পাকিস্তান",
        r"ব্রিটিশ", r"ইতিহাস", r"যুদ্ধ", r"বিপ্লব", r"আন্দোলন",
        r"সম্রাট", r"মোগল", r"মুঘল", r"সুলতান", r"রাজা", r"রানী",
        r"প্রাচীন", r"মধ্যযুগ", r"ঔপনিবেশিক", r"সিপাহী",
        r"জন্মগ্রহণ", r"মৃত্যুবরণ", r"শপথ গ্রহণ", r"প্রতিষ্ঠা",
        r"তারিখ", r"সাল", r"কত সালে", r"কোন সালে",
        r"বিজয়", r"পরাজয়", r"অভিযান", r"প্রথম বিশ্বযুদ্ধ",
        r"দ্বিতীয় বিশ্বযুদ্ধ", r"জাতীয়তাবাদ", r"মহাত্মা",
        r"নবাব", r"জমিদার", r"বিদ্রোহ", r"ফাঁসি",
        r"শহীদ", r"বীরশ্রেষ্ঠ", r"মুক্তিযোদ্ধা",
    ],
    "Geography, Economy & Environment": [
        r"নদী", r"পর্বত", r"দেশ", r"রাজধানী", r"মহাসাগর",
        r"সমুদ্র", r"দ্বীপ", r"মহাদেশ", r"অবস্থিত", r"ভূগোল",
        r"জলবায়ু", r"আবহাওয়া", r"বন", r"পরিবেশ", r"অর্থনীতি",
        r"জিডিপি", r"মুদ্রা", r"বাণিজ্য", r"রপ্তানি", r"আমদানি",
        r"শিল্প", r"কৃষি", r"উৎপাদন", r"খনিজ", r"তেল",
        r"জেলা", r"বিভাগ", r"উপজেলা", r"সীমান্ত",
        r"উচ্চতা", r"গভীরতা", r"দৈর্ঘ্য", r"আয়তন", r"জনসংখ্যা",
        r"প্রবাহ", r"মালভূমি", r"সমভূমি", r"হাওর", r"বাওড়",
        r"ক্যারেবীয়", r"ভারত মহাসাগর", r"আটলান্টিক", r"প্রশান্ত",
        r"বায়ু", r"ঘূর্ণিঝড়", r"বন্যা", r"খরা",
        r"ইউরোপ", r"আমেরিকা", r"আফ্রিকা", r"এশিয়া",
        r"বাংলাদেশের", r"ভারতের",
    ],
    "Polity, Law & Institutions": [
        r"সংবিধান", r"আইন", r"সংসদ", r"সরকার", r"রাষ্ট্র",
        r"প্রেসিডেন্ট", r"প্রধানমন্ত্রী", r"মন্ত্রী", r"মন্ত্রণালয়",
        r"বিচার", r"আদালত", r"হাইকোর্ট", r"সুপ্রিম কোর্ট",
        r"নির্বাচন", r"ভোট", r"গণতন্ত্র", r"রাজনীতি",
        r"দল", r"সংগঠন", r"প্রতিষ্ঠান", r"কমিশন",
        r"জাতিসংঘ", r"ইউএন", r"বিশ্বব্যাংক", r"আইএমএফ",
        r"চুক্তি", r"সনদ", r"ঘোষণাপত্র", r"অনুচ্ছেদ",
        r"অধ্যাদেশ", r"বিধিমালা", r"ধারা", r"উপধারা",
        r"ওয়ারেন্ট", r"মামলা", r"রায়", r"দণ্ড",
        r"পুলিশ", r"সেনা", r"সামরিক", r"বেসামরিক",
    ],
    "Science, Tech & Mathematics": [
        r"গণিত", r"বিজ্ঞান", r"প্রযুক্তি", r"রসায়ন", r"পদার্থ",
        r"জীববিজ্ঞান", r"চিকিৎসা", r"রোগ", r"ভ্যাকসিন",
        r"কম্পিউটার", r"সফটওয়্যার", r"হার্ডওয়্যার", r"ইন্টারনেট",
        r"গ্রহ", r"নক্ষত্র", r"সৌরজগৎ", r"মহাকাশ", r"পৃথিবী",
        r"সমীকরণ", r"সংখ্যা", r"গুণিতক", r"ভাজক", r"বর্গ",
        r"ত্রিকোণ", r"বৃত্ত", r"জ্যামিতি", r"বীজগণিত", r"ক্যালকুলাস",
        r"পরিসংখ্যান", r"সম্ভাবনা", r"অনুপাত", r"শতকরা",
        r"তাপমাত্রা", r"চাপ", r"বেগ", r"ত্বরণ", r"শক্তি",
        r"ইলেকট্রন", r"প্রোটন", r"পরমাণু", r"অণু",
        r"জিন", r"ডিএনএ", r"ক্রোমোজোম", r"কোষ",
        r"ওষুধ", r"অ্যান্টিবায়োটিক",
        r"সফ্টওয়্যার", r"অ্যাপ", r"প্রোগ্রাম", r"কোড",
        r"কতটি", r"কত ভাগ", r"কত গুণ", r"কত মিটার",
        r"\d+\s*\+\s*\d+", r"\d+\s*×\s*\d+",
        r"দুই অঙ্ক", r"তিন অঙ্ক", r"অঙ্কদ্বয়",
        r"ল.সা.গু", r"গ.সা.গু", r"বিয়োগফল", r"যোগফল", r"গুণফল", r"ভাগফল",
    ],
    "Arts, Culture, Media & Sports": [
        r"চলচ্চিত্র", r"সিনেমা", r"ছবি", r"চলচ্চিত্র পরিচালক",
        r"সংগীত", r"গান", r"গায়ক", r"গায়িকা", r"শিল্পী",
        r"খেলা", r"ক্রিকেট", r"ফুটবল", r"অলিম্পিক", r"খেলোয়াড়",
        r"পুরস্কার", r"একাডেমি", r"মিডিয়া", r"সংবাদপত্র", r"টেলিভিশন",
        r"চিত্রকলা", r"ভাস্কর্য", r"স্থাপত্য", r"স্মৃতিসৌধ",
        r"উৎসব", r"পহেলা বৈশাখ", r"ঈদ", r"পূজা",
        r"নাটক", r"নৃত্য", r"যাত্রা",
        r"টুর্নামেন্ট", r"বিশ্বকাপ", r"চ্যাম্পিয়ন",
        r"অভিনেতা", r"অভিনেত্রী", r"পরিচালক", r"প্রযোজক",
        r"পত্রিকা", r"ম্যাগাজিন", r"রেডিও",
    ],
}

def classify_topic(prompt_bn, context):
    text = str(prompt_bn) + " " + str(context)
    scores = {cat: 0 for cat in TOPIC_PATTERNS}
    for cat, patterns in TOPIC_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, text):
                scores[cat] += 1
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "General Knowledge (GK) & Miscellaneous"
    return best

# ─── Load Data ───────────────────────────────────────────────────────────────
print("Loading data...")
sub_df  = pd.read_csv(SUBMISSION_CSV)
test_df = pd.read_csv(TEST_CSV)
true_df = pd.read_csv(TRUE_CSV)

print(f"  submission : {len(sub_df)} rows")
print(f"  test set   : {len(test_df)} rows")
print(f"  true labels: {len(true_df)} rows")

# Rename to avoid collision
sub_df  = sub_df.rename(columns={"label": "predicted"})
true_df = true_df.rename(columns={"label": "true"})

# Merge
merged = test_df.merge(sub_df, on="id").merge(true_df, on="id")
print(f"  merged: {len(merged)} rows")

# ─── Filter Mismatches ───────────────────────────────────────────────────────
mismatches = merged[merged["predicted"] != merged["true"]].copy()
print(f"  mismatches : {len(mismatches)} rows")

# ─── Classify context type ───────────────────────────────────────────────────
def has_context(ctx):
    if pd.isna(ctx):
        return False
    return str(ctx).strip() not in ("", "[NULL]", "nan", "NaN", "None")

mismatches["context_type"] = mismatches["context"].apply(
    lambda x: "With Context" if has_context(x) else "Without Context"
)

# ─── Classify topic ──────────────────────────────────────────────────────────
mismatches["topic"] = mismatches.apply(
    lambda r: classify_topic(r["prompt_bn"], r["context"]), axis=1
)

label_map = {1: "Faithful (1)", 0: "Hallucinated (0)"}

# ─── Build PDF ───────────────────────────────────────────────────────────────
print("Building PDF...")

doc = SimpleDocTemplate(
    str(OUTPUT_PDF),
    pagesize=A4,
    rightMargin=1.8*cm,
    leftMargin=1.8*cm,
    topMargin=2*cm,
    bottomMargin=2*cm,
)

W, H = A4
CONTENT_W = W - 3.6*cm

# Styles
styles = getSampleStyleSheet()

def sty(name, parent="Normal", **kw):
    kw.setdefault("fontName", FONT_NAME)
    return ParagraphStyle(name, parent=styles[parent], **kw)

title_style    = sty("Title2",    fontSize=20, spaceAfter=6,  spaceBefore=0, leading=26, textColor=colors.HexColor("#1a1a2e"), alignment=TA_CENTER)
subtitle_style = sty("Subtitle2", fontSize=11, spaceAfter=4,  spaceBefore=0, leading=16, textColor=colors.HexColor("#4a4a6a"), alignment=TA_CENTER)
meta_style     = sty("Meta",      fontSize=9,  spaceAfter=2,  spaceBefore=0, leading=13, textColor=colors.HexColor("#6a6a8a"), alignment=TA_CENTER)
h1_style       = sty("H1",        fontSize=15, spaceAfter=6,  spaceBefore=14, leading=20, textColor=colors.HexColor("#ffffff"), alignment=TA_LEFT)
h2_style       = sty("H2",        fontSize=12, spaceAfter=4,  spaceBefore=10, leading=16, textColor=colors.HexColor("#1a1a2e"), alignment=TA_LEFT)
body_style     = sty("Body2",     fontSize=9,  spaceAfter=2,  spaceBefore=0,  leading=14, textColor=colors.HexColor("#2a2a3e"), alignment=TA_LEFT)
tag_pred_style = sty("TagPred",   fontSize=8.5, spaceAfter=0, spaceBefore=0, leading=12, textColor=colors.HexColor("#b94040"), alignment=TA_LEFT)
tag_true_style = sty("TagTrue",   fontSize=8.5, spaceAfter=0, spaceBefore=0, leading=12, textColor=colors.HexColor("#2e6e2e"), alignment=TA_LEFT)
id_style       = sty("ID",        fontSize=8,  spaceAfter=0,  spaceBefore=0,  leading=11, textColor=colors.HexColor("#6a6aaa"), alignment=TA_LEFT)
toc_style      = sty("TOC",       fontSize=10, spaceAfter=3,  spaceBefore=2,  leading=14, textColor=colors.HexColor("#2a2a6e"), alignment=TA_LEFT)
toc_sub_style  = sty("TOCSub",    fontSize=9,  spaceAfter=1,  spaceBefore=0,  leading=13, textColor=colors.HexColor("#4a4a8e"), alignment=TA_LEFT)
summary_style  = sty("Summary",   fontSize=9,  spaceAfter=2,  spaceBefore=0,  leading=14, textColor=colors.HexColor("#333355"), alignment=TA_LEFT)

ACCENT1 = colors.HexColor("#1a1a2e")
ACCENT2 = colors.HexColor("#16213e")
ACCENT3 = colors.HexColor("#0f3460")
STRIP1  = colors.HexColor("#e8eaf6")
STRIP2  = colors.HexColor("#f3f4fc")
RED_BG  = colors.HexColor("#fdecea")
GREEN_BG= colors.HexColor("#e8f5e9")
BORDER  = colors.HexColor("#9fa8da")

story = []

# ── Cover / Title Page ──────────────────────────────────────────────────────
story.append(Spacer(1, 2.5*cm))
story.append(Paragraph("Bangla Hallucination Detection", title_style))
story.append(Spacer(1, 0.3*cm))
story.append(Paragraph("Mismatch Analysis Report", sty("TitleSub", fontSize=14, alignment=TA_CENTER, textColor=colors.HexColor("#3a3a6e"), spaceAfter=8)))
story.append(HRFlowable(width=CONTENT_W, thickness=2, color=ACCENT3, spaceAfter=6, spaceBefore=2))
story.append(Spacer(1, 0.3*cm))

total_q  = len(merged)
total_mm = len(mismatches)
acc = (total_q - total_mm) / total_q * 100

summary_data = [
    ["Total Questions", str(total_q)],
    ["Total Mismatches", str(total_mm)],
    ["Accuracy", f"{acc:.2f}%"],
    ["Mismatch Rate", f"{100-acc:.2f}%"],
    ["Generated", datetime.now().strftime("%Y-%m-%d %H:%M")],
]
sum_table = Table(summary_data, colWidths=[5.5*cm, 4.5*cm])
sum_table.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (0,-1), ACCENT3),
    ("TEXTCOLOR",  (0,0), (0,-1), colors.white),
    ("BACKGROUND", (1,0), (1,-1), STRIP2),
    ("FONT",       (0,0), (-1,-1), FONT_NAME, 10),
    ("FONTNAME",   (0,0), (-1,-1), FONT_NAME),
    ("ALIGN",      (0,0), (-1,-1), "CENTER"),
    ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
    ("ROWBACKGROUNDS", (1,0), (1,-1), [colors.white, STRIP1]),
    ("GRID",       (0,0), (-1,-1), 0.5, BORDER),
    ("ROUNDEDCORNERS", [4]),
    ("TOPPADDING", (0,0), (-1,-1), 7),
    ("BOTTOMPADDING", (0,0), (-1,-1), 7),
]))
story.append(sum_table)
story.append(Spacer(1, 1*cm))

# ── Summary by Context Type ──────────────────────────────────────────────────
story.append(HRFlowable(width=CONTENT_W, thickness=1, color=BORDER, spaceAfter=4))
story.append(Paragraph("Mismatches by Context Type", h2_style))

ctx_counts = mismatches["context_type"].value_counts()
ctx_data = [["Context Type", "Mismatches", "% of Total Mismatches"]]
for ct in ["With Context", "Without Context"]:
    cnt = ctx_counts.get(ct, 0)
    pct = f"{cnt/total_mm*100:.1f}%" if total_mm > 0 else "0%"
    ctx_data.append([ct, str(cnt), pct])

ctx_table = Table(ctx_data, colWidths=[6*cm, 3.5*cm, 5*cm])
ctx_table.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), ACCENT3),
    ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
    ("FONT",       (0,0), (-1,-1), FONT_NAME, 9),
    ("FONTNAME",   (0,0), (-1,-1), FONT_NAME),
    ("ALIGN",      (1,0), (-1,-1), "CENTER"),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, STRIP1]),
    ("GRID",       (0,0), (-1,-1), 0.5, BORDER),
    ("TOPPADDING", (0,0), (-1,-1), 6),
    ("BOTTOMPADDING", (0,0), (-1,-1), 6),
]))
story.append(ctx_table)
story.append(Spacer(1, 0.5*cm))

# ── Summary by Topic ────────────────────────────────────────────────────────
story.append(HRFlowable(width=CONTENT_W, thickness=1, color=BORDER, spaceAfter=4))
story.append(Paragraph("Mismatches by Topic Category", h2_style))

topic_counts = mismatches["topic"].value_counts()
topic_data = [["Topic Category", "Mismatches", "% of Total"]]
for tc in TOPIC_CATEGORIES:
    cnt = topic_counts.get(tc, 0)
    pct = f"{cnt/total_mm*100:.1f}%" if total_mm > 0 else "0%"
    topic_data.append([tc, str(cnt), pct])

topic_table = Table(topic_data, colWidths=[9.5*cm, 2.5*cm, 2.5*cm])
topic_table.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), ACCENT3),
    ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
    ("FONT",       (0,0), (-1,-1), FONT_NAME, 9),
    ("FONTNAME",   (0,0), (-1,-1), FONT_NAME),
    ("ALIGN",      (1,0), (-1,-1), "CENTER"),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, STRIP1]),
    ("GRID",       (0,0), (-1,-1), 0.5, BORDER),
    ("TOPPADDING", (0,0), (-1,-1), 6),
    ("BOTTOMPADDING", (0,0), (-1,-1), 6),
]))
story.append(topic_table)
story.append(PageBreak())

# ── Detailed Mismatches by Context Type → Topic ─────────────────────────────
def colored_bg_para(text, style, bg_color, pad=4):
    """Wrap a paragraph in a single-cell table with a background color."""
    t = Table([[Paragraph(text, style)]], colWidths=[CONTENT_W - 1.4*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), bg_color),
        ("TOPPADDING", (0,0), (-1,-1), pad),
        ("BOTTOMPADDING", (0,0), (-1,-1), pad),
        ("LEFTPADDING", (0,0), (-1,-1), 8),
        ("RIGHTPADDING", (0,0), (-1,-1), 8),
        ("ROUNDEDCORNERS", [3]),
    ]))
    return t

ctx_order = ["With Context", "Without Context"]

for ctx_type in ctx_order:
    ctx_group = mismatches[mismatches["context_type"] == ctx_type]
    if ctx_group.empty:
        continue

    # ── Context-type header ──────────────────────────────────────────────────
    header_bg = ACCENT2 if ctx_type == "With Context" else ACCENT1
    ctx_header_table = Table(
        [[Paragraph(f"{'🔗' if ctx_type=='With Context' else '📝'}  {ctx_type}  —  {len(ctx_group)} Mismatches", h1_style)]],
        colWidths=[CONTENT_W]
    )
    ctx_header_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), header_bg),
        ("TOPPADDING", (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ("LEFTPADDING", (0,0), (-1,-1), 10),
        ("ROUNDEDCORNERS", [4]),
    ]))
    story.append(ctx_header_table)
    story.append(Spacer(1, 0.4*cm))

    for topic in TOPIC_CATEGORIES:
        topic_group = ctx_group[ctx_group["topic"] == topic]
        if topic_group.empty:
            continue

        # Topic sub-header
        story.append(Paragraph(f"▸ {topic}  ({len(topic_group)} mismatches)", h2_style))
        story.append(HRFlowable(width=CONTENT_W, thickness=0.5, color=BORDER, spaceAfter=4))

        for _, row in topic_group.iterrows():
            qid      = int(row["id"])
            question = str(row["prompt_bn"])
            response = str(row["response_bn"])
            pred_lbl = label_map.get(int(row["predicted"]), str(row["predicted"]))
            true_lbl = label_map.get(int(row["true"]),      str(row["true"]))

            # Build a card-like block
            card_rows = []

            # Row 1: Question ID tag
            card_rows.append([
                Paragraph(f"ID: {qid}", id_style),
            ])

            # Row 2: Question text
            card_rows.append([
                Paragraph(f"<b>Q:</b> {question}", body_style),
            ])

            # Row 3: Response text
            card_rows.append([
                Paragraph(f"<b>Response:</b> {response}", body_style),
            ])

            # Row 4: Labels
            card_rows.append([
                Paragraph(
                    f"<b>Predicted:</b> <font color='#b94040'>{pred_lbl}</font>"
                    f"&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;"
                    f"<b>Actual:</b> <font color='#2e6e2e'>{true_lbl}</font>",
                    body_style
                ),
            ])

            card = Table(card_rows, colWidths=[CONTENT_W - 1*cm])
            card.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (0,0), STRIP1),
                ("BACKGROUND", (0,1), (0,1), colors.white),
                ("BACKGROUND", (0,2), (0,2), STRIP2),
                ("BACKGROUND", (0,3), (0,3), colors.white),
                ("TOPPADDING",    (0,0), (-1,-1), 4),
                ("BOTTOMPADDING", (0,0), (-1,-1), 4),
                ("LEFTPADDING",   (0,0), (-1,-1), 8),
                ("RIGHTPADDING",  (0,0), (-1,-1), 8),
                ("BOX",    (0,0), (-1,-1), 0.8, BORDER),
                ("LINEBELOW", (0,0), (0,0), 0.3, BORDER),
                ("LINEBELOW", (0,1), (0,1), 0.3, colors.HexColor("#ddddee")),
                ("LINEBELOW", (0,2), (0,2), 0.3, colors.HexColor("#ddddee")),
                ("ROUNDEDCORNERS", [4]),
            ]))

            story.append(KeepTogether([card, Spacer(1, 0.2*cm)]))

        story.append(Spacer(1, 0.3*cm))

    story.append(PageBreak())

# ── Build Doc ────────────────────────────────────────────────────────────────
def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont(FONT_NAME, 8)
    canvas.setFillColor(colors.HexColor("#9090b0"))
    canvas.drawCentredString(W/2, 1.2*cm, f"Page {doc.page}  |  Bangla Hallucination Detection — Mismatch Report")
    canvas.restoreState()

doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print(f"\n✅ PDF generated: {OUTPUT_PDF}")
print(f"   Total mismatches: {total_mm} / {total_q}")
