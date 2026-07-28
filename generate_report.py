"""Generate the full Churn Pipeline technical report as a Word document."""
from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import copy

doc = Document()

# ── Page margins ────────────────────────────────────────────────────────────
section = doc.sections[0]
section.top_margin    = Cm(2.5)
section.bottom_margin = Cm(2.5)
section.left_margin   = Cm(2.8)
section.right_margin  = Cm(2.8)

# ── Helpers ─────────────────────────────────────────────────────────────────
def set_font(run, size=11, bold=False, italic=False, color=None, name="Calibri"):
    run.font.name  = name
    run.font.size  = Pt(size)
    run.bold       = bold
    run.italic     = italic
    if color:
        run.font.color.rgb = RGBColor(*color)

def h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after  = Pt(6)
    run = p.add_run(text)
    set_font(run, size=20, bold=True, color=(31, 73, 125), name="Calibri Light")
    # bottom border
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "1F497D")
    pBdr.append(bottom)
    pPr.append(pBdr)
    return p

def h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after  = Pt(4)
    run = p.add_run(text)
    set_font(run, size=14, bold=True, color=(68, 114, 196))
    return p

def h3(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after  = Pt(2)
    run = p.add_run(text)
    set_font(run, size=12, bold=True, color=(0, 70, 127))
    return p

def body(text, indent=0):
    p = doc.add_paragraph()
    p.paragraph_format.space_after  = Pt(5)
    p.paragraph_format.left_indent  = Cm(indent)
    run = p.add_run(text)
    set_font(run, size=11)
    return p

def bullet(text, level=0):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent  = Cm(0.6 + level * 0.6)
    p.paragraph_format.space_after  = Pt(3)
    run = p.add_run(text)
    set_font(run, size=11)
    return p

def code_block(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after  = Pt(4)
    p.paragraph_format.left_indent  = Cm(0.8)
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), "F2F2F2")
    p._p.get_or_add_pPr().append(shading)
    run = p.add_run(text)
    set_font(run, size=9.5, name="Courier New", color=(30, 30, 30))
    return p

def mixed(parts):
    """parts = list of (text, bold, italic, color, name)"""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    for text, bold, italic, color, name in parts:
        run = p.add_run(text)
        set_font(run, size=11, bold=bold, italic=italic, color=color, name=name)
    return p

def add_table(headers, rows, col_widths=None):
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = "Table Grid"
    # header row
    hdr = t.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        shading = OxmlElement("w:shd")
        shading.set(qn("w:val"), "clear")
        shading.set(qn("w:color"), "auto")
        shading.set(qn("w:fill"), "1F497D")
        cell._tc.get_or_add_tcPr().append(shading)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(h)
        set_font(run, size=10, bold=True, color=(255, 255, 255))
    # data rows
    for ri, row in enumerate(rows):
        tr = t.rows[ri + 1]
        fill = "FFFFFF" if ri % 2 == 0 else "EAF0FB"
        for ci, val in enumerate(row):
            cell = tr.cells[ci]
            shading = OxmlElement("w:shd")
            shading.set(qn("w:val"), "clear")
            shading.set(qn("w:color"), "auto")
            shading.set(qn("w:fill"), fill)
            cell._tc.get_or_add_tcPr().append(shading)
            p = cell.paragraphs[0]
            run = p.add_run(str(val))
            set_font(run, size=10)
    if col_widths:
        for ci, w in enumerate(col_widths):
            for row in t.rows:
                row.cells[ci].width = Cm(w)
    doc.add_paragraph()
    return t

# ════════════════════════════════════════════════════════════════════════════
#  COVER PAGE
# ════════════════════════════════════════════════════════════════════════════
p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(60)
p.paragraph_format.space_after  = Pt(4)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("CHURN-PIPELINE")
set_font(run, size=36, bold=True, color=(31, 73, 125), name="Calibri Light")

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(2)
run = p.add_run("Technical Code Report")
set_font(run, size=22, italic=True, color=(68, 114, 196))

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(50)
run = p.add_run("Production Customer Churn ML Pipeline — ATB Bank")
set_font(run, size=13, color=(100, 100, 100))

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("Generated: 2026-06-28")
set_font(run, size=11, color=(120, 120, 120))

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — PROJECT OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
h1("1. Project Overview")

body(
    "The churn-pipeline is a production-grade Machine Learning system built for ATB Bank (Banque Tunisienne). "
    "Its mission is to predict which customers are likely to churn (close their accounts or become inactive), "
    "so the bank can proactively reach out with retention offers before losing them."
)
body(
    "It operationalizes an experimentation notebook (Étape 4 – Expérimentation ML) into a reproducible, "
    "scheduled, and auditable pipeline. Every run is timestamped, immutable, and versioned in a model "
    "registry — so the bank can always answer: which model scored which customer on which date, and with what data."
)

h2("1.1 What the pipeline does")
body("A single training command (churn-pipeline train --as-of 2026-06-01) executes seven sequential stages:")
for item in [
    "1. Extract — Pull a point-in-time customer snapshot from the analytics database",
    "2. Validate — Run a leakage gate and data quality checklist",
    "3. Preprocess — Encode categoricals, impute numerics, freeze column order",
    "4. Train — Fit LightGBM with stratified splits and early stopping",
    "5. Threshold + Evaluate — Find the cost-optimal decision threshold, compute AUC/KS/Gini/F1",
    "6. Calibrate — Isotonic calibration so scores are true probabilities",
    "7. Register — Save model artifacts and advance the production pointer",
]:
    bullet(item)

h2("1.2 Technology Stack")
add_table(
    ["Component", "Technology", "Version"],
    [
        ["Language",         "Python",        "≥ 3.10"],
        ["ML Model (prod)",  "LightGBM",      "≥ 4.0"],
        ["ML Model (CI)",    "scikit-learn RandomForest", "≥ 1.3"],
        ["Data wrangling",   "pandas + numpy", "≥ 2.0 / 1.24"],
        ["Serialization",    "joblib",        "≥ 1.3"],
        ["Database ORM",     "SQLAlchemy",    "≥ 2.0"],
        ["Config",           "PyYAML",        "≥ 6.0"],
        ["Testing",          "pytest",        "≥ 7.4"],
        ["Container",        "Docker",        "—"],
    ],
    col_widths=[5, 7, 3]
)

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — ARCHITECTURE
# ════════════════════════════════════════════════════════════════════════════
h1("2. Architecture")

body(
    "The pipeline sits between the ETL (which feeds raw customer data into the analytics database) "
    "and the business (which consumes churn scores to drive retention campaigns)."
)

h2("2.1 Data Flow")
code_block(
    "ETL\n"
    "  ↓\n"
    "analytics.customer_features   (one row per customer per snapshot date)\n"
    "  ↓\n"
    "churn-pipeline train\n"
    "  ├─ extract → validate → preprocess → train → threshold → calibrate → register\n"
    "  └─ score → analytics.churn_scores\n"
    "  ↓\n"
    "model_registry/\n"
    "  runs/\n"
    "    2026-06-01__20260601T030000Z/\n"
    "      model.joblib\n"
    "      preprocessor.joblib\n"
    "      manifest.json\n"
    "  latest.json   ← production pointer"
)

h2("2.2 Key Design Principles")
principles = [
    ("Schema is the contract",
     "schema.py is the single source of truth for all 26 features, the target, "
     "the leakage blocklist, and the risk tiers. Nothing in the pipeline hardcodes feature names."),
    ("Swappable data source",
     "A DataSource abstract interface has two implementations: SqlAnalyticsSource for production "
     "and InMemorySource for tests. The pipeline never directly queries a database."),
    ("Swappable model backend",
     "The model factory maps 'lightgbm' (production) or 'random_forest' (CI/local) to an estimator. "
     "Adding a new backend is purely additive."),
    ("Immutable versioned runs",
     "Every training run is keyed by run_id = {as_of}__{UTC-timestamp}Z and never overwritten. "
     "Only latest.json moves. Rollback = repoint latest.json."),
    ("Business-cost threshold",
     "The decision cutoff minimises expected TND cost (FP × 50 + FN × 500), not accuracy. "
     "Missing a churner is 10× more expensive than a false alarm."),
]
for name, desc in principles:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.left_indent = Cm(0.4)
    r1 = p.add_run(f"• {name}: ")
    set_font(r1, size=11, bold=True, color=(31, 73, 125))
    r2 = p.add_run(desc)
    set_font(r2, size=11)

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — FILE-BY-FILE CODE WALKTHROUGH
# ════════════════════════════════════════════════════════════════════════════
h1("3. File-by-File Code Walkthrough")

# ── 3.1 schema.py ────────────────────────────────────────────────────────
h2("3.1  schema.py — The Data Contract")
body(
    "Location: src/churn_pipeline/schema.py\n"
    "This file has no logic — it is pure data. It defines everything the model consumes and produces."
)
h3("What it defines:")
add_table(
    ["Constant", "Value", "Purpose"],
    [
        ["ID_COLUMN",       "CUSTOMER_NO",                    "Primary key — identifies each customer"],
        ["TARGET",          "CHURN",                          "Label: 1 = churned, 0 = active"],
        ["FEATURES_NUM",    "22 column names",               "Numeric inputs to the model (AGE, SALARY, …)"],
        ["FEATURES_CAT",    "4 column names",                "Categorical inputs (NATURE_CLIENT, MARITAL_STATUS, …)"],
        ["ALL_FEATURES",    "FEATURES_NUM + FEATURES_CAT",   "Full ordered feature list — 26 columns"],
        ["LEAKY_FEATURES",  "5 column names",                "Columns that must NEVER be model inputs (leakage)"],
        ["UNKNOWN_CATEGORY","INCONNU",                        "Placeholder for unseen categorical values at score time"],
        ["RISK_TIERS",      "4 tiers + thresholds",          "Maps probability → business label (CRITIQUE/ELEVE/MOYEN/FAIBLE)"],
    ],
    col_widths=[4, 5, 7.5]
)
h3("Leakage Blocklist — Why these 5 columns are banned:")
add_table(
    ["Column", "Why it leaks"],
    [
        ["FLAG_INACTIF_6M",   "This IS the behavioural-churn label — using it is circular"],
        ["FLAG_INACTIF_3M",   "Partial leakage of the same label"],
        ["JOURS_INACTIVITE",  "Raw component that defines the label"],
        ["NB_COMPTES_ACTIFS", "= 0 defines real churn"],
        ["NB_COMPTES_FERMES", "= NB_COMPTES_TOTAL − NB_COMPTES_ACTIFS, perfectly correlated"],
    ],
    col_widths=[5, 11.5]
)
body("If any of these appear in the input data after an upstream ETL change, the validation gate aborts the run immediately — before any model is trained.")

h3("Risk Tiers:")
add_table(
    ["Tier", "Probability ≥", "Meaning"],
    [
        ["CRITIQUE", "0.70", "Highest risk — immediate intervention required"],
        ["ELEVE",    "0.50", "High risk — priority outreach"],
        ["MOYEN",    "0.30", "Medium risk — monitor and schedule contact"],
        ["FAIBLE",   "0.00", "Low risk — no action needed"],
    ],
    col_widths=[4, 4, 8.5]
)

# ── 3.2 config.py ────────────────────────────────────────────────────────
h2("3.2  config.py — Configuration Loading")
body("Location: src/churn_pipeline/config.py")
body(
    "All pipeline settings are typed Python dataclasses. They are populated from config/config.yaml "
    "which uses ${VAR:-default} syntax for environment variable interpolation. No secrets live in the file."
)
h3("Configuration sections:")
add_table(
    ["Dataclass", "Key Fields", "Purpose"],
    [
        ["DatabaseConfig",    "url, source_table, output_table",               "Analytics DB connection"],
        ["SplitConfig",       "test_size=0.20, calibration_size=0.15",         "Train/test/calibration split ratios"],
        ["ModelConfig",       "backend='lightgbm', early_stopping_rounds=50",  "Model backend and hyperparameters"],
        ["ThresholdConfig",   "strategy='cost', cost_fp=50, cost_fn=500",      "Decision threshold strategy and business costs"],
        ["CalibrationConfig", "enabled=True, method='isotonic'",               "Probability calibration settings"],
        ["RegistryConfig",    "base_dir='./model_registry'",                   "Where versioned runs are stored"],
        ["ScoringConfig",     "write_to_db=False, write_to_file=True",         "Score output destinations"],
    ],
    col_widths=[4, 6.5, 6]
)
h3("How environment interpolation works:")
code_block(
    "# In config.yaml:\n"
    "database:\n"
    "  url: \"${CHURN_DB_URL:-sqlite:///./analytics.db}\"\n\n"
    "# At runtime, the loader replaces ${CHURN_DB_URL:-default} with:\n"
    "#   - the value of the env var CHURN_DB_URL if it is set\n"
    "#   - the default 'sqlite:///./analytics.db' if it is not"
)

# ── 3.3 exceptions.py ───────────────────────────────────────────────────
h2("3.3  exceptions.py — Error Hierarchy")
body("Location: src/churn_pipeline/exceptions.py")
body(
    "Typed exceptions let a scheduler distinguish a data problem (which should block model promotion) "
    "from an infrastructure problem (which is usually retryable)."
)
add_table(
    ["Exception", "When raised"],
    [
        ["ChurnPipelineError",  "Base class for all pipeline errors"],
        ["ConfigError",         "Config file missing, env var not set, malformed YAML"],
        ["DataExtractionError", "Database unreachable, snapshot query fails, zero rows returned"],
        ["DataValidationError", "Required columns missing, target not binary, fatal checks fail"],
        ["LeakageError",        "A blocklisted column is present in the input (subclass of DataValidationError)"],
        ["TrainingError",       "Single-class split, preprocessor called before fit, unknown backend"],
        ["RegistryError",       "Run directory already exists, latest.json missing, run directory not found"],
    ],
    col_widths=[5, 11.5]
)

doc.add_page_break()

# ── 3.4 data/sources.py ─────────────────────────────────────────────────
h2("3.4  data/sources.py — Data Source Interface")
body("Location: src/churn_pipeline/data/sources.py")
body(
    "Defines the DataSource abstract base class and its two concrete implementations. "
    "The pipeline only depends on the interface — never on the implementation — so the "
    "data layer is fully swappable."
)
h3("DataSource (abstract interface):")
code_block(
    "class DataSource(ABC):\n"
    "    def available_snapshots(self) -> list[date]: ...\n"
    "    def read_snapshot(self, snapshot: date) -> pd.DataFrame: ..."
)
h3("SqlAnalyticsSource — Production Implementation:")
body(
    "Reads from any SQLAlchemy-compatible database (PostgreSQL in production, SQLite locally). "
    "The SQLAlchemy import is deferred inside the class so the rest of the package never requires "
    "a database driver to be installed (important for tests)."
)
bullet("available_snapshots(): runs SELECT DISTINCT snapshot_date ... ORDER BY snapshot_date ASC")
bullet("read_snapshot(date): runs SELECT * ... WHERE snapshot_date = :snap — returns one snapshot's rows")
bullet("Uses connection pooling with pool_pre_ping=True to handle stale connections")

h3("InMemorySource — Test/Local Implementation:")
body("Backed by a pandas DataFrame passed at construction time. No database required.")
bullet("available_snapshots(): returns sorted unique dates from the dataframe")
bullet("read_snapshot(date): filters the dataframe by snapshot_date")
bullet("Used by all unit tests — the full pipeline runs in CI without any database")

# ── 3.5 data/extract.py ─────────────────────────────────────────────────
h2("3.5  data/extract.py — Point-in-Time Snapshot Extraction")
body("Location: src/churn_pipeline/data/extract.py")
body(
    "Turns a loose --as-of request into a concrete, reproducible snapshot date. "
    "This is critical for production reliability: if the ETL lands a day late, the pipeline "
    "still finds the most recent valid snapshot rather than failing."
)
h3("resolve_snapshot_date(source, requested) — The resolution logic:")
add_table(
    ["Input", "Resolution"],
    [
        ["requested = None",   "Use the most recent available snapshot"],
        ["requested = a date", "Use the latest snapshot on or before that date"],
        ["No snapshot ≤ requested", "Raise DataExtractionError"],
        ["No snapshots at all", "Raise DataExtractionError"],
    ],
    col_widths=[5, 11.5]
)
h3("extract_snapshot(source, requested) — Convenience wrapper:")
code_block(
    "def extract_snapshot(source, requested):\n"
    "    as_of = resolve_snapshot_date(source, requested)  # resolve date\n"
    "    frame = source.read_snapshot(as_of)              # pull data\n"
    "    if frame.empty:\n"
    "        raise DataExtractionError(...)               # guard against empty result\n"
    "    return Snapshot(as_of=as_of, requested=requested, frame=frame)"
)
body("The Snapshot dataclass carries: as_of (actual date used), requested (what was asked for), frame (the raw DataFrame), n_rows (property).")

doc.add_page_break()

# ── 3.6 validation/checks.py ────────────────────────────────────────────
h2("3.6  validation/checks.py — Data Validation Gate")
body("Location: src/churn_pipeline/validation/checks.py")
body(
    "The validation gate runs right after extraction and before any preprocessing. "
    "It has two tiers of checks: fatal (abort the run) and warnings (log but continue)."
)
h3("Check inventory:")
add_table(
    ["Check Name", "Fatal?", "What it tests"],
    [
        ["anti_leakage",            "YES", "No blocklisted column is present in the input frame"],
        ["required_columns_present","YES", "All 26 features + CHURN + CUSTOMER_NO are present"],
        ["target_is_binary",        "YES", "CHURN contains only 0 and 1 (no other values)"],
        ["target_no_nulls",         "YES", "CHURN has no missing values"],
        ["churn_rate_in_band",      "NO",  "Churn rate is between 5% and 40% (flags drift)"],
        ["features_no_nulls",       "NO",  "No nulls in the 26 feature columns (will be imputed)"],
        ["row_count_min",           "NO",  "Snapshot has at least 50,000 rows"],
        ["range_AGE",               "NO",  "All AGE values ≥ 18"],
        ["range_SCORE_KYC_NUM",     "NO",  "SCORE_KYC_NUM is between 0 and 5"],
        ["range_NB_COMPTES_TOTAL",  "NO",  "NB_COMPTES_TOTAL ≥ 0"],
    ],
    col_widths=[5.5, 2, 9]
)
h3("Result structure:")
body("Each check produces a CheckResult(name, passed, detail, fatal). All results are bundled into a ValidationReport which is saved in the run manifest — so every run's data quality is permanently recorded.")

# ── 3.7 features/preprocessing.py ───────────────────────────────────────
h2("3.7  features/preprocessing.py — ChurnPreprocessor")
body("Location: src/churn_pipeline/features/preprocessing.py")
body(
    "A single, persistable preprocessing object that transforms raw customer data into the "
    "numeric matrix the model expects. It is fit on the training split only, then serialized "
    "to the registry — the exact same object is reused for every future scoring run."
)
h3("Why fitting on training data only matters:")
body(
    "If the preprocessor were fit on all data (including test/calibration), the imputation medians "
    "and category vocabularies would contain information from the test set, leaking future information "
    "into the model evaluation. Fitting on train only prevents this."
)
h3("fit(df) — Learning phase:")
add_table(
    ["Feature type", "What is learned"],
    [
        ["Categorical (4 columns)", "Vocabulary dict: category string → integer code. INCONNU is always code 0 — reserved for unseen values."],
        ["Numeric (22 columns)",    "Median per column (used for imputation). NaN median → 0.0 (safe fallback)."],
    ],
    col_widths=[5, 11.5]
)
h3("transform(df) — Transformation phase:")
bullet("Numeric columns: cast to numeric, fill NaN with the learned median")
bullet("Categorical columns: map string → integer code; anything not in the vocabulary → INCONNU (code 0)")
bullet("Column order is always frozen to ALL_FEATURES order — protects against the database changing its SELECT * ordering")
bullet("After transform, asserts zero NaN remain — raises TrainingError if any persist")
h3("Key production hardening:")
code_block(
    "# Unseen category at score time:\n"
    "# New nationality 'MA' not in training vocab → maps to INCONNU (code 0)\n"
    "# rather than raising KeyError or producing a novel integer code\n\n"
    "# Frozen column order:\n"
    "out = out[self.all_features]  # always in schema.ALL_FEATURES order"
)

doc.add_page_break()

# ── 3.8 models/factory.py ───────────────────────────────────────────────
h2("3.8  models/factory.py — Model Factory")
body("Location: src/churn_pipeline/models/factory.py")
body("Maps a backend name to an unfitted estimator. Centralizing construction here means the rest of the pipeline treats the model as an opaque predict_proba provider.")
h3("LightGBM — Production backend (hyperparameters from notebook):")
add_table(
    ["Hyperparameter", "Value", "Purpose"],
    [
        ["n_estimators",      "2000",  "Maximum number of trees"],
        ["max_depth",         "7",     "Controls tree complexity"],
        ["num_leaves",        "63",    "2^max_depth - 1: standard for depth=7"],
        ["learning_rate",     "0.02",  "Small rate for better generalization"],
        ["subsample",         "0.8",   "80% of rows per tree (bagging)"],
        ["colsample_bytree",  "0.8",   "80% of features per tree"],
        ["min_child_samples", "50",    "Minimum 50 samples per leaf (regularization)"],
        ["reg_alpha",         "0.1",   "L1 regularization"],
        ["reg_lambda",        "0.1",   "L2 regularization"],
        ["is_unbalance",      "True",  "Automatic class reweighting for the minority churn class"],
    ],
    col_widths=[5, 2.5, 9]
)
h3("RandomForest — CI/local fallback:")
body("300 trees, max_depth=12, class_weight='balanced', max_features='sqrt'. No LightGBM dependency — runs anywhere scikit-learn is installed.")

# ── 3.9 models/train.py ─────────────────────────────────────────────────
h2("3.9  models/train.py — Training Orchestration")
body("Location: src/churn_pipeline/models/train.py")
body("Manages the splitting strategy and the fitting loop. Returns a TrainingArtifacts dataclass carrying all splits and the fitted model.")
h3("Split hierarchy:")
code_block(
    "Full snapshot (100%)\n"
    "  ├── test             (20%)   ← metrics + threshold selection\n"
    "  └── train_full       (80%)\n"
    "        ├── calibration  (15% of train_full)  ← probability calibration\n"
    "        └── core         (85% of train_full)\n"
    "              ├── eval   (15% of core)  ← early-stopping watch set (LightGBM only)\n"
    "              └── fit    (85% of core)  ← actual training data"
)
h3("All splits are stratified on CHURN label:")
body("The rare churn class (~15-20% of customers) stays proportionally represented in every split, preventing any fold from being too easy or too hard.")
h3("Class weighting:")
code_block(
    "n_pos = (y_core == 1).sum()   # churners in training core\n"
    "n_neg = (y_core == 0).sum()   # non-churners\n"
    "scale_pos_weight = n_neg / n_pos\n"
    "# e.g. if 15% churn rate: spw ≈ 5.67\n"
    "# LightGBM upweights each churner by 5.67× to compensate for class imbalance"
)
h3("Early stopping (LightGBM only):")
body("LightGBM monitors validation AUC on the eval set. If it does not improve for 50 consecutive rounds, training stops. This prevents overfitting without needing to fix the number of trees in advance.")

doc.add_page_break()

# ── 3.10 models/evaluate.py ─────────────────────────────────────────────
h2("3.10  models/evaluate.py — Evaluation Metrics")
body("Location: src/churn_pipeline/models/evaluate.py")
body("Computes the standard banking-grade metric panel. All metrics are computed on the test split — data the model never trained on.")
add_table(
    ["Metric", "Formula", "What it measures"],
    [
        ["AUC-ROC",    "Area under ROC curve",               "Overall ranking ability (1.0 = perfect, 0.5 = random)"],
        ["Gini",       "2 × AUC − 1",                       "Normalized AUC, standard in credit risk models"],
        ["KS",         "max(TPR − FPR) across thresholds",  "Maximum separation between churner and non-churner score distributions"],
        ["AUC-PR",     "Area under precision-recall curve",  "More informative than AUC-ROC on imbalanced data"],
        ["F1",         "Harmonic mean of precision & recall","Balance between catching churners and avoiding false alarms"],
        ["Precision",  "TP / (TP + FP)",                    "Of flagged customers, what fraction actually churned"],
        ["Recall",     "TP / (TP + FN)",                    "Of all churners, what fraction was caught"],
    ],
    col_widths=[3, 5.5, 8]
)
body("Also provides decile_lift(): the classic credit-scoring readout that shows how much better the model identifies churners in each score decile compared to random selection.")

# ── 3.11 models/threshold.py ────────────────────────────────────────────
h2("3.11  models/threshold.py — Decision Threshold Optimisation")
body("Location: src/churn_pipeline/models/threshold.py")
body(
    "The model outputs a churn probability [0, 1]. The business needs a binary yes/no decision: "
    "contact this customer or not. The threshold determines where to draw that line."
)
h3("Why not use 0.5?")
body(
    "A 0.5 threshold assumes equal cost for false positives and false negatives. "
    "In reality: a wasted retention call costs 50 TND (false positive), "
    "but losing a customer costs 500 TND (false negative). "
    "The threshold should be lower — be more aggressive at flagging at-risk customers — "
    "because the cost of missing a churner is 10× higher."
)
h3("Cost strategy (default):")
code_block(
    "for threshold in arange(0.05, 0.95, 0.01):\n"
    "    y_pred = (y_prob >= threshold)\n"
    "    FP = false positives\n"
    "    FN = false negatives\n"
    "    cost = FP × 50 + FN × 500\n\n"
    "best_threshold = threshold that minimises cost"
)
h3("F1 strategy (alternative):")
body("Finds the threshold that maximises the F1 score instead of minimising business cost. Set threshold.strategy: 'f1' in config.")

# ── 3.12 models/calibrate.py ────────────────────────────────────────────
h2("3.12  models/calibrate.py — Probability Calibration")
body("Location: src/churn_pipeline/models/calibrate.py")
body(
    "Tree ensembles (like LightGBM) produce well-ranked scores — a customer with score 0.8 "
    "is more likely to churn than one with 0.3 — but the absolute values are not calibrated probabilities. "
    "A score of 0.8 does not necessarily mean an 80% chance of churn."
)
h3("Why calibration matters:")
body("The business reads CHURN_SCORE as a probability and uses fixed thresholds for risk tiers (CRITIQUE ≥ 0.70). If scores are not calibrated, those tier cutoffs are meaningless.")
h3("How it works:")
code_block(
    "# calibrate.py uses isotonic regression on a dedicated holdout\n"
    "# that the model never trained on (cv='prefit' / FrozenEstimator)\n\n"
    "calibrated = CalibratedClassifierCV(FrozenEstimator(model), method='isotonic')\n"
    "calibrated.fit(X_calib, y_calib)  # only the calibration layer trains on this data"
)
h3("Brier score (before vs after):")
body("Brier score = mean squared error between predicted probability and actual outcome. Lower is better. The manifest records both brier_raw and brier_calibrated so calibration quality is always visible.")

doc.add_page_break()

# ── 3.13 registry/registry.py ───────────────────────────────────────────
h2("3.13  registry/registry.py — Model Registry")
body("Location: src/churn_pipeline/registry/registry.py")
body("Every training run writes an immutable, timestamped directory. The registry is the audit trail: any model that ever scored a customer can be reloaded byte-for-byte.")
h3("Registry directory structure:")
code_block(
    "model_registry/\n"
    "  runs/\n"
    "    2026-06-01__20260601T030000Z/    ← run_id = {as_of}__{UTC-timestamp}\n"
    "      model.joblib                    ← calibrated estimator (predict_proba)\n"
    "      preprocessor.joblib             ← fitted ChurnPreprocessor\n"
    "      manifest.json                   ← all config, metrics, threshold, lineage\n"
    "    2026-05-01__20260501T030000Z/    ← previous run (never overwritten)\n"
    "      ...\n"
    "  latest.json                         ← {\"run_id\": \"2026-06-01__...\"}  (only mutable part)"
)
h3("Promotion:")
body(
    "save_run(..., promote=True) advances latest.json to the new run. "
    "A run with --no-promote is saved to the registry but does not become the production model. "
    "Rollback is trivial: write an older run_id into latest.json."
)
h3("Loading:")
code_block(
    "registry.load()              # loads whatever latest.json points to\n"
    "registry.load(run_id)        # loads a specific historical version"
)

# ── 3.14 scoring/score.py ───────────────────────────────────────────────
h2("3.14  scoring/score.py — Batch Scoring")
body("Location: src/churn_pipeline/scoring/score.py")
body("Applies a registered model to a raw customer snapshot and produces the scored output table.")
h3("score_frame(loaded, raw, as_of) — Per-customer scoring:")
code_block(
    "X = loaded.preprocessor.transform(raw)      # same transform as training\n"
    "proba = loaded.model.predict_proba(X)[:, 1] # calibrated churn probability\n"
    "threshold = loaded.threshold                 # from manifest\n\n"
    "output = DataFrame({\n"
    "    CUSTOMER_NO:  raw[CUSTOMER_NO],\n"
    "    CHURN_SCORE:  proba,           # e.g. 0.7432\n"
    "    CHURN_PRED:   proba >= threshold,  # 0 or 1\n"
    "    RISK_LEVEL:   [risk_level(p) for p in proba],  # CRITIQUE/ELEVE/MOYEN/FAIBLE\n"
    "    SNAPSHOT_DATE: as_of,\n"
    "    MODEL_RUN_ID: loaded.run_id,   # full audit lineage\n"
    "})"
)
h3("write_scores_to_db() — Idempotent database write:")
body("Before inserting, deletes all rows for the same SNAPSHOT_DATE. Re-running a day's scoring replaces the previous result rather than creating duplicates.")

# ── 3.15 pipeline.py ────────────────────────────────────────────────────
h2("3.15  pipeline.py — 7-Stage Orchestrator")
body("Location: src/churn_pipeline/pipeline.py")
body(
    "The top-level run_training() function calls each stage in sequence. "
    "It reads like a recipe: each line is one meaningful step, all implementation details are in submodules."
)
code_block(
    "def run_training(cfg, as_of, source, score_after, promote):\n"
    "    snap    = extract_snapshot(source, as_of)               # stage 1\n"
    "    report  = validate_snapshot(snap.frame)                  # stage 2\n"
    "    X       = preprocessor.fit_transform(snap.frame)         # stage 3\n"
    "    fitted  = train(X, y, cfg.model, cfg.split)              # stage 4\n"
    "    thr     = optimise_threshold(fitted.y_test, ...)         # stage 5a\n"
    "    metrics = evaluate(fitted.y_test, test_prob, thr)        # stage 5b\n"
    "    final_model, calib = calibrate(fitted.model, ...)        # stage 6\n"
    "    registry.save_run(run_id, final_model, ...)              # stage 7\n"
    "    if score_after: score_frame(loaded, snap.frame, as_of)   # bonus"
)
h3("TrainingRun — return value:")
body("Returns a TrainingRun dataclass with run_id, as_of, and a complete manifest dict that is printed as JSON to stdout.")

doc.add_page_break()

# ── 3.16 cli.py ─────────────────────────────────────────────────────────
h2("3.16  cli.py — Command-Line Interface")
body("Location: src/churn_pipeline/cli.py")
body("Registered as the churn-pipeline entry point in pyproject.toml. Designed to be driven by a scheduler — exit code 0 = success, exit code 1 = failure (so cron / Airflow marks the task failed and alerts).")
h3("train subcommand flags:")
add_table(
    ["Flag", "Default", "Effect"],
    [
        ["--as-of YYYY-MM-DD", "Latest snapshot", "Which snapshot date to train on"],
        ["--config path",      "config/config.yaml", "Alternate config file (e.g. prod config)"],
        ["--no-promote",       "Off (promote by default)", "Save run but don't advance latest.json"],
        ["--no-score",         "Off (score by default)", "Skip scoring after training"],
        ["--log-level",        "INFO", "Python logging verbosity"],
    ],
    col_widths=[5, 4.5, 7]
)
h3("score subcommand flags:")
add_table(
    ["Flag", "Default", "Effect"],
    [
        ["--as-of YYYY-MM-DD", "Latest snapshot", "Which snapshot to score"],
        ["--run-id",           "Current production model", "Use a specific historical model version"],
        ["--config path",      "config/config.yaml", "Alternate config file"],
        ["--log-level",        "INFO", "Python logging verbosity"],
    ],
    col_widths=[5, 4.5, 7]
)

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — TESTING
# ════════════════════════════════════════════════════════════════════════════
h1("4. Testing Strategy")

body(
    "The full test suite runs without a database or LightGBM. All tests use InMemorySource "
    "with a synthetic 3,000-row dataset and the random_forest backend."
)
h2("4.1 Test Fixtures (tests/conftest.py)")
body(
    "A synthetic analytics snapshot is generated procedurally with a real latent churn signal: "
    "a latent risk variable drives both features (lower balances, more negative-balance months) "
    "and the label (~20% churn rate). This ensures the model has a real signal to learn from "
    "even in small CI datasets."
)

h2("4.2 Test Files")
add_table(
    ["Test File", "What it covers"],
    [
        ["test_preprocessing.py",    "Frozen column order, unseen-category → INCONNU, no NaN after transform, fit-before-transform guard"],
        ["test_validation.py",       "Leakage gate (raises LeakageError), missing column detection, churn-rate band warning"],
        ["test_threshold.py",        "Cost-optimal threshold lower than max-F1 threshold, monotonic cost curve"],
        ["test_pipeline_smoke.py",   "Full end-to-end: extract → validate → preprocess → train → threshold → calibrate → register → score"],
    ],
    col_widths=[5.5, 11]
)

h2("4.3 Running Tests")
code_block(
    "pytest           # full suite\n"
    "pytest -q        # quiet (what `make test` runs)\n"
    "pytest -v        # verbose with test names\n"
    "pytest tests/test_pipeline_smoke.py  # single file"
)

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — TERMINAL COMMANDS
# ════════════════════════════════════════════════════════════════════════════
h1("5. All Terminal Commands")

h2("5.1 Setup")
add_table(
    ["Command", "What it does"],
    [
        ["pip install -e .",                  "Core install (pandas, sklearn, sqlalchemy, joblib, yaml)"],
        ["pip install -e '.[lightgbm]'",      "Add LightGBM production backend"],
        ["pip install -e '.[postgres]'",      "Add psycopg2 PostgreSQL driver"],
        ["pip install -e '.[dev,lightgbm]'",  "Full dev install (+ pytest, lightgbm)"],
        ["make install",                      "Shortcut for: pip install -e ."],
        ["make dev",                          "Shortcut for: pip install -e '.[dev,lightgbm]'"],
    ],
    col_widths=[7, 9.5]
)

h2("5.2 Local Database Seed")
code_block(
    "python scripts/init_local_db.py\n"
    "# Creates analytics_local.db with 20 sample rows for snapshot 2026-06-01\n\n"
    "# Then use it:\n"
    "CHURN_DB_URL=sqlite:///./analytics_local.db churn-pipeline train"
)

h2("5.3 Training Commands")
add_table(
    ["Command", "What it does"],
    [
        ["churn-pipeline train",
         "Train on latest snapshot, promote, score"],
        ["churn-pipeline train --as-of 2026-06-01",
         "Train on a specific historical snapshot"],
        ["churn-pipeline train --as-of 2026-06-01 --no-promote --no-score",
         "Train a candidate model (inspect before going live)"],
        ["churn-pipeline train --config config/prod.yaml",
         "Use a production config file"],
        ["make train AS_OF=2026-06-01",
         "Makefile shortcut"],
    ],
    col_widths=[8, 8.5]
)

h2("5.4 Scoring Commands")
add_table(
    ["Command", "What it does"],
    [
        ["churn-pipeline score",
         "Score latest snapshot with current production model"],
        ["churn-pipeline score --as-of 2026-05-01",
         "Score a past snapshot"],
        ["churn-pipeline score --run-id 2026-05-01__20260501T030000Z",
         "Score with a specific historical model version"],
        ["make score AS_OF=2026-06-01",
         "Makefile shortcut"],
    ],
    col_widths=[9, 7.5]
)

h2("5.5 Testing")
add_table(
    ["Command", "What it does"],
    [
        ["pytest",             "Full test suite"],
        ["pytest -q",          "Quiet output (make test)"],
        ["pytest -v",          "Verbose with test names"],
        ["pytest --tb=short",  "Shorter tracebacks on failure"],
    ],
    col_widths=[5, 11.5]
)

h2("5.6 Environment Variables")
add_table(
    ["Variable", "Required", "Example"],
    [
        ["CHURN_DB_URL",       "Yes", "postgresql+psycopg2://user:pass@host:5432/analytics"],
        ["CHURN_REGISTRY_DIR", "No",  "./model_registry  (default)"],
        ["CHURN_CONFIG",       "No",  "config/config.prod.yaml"],
    ],
    col_widths=[5, 2.5, 9]
)

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — SCHEDULING & DEPLOYMENT
# ════════════════════════════════════════════════════════════════════════════
h1("6. Scheduling & Deployment")

h2("6.1 Typical Production Cadence")
body("Monthly retrain + daily scoring is the recommended schedule. The ETL lands a monthly snapshot; the pipeline retrains on it, then scores every day with that model until the next monthly run.")
code_block(
    "# cron — typical production setup\n"
    "0 3 2 * *  churn-pipeline train  # Retrain on the 2nd of each month\n"
    "0 6 * * *  churn-pipeline score  # Score every morning at 06:00"
)

h2("6.2 Airflow (sketch)")
code_block(
    "train = BashOperator(\n"
    "    task_id='train_churn',\n"
    "    bash_command='churn-pipeline train --as-of {{ ds }}',\n"
    ")\n"
    "score = BashOperator(\n"
    "    task_id='score_churn',\n"
    "    bash_command='churn-pipeline score --as-of {{ ds }}',\n"
    ")\n"
    "train >> score"
)

h2("6.3 Docker")
code_block(
    "docker build -t churn-pipeline .\n"
    "docker run --env-file .env churn-pipeline train\n"
    "docker run --env-file .env churn-pipeline score"
)
body("The Dockerfile installs libgomp1 (required by LightGBM on Linux) and the full production stack.")

h2("6.4 Backfills & Reruns")
body(
    "Because every run is keyed by its --as-of date, backfills are safe and deterministic. "
    "Re-running 2026-05-01 creates a new run_id (different UTC timestamp) and never clobbers "
    "the original run from that date."
)

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — OUTPUT & MANIFEST
# ════════════════════════════════════════════════════════════════════════════
h1("7. Output: The Run Manifest")

body(
    "churn-pipeline train prints the full manifest to stdout as JSON. "
    "It is also saved permanently in manifest.json inside the run directory."
)
h2("7.1 Manifest structure")
add_table(
    ["Section", "Key fields"],
    [
        ["run_id / created_at",  "2026-06-01__20260601T030000Z, ISO timestamp"],
        ["data",                 "as_of, rows count, churn_rate"],
        ["validation",           "All check results (passed/failed/fatal)"],
        ["features",             "all_features list, n_numeric, n_categorical"],
        ["model",                "backend, scale_pos_weight, best_iteration"],
        ["threshold",            "threshold value, strategy, expected_cost, cost_fp, cost_fn"],
        ["metrics",              "auc_roc, gini, ks, auc_pr, f1, precision, recall"],
        ["calibration",          "method, brier_raw, brier_calibrated"],
        ["scoring",              "scored_rows, predicted_churn_rate, written_to_db"],
    ],
    col_widths=[4, 12.5]
)

h2("7.2 Output table (analytics.churn_scores)")
add_table(
    ["Column", "Type", "Description"],
    [
        ["CUSTOMER_NO",   "string",  "Customer identifier"],
        ["CHURN_SCORE",   "float",   "Calibrated churn probability [0,1]"],
        ["CHURN_PRED",    "int 0/1", "Binary decision at cost-optimal threshold"],
        ["RISK_LEVEL",    "string",  "CRITIQUE / ELEVE / MOYEN / FAIBLE"],
        ["SNAPSHOT_DATE", "date",    "The snapshot that was scored"],
        ["MODEL_RUN_ID",  "string",  "Full lineage: which model produced this score"],
    ],
    col_widths=[4, 2.5, 10]
)

# ════════════════════════════════════════════════════════════════════════════
#  SAVE
# ════════════════════════════════════════════════════════════════════════════
out = "Churn_Pipeline_Report.docx"
doc.save(out)
print(f"Report saved: {out}")
