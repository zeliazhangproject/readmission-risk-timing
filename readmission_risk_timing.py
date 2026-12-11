"""Who, When, and What to Do: Predicting 30-Day Hospital Readmissions for Targeted Outreach

One-file version of the project. All data is SYNTHETIC: the script simulates
~62,000 hospital discharges (no real patient data), then

  1. engineers features known at discharge and splits the data by time
  2. WHO:  fits a logistic regression for 30-day readmission risk
  3. WHEN: fits a multinomial model over readmission windows and computes a
           patient-level "see by" day (when half of the 30-day risk has occurred)
  4. cross-checks timing with Kaplan-Meier, Cox and stratified Cox models
  5. WHAT: sets a capacity-based risk threshold, flags appointment gaps,
           simulates a daily nurse-call queue and builds a daily watchlist

Usage:
    pip install numpy pandas scikit-learn lifelines matplotlib
    python readmission_risk_timing.py

Outputs (tables, figures, summary.json) are written to ./outputs/.
Author: Jiaying (Zelia) Zhang
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


# ============================================================================
# CONFIGURATION: paths, time split, features, operating assumptions
# ============================================================================
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "discharges.csv"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

# ---- Time-based split (no random shuffling: we always predict the future) ----
TRAIN_END = "2025-07-01"   # train:  discharges before Jul 2025
TEST_END = "2026-04-01"    # test:   Jul 2025 - Mar 2026 (holdout + threshold setting)
                           # post:   Apr 2026 onward (simulated launch period)

# ---- Features, all known on the day of discharge ----
NUMERIC_FEATURES = [
    "age", "chronic_condition_count", "length_of_stay_days", "medication_count",
    "prior_admissions_12m", "prior_ed_visits_12m", "prior_no_shows_12m", "confidence_score",
]
BINARY_FEATURES = [
    "survey_missing", "transportation_barrier_yes",
    "caregiver_support_yes", "understands_instructions_yes",
]
CATEGORICAL_FEATURES = [
    "sex", "insurance", "preferred_language", "medical_center",
    "department", "discharge_destination", "appointment_timing",
]
# Baseline level for each categorical feature, so odds ratios read as "vs. this group"
REFERENCE_LEVELS = [
    "Female", "Commercial", "English", "Center A",
    "General Medicine", "Home", "Days 8-14",
]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# ---- Timing model: readmission_window classes 0..4 ----
WINDOW_COLS = ["p_none", "p_d1_7", "p_d8_14", "p_d15_21", "p_d22_30"]
WINDOW_START = np.array([0, 7, 14, 21])
WINDOW_LEN = np.array([7, 7, 7, 9])

# ---- Operating assumptions for the outreach program ----
CALL_CAPACITY_PER_DAY = 10      # extra nurse calls per day, all centers combined
CALL_LEAD_DAYS = 2              # call at least this many days before the "see by" day
CAPACITY_SCENARIOS = [6, 8, 10, 12]
EFFECT_SCENARIOS = [0.10, 0.20]  # assumed relative risk reduction from one call
WATCHLIST_DAY = "2026-10-15"

RANDOM_STATE = 42


# ============================================================================
# SYNTHETIC DATA GENERATOR (no real patient data)
# ============================================================================

DEPARTMENTS = {  # share, logit shift, Beta(a, b) shape for day-of-readmission
    "General Medicine": (0.40, 0.00, (1.00, 1.60)),
    "Cardiology":       (0.25, 0.15, (0.75, 2.60)),
    "Oncology":         (0.15, 0.30, (1.45, 1.20)),
    "Pulmonology":      (0.12, 0.20, (0.95, 1.80)),
    "Orthopedics":      (0.08, -0.45, (1.20, 1.50)),
}


def _choice(rng, options: dict[str, float], n: int) -> np.ndarray:
    keys = list(options)
    p = np.array(list(options.values()), dtype=float)
    return rng.choice(keys, size=n, p=p / p.sum())


def generate(seed: int = 42, per_day: float = 60,
             start: str = "2024-01-01", end: str = "2026-10-31") -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ---- Discharge dates (fewer discharges on weekends) ----
    days = pd.date_range(start, end, freq="D")
    lam = np.where(days.dayofweek >= 5, per_day * 0.6, per_day * 1.16)
    counts = rng.poisson(lam)
    discharge_date = np.repeat(days.values, counts)
    n = len(discharge_date)

    # ---- Demographics & encounter ----
    age = np.clip(rng.normal(66, 15, n), 18, 100).round().astype(int)
    sex = _choice(rng, {"Female": 0.52, "Male": 0.48}, n)
    insurance = np.where(age >= 65,
                         _choice(rng, {"Medicare": 0.80, "Commercial": 0.12, "Medicaid": 0.08}, n),
                         _choice(rng, {"Commercial": 0.62, "Medicaid": 0.33, "Self-pay": 0.05}, n))
    language = _choice(rng, {"English": 0.78, "Spanish": 0.14, "Chinese": 0.04, "Other": 0.04}, n)
    center = _choice(rng, {"Center A": 0.35, "Center B": 0.30, "Center C": 0.20, "Center D": 0.15}, n)
    department = _choice(rng, {k: v[0] for k, v in DEPARTMENTS.items()}, n)
    destination = _choice(rng, {"Home": 0.66, "Home with services": 0.20,
                                "Skilled nursing facility": 0.11, "Other": 0.03}, n)

    chronic = rng.poisson(1.2 + 0.03 * (age - 40).clip(0))
    los = (1 + rng.gamma(1.6, 2.0 + 0.3 * chronic)).round().astype(int)
    meds = rng.poisson(3 + 1.4 * chronic)
    prior_adm = rng.poisson(0.25 + 0.18 * chronic)
    prior_ed = rng.poisson(0.5 + 0.25 * chronic + 0.4 * (insurance == "Medicaid"))
    prior_noshow = rng.poisson(0.4 + 0.6 * (insurance == "Medicaid"))

    # ---- Follow-up appointment booked at discharge ----
    booked = rng.random(n) < 0.76
    appt_day = np.where(booked, np.clip(rng.gamma(2.2, 4.5, n).round(), 1, 30), np.nan)

    # ---- Post-discharge survey (about 30% do not respond) ----
    completed = rng.random(n) < 0.70
    transport = rng.random(n) < (0.10 + 0.12 * (insurance == "Medicaid") + 0.05 * (age >= 80))
    caregiver = rng.random(n) < (0.62 - 0.10 * (destination == "Home"))
    understands = rng.random(n) < (0.84 - 0.12 * (language != "English"))
    confidence = np.clip(np.round(rng.normal(3.6 - 0.25 * chronic.clip(0, 4) + 0.4 * understands, 0.9)), 1, 5)

    def survey(values: np.ndarray) -> np.ndarray:
        out = np.where(values, "Yes", "No").astype(object)
        out[~completed] = np.nan
        return out

    # ---- True 30-day readmission probability ----
    dept_shift = pd.Series(department).map({k: v[1] for k, v in DEPARTMENTS.items()}).values
    logit = (-3.05
             + 0.010 * (age - 65)
             + 0.17 * chronic
             + 0.035 * los
             + 0.025 * meds
             + 0.45 * prior_adm
             + 0.12 * prior_ed
             + 0.18 * prior_noshow
             + dept_shift
             + 0.25 * (destination == "Skilled nursing facility")
             + 0.15 * (insurance == "Medicaid")
             + 0.10 * (language != "English")
             + 0.30 * (~booked)
             + completed * (0.40 * transport - 0.30 * caregiver - 0.35 * understands
                            - 0.15 * (confidence - 3))
             + 0.20 * (~completed)
             + rng.normal(0, 0.35, n))
    readmitted = rng.random(n) < 1 / (1 + np.exp(-logit))

    # ---- Day of readmission: department shape, pulled earlier for fragile patients ----
    a = pd.Series(department).map({k: v[2][0] for k, v in DEPARTMENTS.items()}).values
    b = pd.Series(department).map({k: v[2][1] for k, v in DEPARTMENTS.items()}).values
    b = b * (1 + 0.12 * prior_adm.clip(0, 3) + 0.25 * (completed & ~caregiver))
    day = np.ceil(30 * rng.beta(a, b)).clip(1, 30)
    days_to_readm = np.where(readmitted, day, np.nan)
    window = np.select([~readmitted, day <= 7, day <= 14, day <= 21], [0, 1, 2, 3], default=4)

    # ---- What happened to the follow-up appointment ----
    no_show = rng.random(n) < (0.08 + 0.07 * prior_noshow.clip(0, 4))
    status = np.select(
        [~booked, readmitted & (days_to_readm < appt_day), no_show],
        ["No appointment", "Readmitted before appointment", "No-show"],
        default="Attended")

    # ---- Who staff enrolled in outreach under the old rule of thumb ----
    staff_p = 0.05 + 0.35 * (prior_adm >= 2) + 0.20 * (age >= 80) + 0.10 * (department == "Cardiology")
    outreach = (rng.random(n) < staff_p.clip(0, 0.9)).astype(int)

    df = pd.DataFrame({
        "patient_id": [f"P{i:06d}" for i in rng.permutation(n)],
        "discharge_date": pd.to_datetime(discharge_date).date,
        "age": age, "sex": sex, "insurance": insurance, "preferred_language": language,
        "medical_center": center, "department": department, "discharge_destination": destination,
        "chronic_condition_count": chronic, "length_of_stay_days": los,
        "medication_count": meds, "prior_admissions_12m": prior_adm,
        "prior_ed_visits_12m": prior_ed, "prior_no_shows_12m": prior_noshow,
        "followup_booked_at_discharge": booked.astype(int),
        "original_appointment_day": appt_day,
        "survey_completed": np.where(completed, "Yes", "No"),
        "transportation_barrier": survey(transport),
        "caregiver_support": survey(caregiver),
        "understands_discharge_instructions": survey(understands),
        "self_management_confidence": np.where(completed, confidence, np.nan),
        "readmitted_30d": readmitted.astype(int),
        "days_to_readmission": days_to_readm,
        "readmission_window": window,
        "appointment_status": status,
        "outreach_assigned": outreach,
    })
    return df


# ============================================================================
# STEP 1. DATA: load, engineer features, split by time
# ============================================================================
def load_discharges(path: Path = DATA_PATH) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Create it with: python scripts/generate_synthetic_data.py")
    return pd.read_csv(path, parse_dates=["discharge_date"])


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw discharge fields into model-ready features.

    Survey non-response is common, so it is modeled explicitly: one
    `survey_missing` flag plus a 0/1 "Yes" indicator per question. A missing
    answer is 0 on the indicator and the flag carries the difference, so no
    patient is dropped.
    """
    df = df.copy()
    df["survey_missing"] = (df["survey_completed"] == "No").astype(int)
    df["transportation_barrier_yes"] = (df["transportation_barrier"] == "Yes").astype(int)
    df["caregiver_support_yes"] = (df["caregiver_support"] == "Yes").astype(int)
    df["understands_instructions_yes"] = (df["understands_discharge_instructions"] == "Yes").astype(int)
    df["confidence_score"] = df["self_management_confidence"].fillna(3)  # neutral fill; flag absorbs it

    # Appointment timing as a category; "None" means nothing was booked at discharge
    df["appointment_timing"] = (
        pd.cut(df["original_appointment_day"], bins=[0, 7, 14, 30],
               labels=["Days 1-7", "Days 8-14", "Days 15+"])
        .astype(str).replace("nan", "None"))
    return df


def split_by_time(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train on the past, test on the next 9 months, then simulate the launch period."""
    train = df[df["discharge_date"] < TRAIN_END].copy()
    test = df[(df["discharge_date"] >= TRAIN_END)
              & (df["discharge_date"] < TEST_END)].copy()
    post = df[df["discharge_date"] >= TEST_END].copy()
    return train, test, post


def split_summary(**splits: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        name: {"start": d["discharge_date"].min().date(), "end": d["discharge_date"].max().date(),
               "discharges": len(d), "readmit_rate": round(d["readmitted_30d"].mean(), 4)}
        for name, d in splits.items()}).T


# ============================================================================
# STEP 2. WHO IS AT RISK: logistic regression
# ============================================================================
def make_preprocessor() -> ColumnTransformer:
    """Numeric features stay unscaled so each odds ratio reads 'per 1 unit'."""
    return ColumnTransformer([
        ("num", "passthrough", NUMERIC_FEATURES),
        ("bin", "passthrough", BINARY_FEATURES),
        ("cat", OneHotEncoder(drop=REFERENCE_LEVELS, handle_unknown="ignore"),
         CATEGORICAL_FEATURES),
    ])


def make_logit(C: float = 1.0) -> Pipeline:
    return Pipeline([("prep", make_preprocessor()),
                     ("logit", LogisticRegression(C=C, max_iter=10_000))])


def fit_risk_model(train: pd.DataFrame) -> Pipeline:
    return make_logit().fit(train[FEATURES], train["readmitted_30d"])


def discrimination_metrics(y: pd.Series, p: pd.Series) -> dict:
    return {"AUC": roc_auc_score(y, p),
            "PR-AUC": average_precision_score(y, p),
            "PR-AUC baseline (prevalence)": y.mean(),
            "Brier score": brier_score_loss(y, p)}


def calibration_table(y: pd.Series, p: pd.Series, bins: int = 10) -> pd.DataFrame:
    """Mean predicted vs. observed rate by risk decile: are the probabilities honest?"""
    d = pd.DataFrame({"y": y.values, "p": p.values})
    d["decile"] = pd.qcut(d["p"], bins, labels=range(1, bins + 1))
    return d.groupby("decile", observed=True).agg(
        patients=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))


def precision_at_k(y: pd.Series, p: pd.Series, ks=(0.05, 0.10, 0.20)) -> pd.DataFrame:
    """If we can only call the top K% of patients, how many readmissions do we reach?"""
    order = np.argsort(-p.values)
    y_sorted = y.values[order]
    rows = []
    for k in ks:
        n = int(len(y) * k)
        rows.append({"top_k": f"{k:.0%}", "patients": n,
                     "readmit_rate": y_sorted[:n].mean(),
                     "lift_vs_avg": y_sorted[:n].mean() / y.mean(),
                     "share_of_readmissions_captured": y_sorted[:n].sum() / y.sum()})
    return pd.DataFrame(rows)


def odds_ratio_table(model: Pipeline) -> pd.DataFrame:
    names = [n.split("__", 1)[1] for n in model.named_steps["prep"].get_feature_names_out()]
    coef = model.named_steps["logit"].coef_[0]
    return (pd.DataFrame({"feature": names, "coef": coef, "odds_ratio": np.exp(coef)})
            .sort_values("odds_ratio", ascending=False).reset_index(drop=True))


# ============================================================================
# STEP 3. WHEN IS THE RISK: multinomial timing model + "see by" day
# ============================================================================
def fit_timing_model(train: pd.DataFrame) -> Pipeline:
    """Predict P(no readmission), P(days 1-7), P(8-14), P(15-21), P(22-30) in one model."""
    return make_logit().fit(train[FEATURES], train["readmission_window"])


def see_by_day(window_probs: np.ndarray) -> np.ndarray:
    """Day by which half of a patient's 30-day risk has occurred.

    Spreads each window's probability evenly across its days and finds where
    the cumulative share crosses 50%. Vectorized over all patients.
    """
    risk = window_probs.sum(axis=1, keepdims=True)
    shares = window_probs / risk
    cum = shares.cumsum(axis=1)
    w = np.argmax(cum >= 0.5, axis=1)                    # window where 50% is crossed
    idx = np.arange(len(w))
    before = cum[idx, w] - shares[idx, w]
    day = WINDOW_START[w] + WINDOW_LEN[w] * (0.5 - before) / shares[idx, w]
    return np.clip(np.floor(day), 1, 30).astype(int)      # day 0 would mean "before discharge"


def score_patients(model: Pipeline, d: pd.DataFrame) -> pd.DataFrame:
    """Attach window probabilities, 30-day risk, early share and see-by day."""
    d = d.copy()
    P = model.predict_proba(d[FEATURES])
    d[WINDOW_COLS] = P
    d["risk_30d"] = 1 - d["p_none"]
    d["early_share"] = d["p_d1_7"] / d["risk_30d"]
    d["see_by_day"] = see_by_day(P[:, 1:])
    return d


def evaluate_timing(model: Pipeline, train: pd.DataFrame, scored_test: pd.DataFrame) -> dict:
    y_win = scored_test["readmission_window"]
    naive = np.tile(train["readmission_window"].value_counts(normalize=True).sort_index().values,
                    (len(scored_test), 1))
    readm = scored_test[scored_test["readmitted_30d"] == 1]
    return {
        "30-day AUC (multinomial)": roc_auc_score(scored_test["readmitted_30d"], scored_test["risk_30d"]),
        "Log loss, model": log_loss(y_win, scored_test[WINDOW_COLS]),
        "Log loss, naive (base rates)": log_loss(y_win, naive),
        # Among patients who were readmitted, does early_share rank week-1 cases first?
        "Early-vs-late AUC (readmitted only)": roc_auc_score(readm["readmission_window"] == 1,
                                                             readm["early_share"]),
    }


def see_by_validation(scored_test: pd.DataFrame, day_col: str = "see_by_day") -> pd.DataFrame:
    """Do patients with an earlier predicted see-by day actually come back earlier?"""
    readm = scored_test[scored_test["readmitted_30d"] == 1]
    return (readm.groupby(pd.qcut(readm[day_col], 4, duplicates="drop"), observed=True)
            .agg(patients=("days_to_readmission", "size"),
                 median_actual_day=("days_to_readmission", "median"),
                 pct_in_week1=("readmission_window", lambda s: (s == 1).mean())))


def department_story(scored: pd.DataFrame) -> pd.DataFrame:
    return (scored.groupby("department")
            .agg(risk_30d=("risk_30d", "mean"), early_share=("early_share", "mean"),
                 median_see_by_day=("see_by_day", "median"))
            .sort_values("median_see_by_day"))


# ============================================================================
# STEP 4. SURVIVAL CROSS-CHECK: Kaplan-Meier, Cox, stratified Cox
# ============================================================================
def to_survival_format(d: pd.DataFrame) -> pd.DataFrame:
    """Patients not readmitted are censored at day 30."""
    d = d.copy()
    d["duration"] = d["days_to_readmission"].fillna(30)
    d["event"] = d["readmitted_30d"]
    return d


def km_by_department(train: pd.DataFrame) -> pd.DataFrame:
    kmf = KaplanMeierFitter()
    rows = []
    for dept, g in train.groupby("department"):
        kmf.fit(g["duration"], g["event"])
        s = kmf.survival_function_at_times([7, 14, 30]).values
        rows.append({"department": dept,
                     "readmitted_by_day7": 1 - s[0], "readmitted_by_day14": 1 - s[1],
                     "readmitted_by_day30": 1 - s[2],
                     "share_of_risk_in_week1": (1 - s[0]) / (1 - s[2])})
    return (pd.DataFrame(rows).set_index("department")
            .sort_values("share_of_risk_in_week1", ascending=False))


def km_curves(train: pd.DataFrame) -> dict[str, pd.Series]:
    """Cumulative readmission (%) by day, per department, for plotting."""
    kmf = KaplanMeierFitter()
    out = {}
    for dept, g in train.groupby("department"):
        kmf.fit(g["duration"], g["event"])
        out[dept] = (1 - kmf.survival_function_.iloc[:, 0]) * 100
    return out


def logrank_pvalue(train: pd.DataFrame) -> float:
    return multivariate_logrank_test(train["duration"], train["department"], train["event"]).p_value


class CoxDesign:
    """Reuses the logistic preprocessing so Cox and logistic see identical features."""

    def __init__(self, train: pd.DataFrame):
        self.prep = make_preprocessor().fit(train[FEATURES])
        self.names = [n.split("__", 1)[1] for n in self.prep.get_feature_names_out()]

    def transform(self, d: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(self.prep.transform(d[FEATURES]), columns=self.names, index=d.index)
        X["duration"], X["event"] = d["duration"], d["event"]
        return X


def fit_cox(Xtr: pd.DataFrame, penalizer: float = 0.001) -> CoxPHFitter:
    return CoxPHFitter(penalizer=penalizer).fit(Xtr, "duration", "event")


def ph_assumption_test(cph: CoxPHFitter, Xtr: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    """Schoenfeld-residual test: small p means the effect changes over time."""
    ph = proportional_hazard_test(cph, Xtr, time_transform="log")
    return ph.summary.sort_values("p").head(top)[["test_statistic", "p"]]


def _stratified(X: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    dept_cols = [c for c in X if c.startswith("department_")]
    return X.drop(columns=dept_cols).assign(department=d["department"])


def fit_stratified_cox(Xtr: pd.DataFrame, train: pd.DataFrame,
                       penalizer: float = 0.001) -> CoxPHFitter:
    """Each department gets its own baseline hazard, i.e. its own timing curve."""
    return CoxPHFitter(penalizer=penalizer).fit(
        _stratified(Xtr, train), "duration", "event", strata=["department"])


def cox_see_by(cph_s: CoxPHFitter, Xte: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """30-day risk and see-by day from the stratified Cox model."""
    surv = cph_s.predict_survival_function(_stratified(Xte, test), times=np.arange(1, 31))
    # Stratified Cox returns patients grouped by stratum: put them back in original order
    surv = surv[test.index]
    cum_inc = 1 - surv
    share = cum_inc / cum_inc.loc[30]
    return pd.DataFrame({"see_by_cox": (share >= 0.5).idxmax().values,
                         "risk_30d_cox": cum_inc.loc[30].values}, index=test.index)


def cox_auc(test: pd.DataFrame) -> float:
    return roc_auc_score(test["readmitted_30d"], test["risk_30d_cox"])


# ============================================================================
# STEP 5. WHAT TO DO: capacity threshold, call queue, impact, watchlist
# ============================================================================
def risk_threshold(scored_test: pd.DataFrame, capacity: int = CALL_CAPACITY_PER_DAY):
    """Capacity sets the cutoff: call the top (capacity / daily discharges) share of patients.

    Both the volume and the cutoff come from the pre-launch test period, so
    nothing from the launch period leaks into the rule.
    """
    daily = scored_test.groupby("discharge_date").size().mean()
    share = capacity / daily
    return scored_test["risk_30d"].quantile(1 - share), daily, share


def appointment_action(d: pd.DataFrame) -> pd.Series:
    """Compare the booked follow-up with the patient's predicted see-by day."""
    return pd.Series(np.select(
        [d["followup_booked_at_discharge"] == 0,
         d["original_appointment_day"] > d["see_by_day"]],
        ["Book appointment", "Move appointment earlier"],
        default="Appointment OK"), index=d.index)


def flag_patients(d: pd.DataFrame, threshold: float) -> pd.DataFrame:
    d = d.copy()
    d["high_risk"] = d["risk_30d"] >= threshold
    d["appointment_action"] = appointment_action(d)
    return d


def appointment_gap(scored_test: pd.DataFrame) -> pd.DataFrame:
    """Evidence from usual care (pre-launch): what happened to high-risk patients by gap type?"""
    hr = scored_test[scored_test["high_risk"]]
    gap = hr.groupby("appointment_action").agg(
        patients=("patient_id", "size"),
        readmit_rate=("readmitted_30d", "mean"),
        readmitted_before_appt=("appointment_status",
                                lambda s: (s == "Readmitted before appointment").mean()))
    gap["share_of_high_risk"] = gap["patients"] / len(hr)
    return gap


def run_call_queue(post: pd.DataFrame, capacity: int = CALL_CAPACITY_PER_DAY,
                   lead_days: int = CALL_LEAD_DAYS) -> pd.DataFrame:
    """Simulate a daily queue: earliest call-by date first, then highest risk.

    A patient becomes callable the day after discharge and drops off once their
    call-by date has passed.
    """
    q = post[post["high_risk"]].copy()
    q["call_by_date"] = q["discharge_date"] + pd.to_timedelta(
        np.maximum(q["see_by_day"] - lead_days, 1), unit="D")
    q["call_date"] = pd.NaT
    first, last = pd.Timestamp(post["discharge_date"].min()), pd.Timestamp(post["discharge_date"].max())
    days = pd.date_range(first + pd.DateOffset(days=1), last + pd.DateOffset(days=30))
    for day in days:
        eligible = q[(q["discharge_date"] < day) & q["call_date"].isna() & (q["call_by_date"] >= day)]
        pick = eligible.sort_values(["call_by_date", "risk_30d"], ascending=[True, False]).head(capacity)
        q.loc[pick.index, "call_date"] = day
    q["called_on_time"] = q["call_date"].notna()
    q["call_day"] = (q["call_date"] - q["discharge_date"]).dt.days
    return q


def call_timing_table(queue: pd.DataFrame) -> pd.DataFrame:
    return (queue.groupby(pd.cut(queue["see_by_day"], [0, 6, 9, 12, 30]), observed=True)
            .agg(patients=("patient_id", "size"),
                 called_on_time=("called_on_time", "mean"),
                 median_call_day=("call_day", "median")))


def capacity_sensitivity(post: pd.DataFrame, capacities=CAPACITY_SCENARIOS) -> pd.DataFrame:
    """Hold the risk threshold fixed and vary the number of calls per day."""
    return pd.DataFrame([{"calls_per_day": c,
                          "high_risk_patients": int(post["high_risk"].sum()),
                          "called_on_time": run_call_queue(post, c)["called_on_time"].mean()}
                         for c in capacities])


def impact_scenarios(queue: pd.DataFrame, post: pd.DataFrame,
                     effects=EFFECT_SCENARIOS) -> pd.DataFrame:
    """Expected readmissions prevented, model-targeted vs. calling the same number at random.

    The call effect is an ASSUMPTION, not an estimate; a pilot or A/B test is
    needed to measure it.
    """
    called = queue["called_on_time"]
    rows = []
    for e in effects:
        model_pick = (queue.loc[called, "risk_30d"] * e).sum()
        random_pick = post["risk_30d"].mean() * e * called.sum()
        rows.append({"assumed_risk_reduction": f"{e:.0%}", "calls_made": int(called.sum()),
                     "prevented_model_targeted": model_pick, "prevented_random": random_pick,
                     "ratio": model_pick / random_pick})
    return pd.DataFrame(rows)


def daily_watchlist(queue: pd.DataFrame, day: str = WATCHLIST_DAY) -> pd.DataFrame:
    today = queue[queue["call_date"] == pd.Timestamp(day)].copy()
    today["see_by_date"] = today["discharge_date"] + pd.to_timedelta(today["see_by_day"], unit="D")
    today["timing"] = np.where(today["early_share"] >= 0.5, "Early (week 1)", "Later")
    cols = ["patient_id", "department", "discharge_date", "risk_30d", "timing",
            "see_by_date", "original_appointment_day", "appointment_action"]
    return today[cols].sort_values(["see_by_date", "risk_30d"], ascending=[True, False])


# ============================================================================
# FIGURES
# ============================================================================
# Fixed categorical order: color follows the department, never its rank
DEPT_COLORS = {"Cardiology": "#257de0", "General Medicine": "#f47230", "Oncology": "#00b894",
               "Pulmonology": "#f2a600", "Orthopedics": "#ee7fac"}
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titlelocation": "left", "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlecolor": INK,
})


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_km(curves: dict[str, pd.Series], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ends = []
    for dept, cum in curves.items():
        ax.step(cum.index, cum.values, where="post", color=DEPT_COLORS.get(dept, INK_2), lw=2)
        ends.append([dept, cum.values[-1]])
    # Direct labels at the line ends, nudged apart so they never overlap
    ends.sort(key=lambda e: e[1])
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.7)
    for dept, y in ends:
        ax.text(30.5, y, dept, va="center", color=INK, fontsize=9)
    ax.set_xlim(0, 37)
    ax.set_xticks([0, 7, 14, 21, 30])
    ax.set_xlabel("Days since discharge")
    ax.set_ylabel("Readmitted (%)")
    ax.set_title("Cumulative 30-day readmission by department (Kaplan-Meier, train)")
    _save(fig, path)


def plot_calibration(calib: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    hi = max(calib["predicted"].max(), calib["actual"].max()) * 105
    ax.plot([0, hi], [0, hi], color=INK_2, lw=1, ls="--", label="Perfect calibration", zorder=1)
    ax.plot(calib["predicted"] * 100, calib["actual"] * 100, color="#257de0", lw=2,
            marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2,
            label="Model (risk deciles)", zorder=3)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("Predicted 30-day risk (%)")
    ax.set_ylabel("Observed readmission rate (%)")
    ax.set_title("Calibration on the holdout period")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, path)


def plot_capacity(sens: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4))
    bars = ax.bar(sens["calls_per_day"].astype(str), sens["called_on_time"] * 100,
                  color="#257de0", width=0.6, edgecolor="white", linewidth=2)
    for b, v in zip(bars, sens["called_on_time"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{v:.0%}",
                ha="center", color=INK, fontsize=9)
    ax.set_ylim(0, 110)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Nurse calls per day")
    ax.set_ylabel("High-risk patients called on time (%)")
    ax.set_title("How much capacity does the plan need?")
    _save(fig, path)


# ============================================================================
# MAIN: run the full pipeline
# ============================================================================


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def save(df: pd.DataFrame, name: str, index: bool = True) -> None:
    df.to_csv(TABLE_DIR / f"{name}.csv", index=index)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    # ---------------------------------------------------------------- 1. Data
    section("1. Data and time-based split")
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate(seed=RANDOM_STATE).to_csv(DATA_PATH, index=False)
        print(f"Created synthetic data at {DATA_PATH}")
    df = build_features(load_discharges())
    train, test, post = split_by_time(df)
    splits = split_summary(train=train, test=test, post=post)
    print(splits)
    save(splits, "01_splits")

    # ---------------------------------------------------------- 2. Who: risk
    section("2. Who is at risk? Logistic regression (30-day readmission)")
    risk = fit_risk_model(train)
    p = pd.Series(risk.predict_proba(test[FEATURES])[:, 1], index=test.index)
    y = test["readmitted_30d"]
    metrics = discrimination_metrics(y, p)
    for k, v in metrics.items():
        print(f"  {k:<30} {v:.3f}")
    calib = calibration_table(y, p)
    patk = precision_at_k(y, p)
    odds = odds_ratio_table(risk)
    print("\nCalibration by decile:\n", calib.round(3))
    print("\nPrecision at K:\n", patk.round(3).to_string(index=False))
    print("\nOdds ratios:\n", odds.round(2).to_string(index=False))
    save(calib, "02_calibration")
    save(patk, "02_precision_at_k", index=False)
    save(odds, "02_odds_ratios", index=False)
    plot_calibration(calib, FIG_DIR / "calibration.png")
    summary["logistic"] = {k: round(v, 3) for k, v in metrics.items()}
    summary["precision_at_10pct"] = {k: round(float(v), 3) for k, v in patk.iloc[1].drop("top_k").items()}

    # -------------------------------------------------------- 3. When: timing
    section("3. When is the risk? Multinomial timing model + see-by day")
    timing = fit_timing_model(train)
    test = score_patients(timing, test)
    tmetrics = evaluate_timing(timing, train, test)
    for k, v in tmetrics.items():
        print(f"  {k:<38} {v:.3f}")
    seeby = see_by_validation(test)
    dept = department_story(test)
    print("\nSee-by day vs. actual readmission day (readmitted patients):\n", seeby.round(2))
    print("\nBy department:\n", dept.round(2))
    save(seeby, "03_see_by_validation")
    save(dept, "03_department_timing")
    summary["timing"] = {k: round(v, 3) for k, v in tmetrics.items()}

    # ------------------------------------------------- 4. Survival cross-check
    section("4. Survival analysis cross-check (Kaplan-Meier, Cox, stratified Cox)")
    train_s, test_s = to_survival_format(train), to_survival_format(test)
    km = km_by_department(train_s)
    pval = logrank_pvalue(train_s)
    print(km.round(3), f"\n\nLog-rank test across departments: p = {pval:.2e}")
    plot_km(km_curves(train_s), FIG_DIR / "km_by_department.png")
    save(km, "04_km_by_department")

    design = CoxDesign(train_s)
    Xtr, Xte = design.transform(train_s), design.transform(test_s)
    cph = fit_cox(Xtr)
    c_index = cph.score(Xte, scoring_method="concordance_index")
    hr = cph.summary[["exp(coef)", "p"]].rename(columns={"exp(coef)": "hazard_ratio"})
    ph = ph_assumption_test(cph, Xtr)
    print(f"\nCox concordance (test): {c_index:.3f}")
    print("Top hazard ratios:\n", hr.sort_values("hazard_ratio", ascending=False).head(8).round(3))
    print("\nProportional-hazards test (smallest p first):\n", ph.round(4))
    save(hr, "04_cox_hazard_ratios")
    save(ph, "04_ph_test")

    cph_s = fit_stratified_cox(Xtr, train_s)
    test_s = test_s.join(cox_see_by(cph_s, Xte, test_s))
    cox_auc_value = cox_auc(test_s)
    agree = test_s[["see_by_day", "see_by_cox"]].corr(method="spearman").iloc[0, 1]
    print(f"\nStratified Cox 30-day AUC: {cox_auc_value:.3f}")
    print(f"Spearman correlation, multinomial vs. Cox see-by day: {agree:.2f}")
    print("Median see-by day by department (Cox):\n",
          test_s.groupby("department")["see_by_cox"].median().sort_values())
    summary["survival"] = {"logrank_p": float(f"{pval:.2e}"), "cox_c_index": round(c_index, 3),
                           "stratified_cox_auc": round(cox_auc_value, 3),
                           "see_by_rank_agreement": round(agree, 2)}

    # ----------------------------------------------------- 5. Action: outreach
    section("5. From scores to a daily call plan")
    threshold, daily, share = risk_threshold(test)
    print(f"{daily:.1f} discharges/day | capacity {CALL_CAPACITY_PER_DAY} calls/day "
          f"-> call top {share:.0%} | risk threshold {threshold:.1%}")
    test = flag_patients(test, threshold)
    post = flag_patients(score_patients(timing, post), threshold)

    gap = appointment_gap(test)
    print("\nAppointment gap among high-risk patients, usual care (test period):\n", gap.round(3))
    save(gap, "05_appointment_gap")

    queue = run_call_queue(post)
    calls = call_timing_table(queue)
    not_enrolled = 1 - queue["outreach_assigned"].mean()
    print(f"\nHigh-risk patients in launch period: {len(queue):,} | "
          f"called on time: {queue['called_on_time'].mean():.0%}")
    print(calls.round(2))
    print(f"Model high-risk patients that staff did NOT enroll: {not_enrolled:.1%}")
    save(calls, "05_call_timing")

    sens = capacity_sensitivity(post)
    print("\nCapacity sensitivity:\n", sens.round(3).to_string(index=False))
    plot_capacity(sens, FIG_DIR / "capacity_sensitivity.png")
    save(sens, "05_capacity_sensitivity", index=False)

    impact = impact_scenarios(queue, post)
    print("\nImpact scenarios (assumed call effect):\n", impact.round(1).to_string(index=False))
    save(impact, "05_impact_scenarios", index=False)

    watch = daily_watchlist(queue)
    print(f"\nWatchlist for {WATCHLIST_DAY}:\n",
          watch.to_string(index=False, formatters={"risk_30d": "{:.0%}".format}))
    save(watch, "05_watchlist_example", index=False)

    summary["outreach"] = {
        "discharges_per_day": round(daily, 1), "share_called": round(share, 3),
        "risk_threshold": round(threshold, 3), "high_risk_launch_period": len(queue),
        "called_on_time": round(queue["called_on_time"].mean(), 3),
        "high_risk_not_enrolled_by_staff": round(not_enrolled, 3),
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nTables, figures and summary.json written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
