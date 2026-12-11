"""Run the full readmission risk + timing pipeline end to end.

    python scripts/generate_synthetic_data.py   # once, creates data/discharges.csv
    python run_pipeline.py                      # prints results, writes outputs/
"""
from __future__ import annotations

import json
import warnings

import pandas as pd

from readmission import config, data, outreach, plots, risk_model, survival, timing_model

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def save(df: pd.DataFrame, name: str, index: bool = True) -> None:
    df.to_csv(config.TABLE_DIR / f"{name}.csv", index=index)


def main() -> None:
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    # ---------------------------------------------------------------- 1. Data
    section("1. Data and time-based split")
    df = data.build_features(data.load_discharges())
    train, test, post = data.split_by_time(df)
    splits = data.split_summary(train=train, test=test, post=post)
    print(splits)
    save(splits, "01_splits")

    # ---------------------------------------------------------- 2. Who: risk
    section("2. Who is at risk? Logistic regression (30-day readmission)")
    risk = risk_model.fit_risk_model(train)
    p = pd.Series(risk.predict_proba(test[config.FEATURES])[:, 1], index=test.index)
    y = test["readmitted_30d"]
    metrics = risk_model.discrimination_metrics(y, p)
    for k, v in metrics.items():
        print(f"  {k:<30} {v:.3f}")
    calib = risk_model.calibration_table(y, p)
    patk = risk_model.precision_at_k(y, p)
    odds = risk_model.odds_ratio_table(risk)
    print("\nCalibration by decile:\n", calib.round(3))
    print("\nPrecision at K:\n", patk.round(3).to_string(index=False))
    print("\nOdds ratios:\n", odds.round(2).to_string(index=False))
    save(calib, "02_calibration")
    save(patk, "02_precision_at_k", index=False)
    save(odds, "02_odds_ratios", index=False)
    plots.plot_calibration(calib, config.FIG_DIR / "calibration.png")
    summary["logistic"] = {k: round(v, 3) for k, v in metrics.items()}
    summary["precision_at_10pct"] = {k: round(float(v), 3) for k, v in patk.iloc[1].drop("top_k").items()}

    # -------------------------------------------------------- 3. When: timing
    section("3. When is the risk? Multinomial timing model + see-by day")
    timing = timing_model.fit_timing_model(train)
    test = timing_model.score_patients(timing, test)
    tmetrics = timing_model.evaluate_timing(timing, train, test)
    for k, v in tmetrics.items():
        print(f"  {k:<38} {v:.3f}")
    seeby = timing_model.see_by_validation(test)
    dept = timing_model.department_story(test)
    print("\nSee-by day vs. actual readmission day (readmitted patients):\n", seeby.round(2))
    print("\nBy department:\n", dept.round(2))
    save(seeby, "03_see_by_validation")
    save(dept, "03_department_timing")
    summary["timing"] = {k: round(v, 3) for k, v in tmetrics.items()}

    # ------------------------------------------------- 4. Survival cross-check
    section("4. Survival analysis cross-check (Kaplan-Meier, Cox, stratified Cox)")
    train_s, test_s = survival.to_survival_format(train), survival.to_survival_format(test)
    km = survival.km_by_department(train_s)
    pval = survival.logrank_pvalue(train_s)
    print(km.round(3), f"\n\nLog-rank test across departments: p = {pval:.2e}")
    plots.plot_km(survival.km_curves(train_s), config.FIG_DIR / "km_by_department.png")
    save(km, "04_km_by_department")

    design = survival.CoxDesign(train_s)
    Xtr, Xte = design.transform(train_s), design.transform(test_s)
    cph = survival.fit_cox(Xtr)
    c_index = cph.score(Xte, scoring_method="concordance_index")
    hr = cph.summary[["exp(coef)", "p"]].rename(columns={"exp(coef)": "hazard_ratio"})
    ph = survival.ph_assumption_test(cph, Xtr)
    print(f"\nCox concordance (test): {c_index:.3f}")
    print("Top hazard ratios:\n", hr.sort_values("hazard_ratio", ascending=False).head(8).round(3))
    print("\nProportional-hazards test (smallest p first):\n", ph.round(4))
    save(hr, "04_cox_hazard_ratios")
    save(ph, "04_ph_test")

    cph_s = survival.fit_stratified_cox(Xtr, train_s)
    test_s = test_s.join(survival.cox_see_by(cph_s, Xte, test_s))
    cox_auc = survival.cox_auc(test_s)
    agree = test_s[["see_by_day", "see_by_cox"]].corr(method="spearman").iloc[0, 1]
    print(f"\nStratified Cox 30-day AUC: {cox_auc:.3f}")
    print(f"Spearman correlation, multinomial vs. Cox see-by day: {agree:.2f}")
    print("Median see-by day by department (Cox):\n",
          test_s.groupby("department")["see_by_cox"].median().sort_values())
    summary["survival"] = {"logrank_p": float(f"{pval:.2e}"), "cox_c_index": round(c_index, 3),
                           "stratified_cox_auc": round(cox_auc, 3),
                           "see_by_rank_agreement": round(agree, 2)}

    # ----------------------------------------------------- 5. Action: outreach
    section("5. From scores to a daily call plan")
    threshold, daily, share = outreach.risk_threshold(test)
    print(f"{daily:.1f} discharges/day | capacity {config.CALL_CAPACITY_PER_DAY} calls/day "
          f"-> call top {share:.0%} | risk threshold {threshold:.1%}")
    test = outreach.flag_patients(test, threshold)
    post = outreach.flag_patients(timing_model.score_patients(timing, post), threshold)

    gap = outreach.appointment_gap(test)
    print("\nAppointment gap among high-risk patients, usual care (test period):\n", gap.round(3))
    save(gap, "05_appointment_gap")

    queue = outreach.run_call_queue(post)
    calls = outreach.call_timing_table(queue)
    not_enrolled = 1 - queue["outreach_assigned"].mean()
    print(f"\nHigh-risk patients in launch period: {len(queue):,} | "
          f"called on time: {queue['called_on_time'].mean():.0%}")
    print(calls.round(2))
    print(f"Model high-risk patients that staff did NOT enroll: {not_enrolled:.1%}")
    save(calls, "05_call_timing")

    sens = outreach.capacity_sensitivity(post)
    print("\nCapacity sensitivity:\n", sens.round(3).to_string(index=False))
    plots.plot_capacity(sens, config.FIG_DIR / "capacity_sensitivity.png")
    save(sens, "05_capacity_sensitivity", index=False)

    impact = outreach.impact_scenarios(queue, post)
    print("\nImpact scenarios (assumed call effect):\n", impact.round(1).to_string(index=False))
    save(impact, "05_impact_scenarios", index=False)

    watch = outreach.daily_watchlist(queue)
    print(f"\nWatchlist for {config.WATCHLIST_DAY}:\n",
          watch.to_string(index=False, formatters={"risk_30d": "{:.0%}".format}))
    save(watch, "05_watchlist_example", index=False)

    summary["outreach"] = {
        "discharges_per_day": round(daily, 1), "share_called": round(share, 3),
        "risk_threshold": round(threshold, 3), "high_risk_launch_period": len(queue),
        "called_on_time": round(queue["called_on_time"].mean(), 3),
        "high_risk_not_enrolled_by_staff": round(not_enrolled, 3),
    }
    (config.OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nTables, figures and summary.json written to {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
