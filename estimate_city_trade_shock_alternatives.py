from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from helpers import ANALYSIS_DIR, FIG_DIR, TABLE_DIR, ensure_dirs, ym_to_index


EVENT_MONTH = "2018-07"
EVENT_LOWER = -12
EVENT_UPPER = 17

def event_name(event_bin: int) -> str:
    prefix = "m" if event_bin < 0 else "p"
    return f"evt_{prefix}{abs(event_bin)}"


def factorize_codes(values: pd.Series) -> tuple[np.ndarray, int]:
    codes, uniques = pd.factorize(values, sort=True)
    return codes.astype(np.int64), len(uniques)


def group_means(matrix: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    counts = np.bincount(codes, minlength=n_groups).astype(float)
    out = np.empty_like(matrix)
    for col in range(matrix.shape[1]):
        sums = np.bincount(codes, weights=matrix[:, col], minlength=n_groups)
        out[:, col] = sums[codes] / counts[codes]
    return out


def absorb_fixed_effects(
    matrix: np.ndarray,
    fe_groups: list[tuple[np.ndarray, int]],
    tol: float = 1e-10,
    max_iter: int = 200,
) -> np.ndarray:
    values = matrix.astype(float).copy()
    for _ in range(max_iter):
        old = values.copy()
        for codes, n_groups in fe_groups:
            values -= group_means(values, codes, n_groups)
        if np.max(np.abs(values - old)) < tol:
            break
    return values


def absorbed_clustered_ols(
    y: np.ndarray,
    x: np.ndarray,
    fe_groups: list[tuple[np.ndarray, int]],
    cluster_codes: np.ndarray,
    k_params: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    transformed = absorb_fixed_effects(np.column_stack([y, x]), fe_groups)
    y_tilde = transformed[:, 0]
    x_tilde = transformed[:, 1:]

    xx_inv = np.linalg.pinv(x_tilde.T @ x_tilde)
    beta = xx_inv @ (x_tilde.T @ y_tilde)
    resid = y_tilde - x_tilde @ beta

    meat = np.zeros((x_tilde.shape[1], x_tilde.shape[1]))
    for cluster in np.unique(cluster_codes):
        mask = cluster_codes == cluster
        xu = x_tilde[mask].T @ resid[mask]
        meat += np.outer(xu, xu)

    n_clusters = len(np.unique(cluster_codes))
    n_obs = len(y_tilde)
    correction = (n_clusters / (n_clusters - 1)) * ((n_obs - 1) / (n_obs - k_params))
    cov = correction * (xx_inv @ meat @ xx_inv)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    z_stat = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    pvalue = 2 * stats.norm.sf(np.abs(z_stat))
    return beta, se, pvalue, cov


def build_city_unit_panel(panel: pd.DataFrame, exposure: pd.DataFrame) -> pd.DataFrame:
    units = panel[["city", "source"]].drop_duplicates().copy()
    months = sorted(panel["ym"].unique().tolist())
    city_unit_month = units.assign(key=1).merge(
        pd.DataFrame({"ym": months, "key": 1}),
        on="key",
    ).drop(columns="key")

    out = city_unit_month.merge(panel, on=["city", "source", "ym"], how="left")
    out["postings"] = out["postings"].fillna(0.0)
    out["log1p_postings"] = np.log1p(out["postings"])
    out["unit"] = out["city"] + "::" + out["source"]
    out["month_index"] = out["ym"].map(ym_to_index)
    out["event_time"] = out["month_index"] - ym_to_index(EVENT_MONTH)
    out = out.merge(exposure[["city", "us_export_share_2014"]], on="city", how="left")
    out = out.sort_values(["city", "source", "ym"]).reset_index(drop=True)
    out["log1p_postings_yoy"] = out.groupby(["city", "source"])["log1p_postings"].diff(12)
    return out


def build_city_panel(panel: pd.DataFrame, exposure: pd.DataFrame) -> pd.DataFrame:
    agg = panel.groupby(["city", "ym"]).agg(
        postings=("postings", "sum"),
        sources_active=("source", "nunique"),
    ).reset_index()

    cities = pd.DataFrame({"city": sorted(exposure["city"].dropna().unique().tolist())})
    months = pd.DataFrame({"ym": sorted(panel["ym"].unique().tolist())})
    city_month = cities.assign(key=1).merge(months.assign(key=1), on="key").drop(columns="key")

    out = city_month.merge(agg, on=["city", "ym"], how="left")
    out["postings"] = out["postings"].fillna(0.0)
    out["sources_active"] = out["sources_active"].fillna(0.0)
    out["log1p_postings"] = np.log1p(out["postings"])
    out["month_index"] = out["ym"].map(ym_to_index)
    out["event_time"] = out["month_index"] - ym_to_index(EVENT_MONTH)
    out = out.merge(exposure[["city", "us_export_share_2014"]], on="city", how="left")
    out = out.sort_values(["city", "ym"]).reset_index(drop=True)
    out["log1p_postings_yoy"] = out.groupby("city")["log1p_postings"].diff(12)
    return out


def city_baseline_did(unit_panel: pd.DataFrame) -> pd.DataFrame:
    sample = unit_panel.loc[
        unit_panel["log1p_postings_yoy"].notna()
        & unit_panel["us_export_share_2014"].notna()
        & unit_panel["city"].notna()
    ].copy()
    sample["post"] = (sample["ym"] >= EVENT_MONTH).astype(int)
    sample["exposure_post"] = sample["us_export_share_2014"] * sample["post"]

    city_codes, n_city = factorize_codes(sample["city"])
    unit_codes, n_unit = factorize_codes(sample["unit"])
    ym_codes, n_ym = factorize_codes(sample["ym"])
    source_month_codes, n_source_month = factorize_codes(
        sample["source"].astype(str) + "::" + sample["ym"].astype(str)
    )

    rows: list[dict[str, float | int | str]] = []
    y = sample["log1p_postings_yoy"].to_numpy()
    x = sample[["exposure_post"]].to_numpy()
    specs = {
        "unit_month_fe": {
            "fe_groups": [(unit_codes, n_unit), (ym_codes, n_ym)],
            "k_params": 1 + 1 + (n_unit - 1) + (n_ym - 1),
        },
        "unit_source_month_fe": {
            "fe_groups": [(unit_codes, n_unit), (source_month_codes, n_source_month)],
            "k_params": 1 + 1 + (n_unit - 1) + (n_source_month - 1),
        },
    }
    for spec_name, spec in specs.items():
        beta, se, pvalue, _ = absorbed_clustered_ols(
            y=y,
            x=x,
            fe_groups=spec["fe_groups"],
            cluster_codes=city_codes,
            k_params=spec["k_params"],
        )
        rows.append(
            {
                "outcome": "log1p_postings_yoy",
                "specification": spec_name,
                "term": "exposure_post",
                "coef": float(beta[0]),
                "se": float(se[0]),
                "pvalue": float(pvalue[0]),
                "n": int(len(sample)),
                "n_clusters": int(n_city),
            }
        )
    return pd.DataFrame(rows)


def city_dynamic_window_did(unit_panel: pd.DataFrame) -> pd.DataFrame:
    sample = unit_panel.loc[
        unit_panel["log1p_postings_yoy"].notna()
        & unit_panel["us_export_share_2014"].notna()
        & unit_panel["city"].notna()
    ].copy()
    sample["early_post"] = ((sample["event_time"] >= 0) & (sample["event_time"] <= 11)).astype(int)
    sample["late_post"] = (sample["event_time"] >= 12).astype(int)
    sample["exp_early"] = sample["us_export_share_2014"] * sample["early_post"]
    sample["exp_late"] = sample["us_export_share_2014"] * sample["late_post"]

    city_codes, n_city = factorize_codes(sample["city"])
    unit_codes, n_unit = factorize_codes(sample["unit"])
    ym_codes, n_ym = factorize_codes(sample["ym"])
    source_month_codes, n_source_month = factorize_codes(
        sample["source"].astype(str) + "::" + sample["ym"].astype(str)
    )

    rows: list[dict[str, float | int | str]] = []
    y = sample["log1p_postings_yoy"].to_numpy()
    x = sample[["exp_early", "exp_late"]].to_numpy()
    specs = {
        "unit_month_fe": {
            "fe_groups": [(unit_codes, n_unit), (ym_codes, n_ym)],
            "k_params": 1 + 2 + (n_unit - 1) + (n_ym - 1),
        },
        "unit_source_month_fe": {
            "fe_groups": [(unit_codes, n_unit), (source_month_codes, n_source_month)],
            "k_params": 1 + 2 + (n_unit - 1) + (n_source_month - 1),
        },
    }
    for spec_name, spec in specs.items():
        beta, se, pvalue, _ = absorbed_clustered_ols(
            y=y,
            x=x,
            fe_groups=spec["fe_groups"],
            cluster_codes=city_codes,
            k_params=spec["k_params"],
        )
        for idx, term in enumerate(["exp_early", "exp_late"]):
            rows.append(
                {
                    "outcome": "log1p_postings_yoy",
                    "specification": spec_name,
                    "term": term,
                    "coef": float(beta[idx]),
                    "se": float(se[idx]),
                    "pvalue": float(pvalue[idx]),
                    "n": int(len(sample)),
                    "n_clusters": int(n_city),
                }
            )
    return pd.DataFrame(rows)


def city_light_event_study(city_panel: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    sample = city_panel.loc[
        city_panel["log1p_postings_yoy"].notna()
        & city_panel["us_export_share_2014"].notna()
        & city_panel["city"].notna()
    ].copy()
    sample["event_bin"] = sample["event_time"].clip(lower=EVENT_LOWER, upper=EVENT_UPPER)
    sample = sample.loc[sample["event_bin"] != -1].copy()

    terms: list[str] = []
    mapping: dict[str, int] = {}
    for event_bin in sorted(sample["event_bin"].unique()):
        event_bin = int(event_bin)
        col = event_name(event_bin)
        sample[col] = np.where(sample["event_bin"] == event_bin, sample["us_export_share_2014"], 0.0)
        terms.append(col)
        mapping[col] = event_bin

    city_codes, n_city = factorize_codes(sample["city"])
    ym_codes, n_ym = factorize_codes(sample["ym"])
    x = sample[terms].to_numpy()
    y = sample["log1p_postings_yoy"].to_numpy()
    beta, se, pvalue, cov = absorbed_clustered_ols(
        y=y,
        x=x,
        fe_groups=[(city_codes, n_city), (ym_codes, n_ym)],
        cluster_codes=city_codes,
        k_params=1 + len(terms) + (n_city - 1) + (n_ym - 1),
    )

    rows: list[dict[str, float | int | str]] = []
    for idx, (col, event_bin) in enumerate(sorted(mapping.items(), key=lambda item: item[1])):
        rows.append(
            {
                "specification": "city_month_fe",
                "event_time": int(event_bin),
                "coef": float(beta[idx]),
                "se": float(se[idx]),
                "pvalue": float(pvalue[idx]),
                "ci_low": float(beta[idx] - 1.96 * se[idx]),
                "ci_high": float(beta[idx] + 1.96 * se[idx]),
                "n": int(len(sample)),
                "n_clusters": int(n_city),
            }
        )

    pre_terms = [idx for idx, (_, event_bin) in enumerate(sorted(mapping.items(), key=lambda item: item[1])) if event_bin <= -2]
    pretrend_pvalue = np.nan
    if pre_terms:
        restriction = np.eye(len(terms))[pre_terms]
        wald = float(
            (restriction @ beta).T
            @ np.linalg.pinv(restriction @ cov @ restriction.T)
            @ (restriction @ beta)
        )
        pretrend_pvalue = float(stats.chi2.sf(wald, len(pre_terms)))
    return pd.DataFrame(rows), pretrend_pvalue


def exposure_plot(exposure: pd.DataFrame, out_path: Path) -> None:
    work = exposure.sort_values("us_export_share_2014", ascending=False).reset_index(drop=True)
    work["rank"] = np.arange(1, len(work) + 1)
    plt.figure(figsize=(9, 4.8))
    plt.bar(work["rank"], work["us_export_share_2014"], color="#24577A", width=0.8)
    plt.xlabel("City rank by 2014 US exposure")
    plt.ylabel("US export share in 2014")
    plt.title("City Exposure Distribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def high_low_path_plot(city_panel: pd.DataFrame, exposure: pd.DataFrame, out_path: Path) -> None:
    median_exposure = float(exposure["us_export_share_2014"].median())
    work = city_panel.loc[
        city_panel["log1p_postings_yoy"].notna(),
        ["city", "ym", "month_index", "log1p_postings_yoy"],
    ].copy()
    work = work.merge(exposure[["city", "us_export_share_2014"]], on="city", how="left")
    work["group"] = np.where(work["us_export_share_2014"] >= median_exposure, "High exposure", "Low exposure")
    plot_df = work.groupby(["ym", "month_index", "group"])["log1p_postings_yoy"].mean().reset_index()
    tick_df = plot_df[["ym", "month_index"]].drop_duplicates().sort_values("month_index").reset_index(drop=True)

    plt.figure(figsize=(9, 5))
    for group, color in [("High exposure", "#C84C09"), ("Low exposure", "#24577A")]:
        sub = plot_df.loc[plot_df["group"] == group].sort_values("month_index")
        plt.plot(sub["month_index"], sub["log1p_postings_yoy"], label=group, color=color, linewidth=2.2)
    plt.axvline(ym_to_index(EVENT_MONTH), color="black", linestyle="--", linewidth=1.0)
    tick_positions = tick_df["month_index"].iloc[::6].tolist()
    tick_labels = tick_df["ym"].iloc[::6].tolist()
    plt.xticks(tick_positions, tick_labels, rotation=45, ha="right")
    plt.ylabel("Average year-on-year log posting growth")
    plt.title("City Posting Growth by Exposure Group")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def did_coef_plot(did_table: pd.DataFrame, out_path: Path) -> None:
    work = did_table.copy()
    label_map = {
        "unit_month_fe": "City-platform FE + month FE",
        "unit_source_month_fe": "City-platform FE + platform x month FE",
    }
    work["label"] = work["specification"].map(label_map)

    plt.figure(figsize=(8, 4.5))
    plt.errorbar(
        work["coef"],
        work["label"],
        xerr=1.96 * work["se"],
        fmt="o",
        color="#0B6E4F",
        capsize=4,
    )
    plt.axvline(0, color="black", linestyle="--", linewidth=1.0)
    plt.xlabel("Coefficient on exposure x post")
    plt.title("City DID Estimates Across Fixed-Effect Specifications")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def dynamic_window_plot(dynamic_table: pd.DataFrame, out_path: Path) -> None:
    work = dynamic_table.copy()
    term_map = {"exp_early": "Jul 2018-Jun 2019", "exp_late": "Jul 2019-Dec 2019"}
    spec_map = {
        "unit_month_fe": "Month FE",
        "unit_source_month_fe": "Platform x month FE",
    }
    work["label"] = work["specification"].map(spec_map) + ": " + work["term"].map(term_map)
    work["sort_order"] = work["specification"].map({"unit_month_fe": 0, "unit_source_month_fe": 1}) * 10 + work["term"].map({"exp_early": 0, "exp_late": 1})
    work = work.sort_values("sort_order")

    plt.figure(figsize=(8.5, 4.8))
    plt.errorbar(
        work["coef"],
        work["label"],
        xerr=1.96 * work["se"],
        fmt="o",
        color="#C84C09",
        capsize=4,
    )
    plt.axvline(0, color="black", linestyle="--", linewidth=1.0)
    plt.xlabel("Coefficient on exposure x period")
    plt.title("City DID Estimates by Post-Shock Window")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def event_study_plot(event_table: pd.DataFrame, out_path: Path) -> None:
    work = event_table.sort_values("event_time")
    plt.figure(figsize=(9, 5))
    plt.errorbar(
        work["event_time"],
        work["coef"],
        yerr=1.96 * work["se"],
        fmt="o",
        color="#7A1F1F",
        capsize=4,
    )
    plt.axhline(0, color="black", linestyle="--", linewidth=1.0)
    plt.axvline(-1, color="#24577A", linestyle=":", linewidth=1.0)
    plt.xlabel("Months relative to July 2018")
    plt.ylabel("Coefficient on exposure x event month")
    plt.title("City Event Study with City and Month Fixed Effects")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def write_option_note(
    did_table: pd.DataFrame,
    dynamic_table: pd.DataFrame,
    event_table: pd.DataFrame | None,
    pretrend_pvalue: float | None,
    out_path: Path,
) -> None:
    did_row_1 = did_table.loc[did_table["specification"] == "unit_month_fe"].iloc[0]
    did_row_2 = did_table.loc[did_table["specification"] == "unit_source_month_fe"].iloc[0]
    early_row = dynamic_table.loc[
        (dynamic_table["specification"] == "unit_month_fe") & (dynamic_table["term"] == "exp_early")
    ].iloc[0]
    late_row = dynamic_table.loc[
        (dynamic_table["specification"] == "unit_month_fe") & (dynamic_table["term"] == "exp_late")
    ].iloc[0]

    lines = [
        "# City-level analysis options",
        "",
        "## Option 1: DID only",
        "Use the two successful city-level DID specifications and the supporting figures only.",
        f"- unit_month_fe: {did_row_1['coef']:.3f} (s.e. {did_row_1['se']:.3f})",
        f"- unit_source_month_fe: {did_row_2['coef']:.3f} (s.e. {did_row_2['se']:.3f})",
        f"- early post window: {early_row['coef']:.3f} (s.e. {early_row['se']:.3f})",
        f"- late post window: {late_row['coef']:.3f} (s.e. {late_row['se']:.3f})",
        "",
        "## Option 2: Add light city event study",
        "Use the same DID results and add the event-study specification with C(city) + C(ym).",
    ]
    if event_table is not None and pretrend_pvalue is not None:
        post_rows = event_table.loc[event_table["event_time"] >= 0]
        strongest_post = post_rows.loc[post_rows["coef"].idxmin()]
        lines.extend(
            [
                f"- joint pre-trend p-value: {pretrend_pvalue:.3f}",
                f"- most negative post coefficient: month {int(strongest_post['event_time'])}, coef {strongest_post['coef']:.3f}, s.e. {strongest_post['se']:.3f}",
            ]
        )
    else:
        lines.append("- event study was not run in this mode.")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate city-level trade-shock DID results and an optional lighter event study.",
    )
    parser.add_argument(
        "--mode",
        choices=["did_only", "light_event_study", "both"],
        default="both",
        help="did_only skips the event study; both/light_event_study run the lighter city event study.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()

    print("Loading city-level inputs...")
    city_exposure = pd.read_csv(ANALYSIS_DIR / "city_us_export_exposure_2014.csv")
    city_panel_raw = pd.read_csv(ANALYSIS_DIR / "city_month_source_postings_2016_2019.csv")

    print("Building balanced city panels...")
    city_unit_panel = build_city_unit_panel(city_panel_raw, city_exposure)
    city_panel = build_city_panel(city_panel_raw, city_exposure)

    print("Estimating city DID specifications...")
    did_table = city_baseline_did(city_unit_panel)
    print("Estimating dynamic-window city DID specifications...")
    dynamic_table = city_dynamic_window_did(city_unit_panel)

    did_table.to_csv(TABLE_DIR / "city_did_results_option1.csv", index=False)
    dynamic_table.to_csv(TABLE_DIR / "city_dynamic_window_results.csv", index=False)

    exposure_plot(city_exposure, FIG_DIR / "city_exposure_distribution.png")
    high_low_path_plot(city_panel, city_exposure, FIG_DIR / "city_high_low_exposure_yoy_paths.png")
    did_coef_plot(did_table, FIG_DIR / "city_did_spec_comparison.png")
    dynamic_window_plot(dynamic_table, FIG_DIR / "city_dynamic_window_plot.png")

    event_table: pd.DataFrame | None = None
    pretrend_pvalue: float | None = None
    if args.mode in {"light_event_study", "both"}:
        print("Estimating light city event study...")
        event_table, pretrend_pvalue = city_light_event_study(city_panel)
        event_table.to_csv(TABLE_DIR / "city_event_study_light_yoy.csv", index=False)
        pd.DataFrame(
            [{"specification": "city_month_fe", "metric": "pretrend_joint_pvalue", "value": pretrend_pvalue}]
        ).to_csv(TABLE_DIR / "city_event_study_light_diagnostics.csv", index=False)
        event_study_plot(event_table, FIG_DIR / "city_event_study_light_yoy.png")

    write_option_note(
        did_table=did_table,
        dynamic_table=dynamic_table,
        event_table=event_table,
        pretrend_pvalue=pretrend_pvalue,
        out_path=TABLE_DIR / "city_analysis_options.md",
    )

    print("\nCity DID results")
    print(did_table[["specification", "coef", "se", "pvalue", "n_clusters"]].to_string(index=False))

    print("\nCity dynamic-window DID results")
    print(dynamic_table[["specification", "term", "coef", "se", "pvalue"]].to_string(index=False))

    if event_table is not None and pretrend_pvalue is not None:
        print(f"\nCity light event-study joint pre-trend p-value: {pretrend_pvalue:.3f}")

    print(f"\nSaved tables to {TABLE_DIR}")
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
