from __future__ import annotations

import csv
from collections import defaultdict

import pandas as pd

from helpers import (
    ANALYSIS_DIR,
    RAW_POSTINGS,
    STABLE_SOURCES_2016_2019,
    bachelor_plus,
    ensure_dirs,
    infer_province,
    infer_city,
    is_entry_level,
    parse_ym,
    salary_midpoint,
)


START = "2016-01"
END = "2019-12"
VALID_YEARS = {"2016", "2017", "2018", "2019"}


def main() -> None:
    ensure_dirs()

    # 省级聚合（原有）
    prov_agg: dict[tuple[str, str, str], dict[str, float]] = defaultdict(
        lambda: {
            "postings": 0.0,
            "wage_sum": 0.0,
            "wage_n": 0.0,
            "bachelor_sum": 0.0,
            "entry_sum": 0.0,
        }
    )

    # 城市级聚合（新增）
    city_agg: dict[tuple[str, str, str], dict[str, float]] = defaultdict(
        lambda: {
            "postings": 0.0,
            "wage_sum": 0.0,
            "wage_n": 0.0,
            "bachelor_sum": 0.0,
            "entry_sum": 0.0,
        }
    )

    with open(RAW_POSTINGS, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        idx = {name: i for i, name in enumerate(header)}

        for n, row in enumerate(reader, start=1):
            year = row[idx["招聘发布年份"]].strip()[:4]
            if year not in VALID_YEARS:
                continue

            source = row[idx["来源"]].strip()
            if source not in STABLE_SOURCES_2016_2019:
                continue

            ym = parse_ym(row[idx["招聘发布日期"]])
            if ym is None or ym < START or ym > END:
                continue

            work_city_raw = row[idx["工作城市"]]
            work_loc_raw = row[idx["工作地点"]]
            company_loc_raw = row[idx["公司地点"]]

            province = infer_province(work_city_raw, work_loc_raw, company_loc_raw)
            city = infer_city(work_city_raw, work_loc_raw, company_loc_raw)

            wage = salary_midpoint(row[idx["最低月薪"]], row[idx["最高月薪"]])
            is_bach = float(bachelor_plus(row[idx["学历要求"]]))
            is_entry = float(is_entry_level(row[idx["要求经验"]]))

            # 省级聚合
            if province is not None:
                slot = prov_agg[(province, ym, source)]
                slot["postings"] += 1.0
                if wage is not None:
                    slot["wage_sum"] += wage
                    slot["wage_n"] += 1.0
                slot["bachelor_sum"] += is_bach
                slot["entry_sum"] += is_entry

            # 城市级聚合
            if city is not None:
                slot = city_agg[(city, ym, source)]
                slot["postings"] += 1.0
                if wage is not None:
                    slot["wage_sum"] += wage
                    slot["wage_n"] += 1.0
                slot["bachelor_sum"] += is_bach
                slot["entry_sum"] += is_entry

            if n % 1_000_000 == 0:
                print(f"read_rows={n}", flush=True)

    # 省级输出（原有）
    prov_rows = []
    for (province, ym, source), slot in prov_agg.items():
        postings = slot["postings"]
        prov_rows.append(
            {
                "province": province,
                "ym": ym,
                "source": source,
                "postings": postings,
                "mean_wage": slot["wage_sum"] / slot["wage_n"] if slot["wage_n"] > 0 else float("nan"),
                "bachelor_share": slot["bachelor_sum"] / postings if postings > 0 else float("nan"),
                "entry_level_share": slot["entry_sum"] / postings if postings > 0 else float("nan"),
            }
        )
    pd.DataFrame(prov_rows).sort_values(
        ["province", "source", "ym"]
    ).reset_index(drop=True).to_csv(
        ANALYSIS_DIR / "province_month_source_postings_2016_2019.csv", index=False
    )
    print(f"Saved province panel: {len(prov_rows)} rows")

    # 城市级输出（新增）
    city_rows = []
    for (city, ym, source), slot in city_agg.items():
        postings = slot["postings"]
        city_rows.append(
            {
                "city": city,
                "ym": ym,
                "source": source,
                "postings": postings,
                "mean_wage": slot["wage_sum"] / slot["wage_n"] if slot["wage_n"] > 0 else float("nan"),
                "bachelor_share": slot["bachelor_sum"] / postings if postings > 0 else float("nan"),
                "entry_level_share": slot["entry_sum"] / postings if postings > 0 else float("nan"),
            }
        )
    pd.DataFrame(city_rows).sort_values(
        ["city", "source", "ym"]
    ).reset_index(drop=True).to_csv(
        ANALYSIS_DIR / "city_month_source_postings_2016_2019.csv", index=False
    )
    print(f"Saved city panel: {len(city_rows)} rows")


if __name__ == "__main__":
    main()
