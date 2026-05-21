from __future__ import annotations

import io
import zipfile

import pandas as pd

from helpers import ANALYSIS_DIR, CUSTOMS_2014, ensure_dirs, province_from_ent_code


def main() -> None:
    ensure_dirs()
    total_by_province: dict[str, float] = {}
    us_by_province: dict[str, float] = {}

    with zipfile.ZipFile(CUSTOMS_2014) as zf:
        dta_files = sorted([name for name in zf.namelist() if name.endswith(".dta")], key=lambda x: int(x.split(".")[0]))
        for i, name in enumerate(dta_files, start=1):
            with zf.open(name) as handle:
                raw = handle.read()
            df = pd.read_stata(io.BytesIO(raw), convert_categoricals=False)
            df = df[
                [
                    "进出口分类代码_ImpExpTypeCd",
                    "产消国名称_PrdMktCntryNm",
                    "金额_美元_Sum_USD",
                    "经营单位代码_EntCd",
                ]
            ].copy()
            df["province"] = df["经营单位代码_EntCd"].apply(province_from_ent_code)
            df["trade_value"] = pd.to_numeric(df["金额_美元_Sum_USD"], errors="coerce")
            df["is_export"] = df["进出口分类代码_ImpExpTypeCd"].astype(str).str.strip().eq("0")
            df = df.loc[df["is_export"] & df["province"].notna() & df["trade_value"].notna()].copy()
            prov_total = df.groupby("province")["trade_value"].sum()
            prov_us = df.loc[df["产消国名称_PrdMktCntryNm"].astype(str) == "美国"].groupby("province")["trade_value"].sum()

            for province, value in prov_total.items():
                total_by_province[province] = total_by_province.get(province, 0.0) + float(value)
            for province, value in prov_us.items():
                us_by_province[province] = us_by_province.get(province, 0.0) + float(value)

            if i % 25 == 0 or i == len(dta_files):
                print(f"processed_customs_files={i}/{len(dta_files)}", flush=True)

    provinces = sorted(total_by_province)
    rows = []
    for province in provinces:
        total = total_by_province.get(province, 0.0)
        us = us_by_province.get(province, 0.0)
        rows.append(
            {
                "province": province,
                "exports_total_usd_2014": total,
                "exports_us_usd_2014": us,
                "us_export_share_2014": us / total if total > 0 else 0.0,
            }
        )

    out = pd.DataFrame(rows).sort_values("us_export_share_2014", ascending=False).reset_index(drop=True)
    out.to_csv(ANALYSIS_DIR / "province_us_export_exposure_2014.csv", index=False)
    print(f"Saved exposure file to {ANALYSIS_DIR / 'province_us_export_exposure_2014.csv'}")


if __name__ == "__main__":
    main()
