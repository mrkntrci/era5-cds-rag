"""Download a tiny ERA5 sample in GRIB and NetCDF for the xarray demo (needs ~/.cdsapirc and an
accepted ERA5 licence on the CDS website).

Request: 2 m temperature + total precipitation, 1 day, 4 time steps, small box around Bonn.
That's a few hundred KB, which is polite to the CDS queue and quick.
"""
import zipfile
from pathlib import Path

import cdsapi

OUT = Path(__file__).resolve().parents[1] / "data" / "era5"
OUT.mkdir(parents=True, exist_ok=True)

request = {
    "product_type": ["reanalysis"],
    "variable": ["2m_temperature", "total_precipitation"],
    "year": ["2024"], "month": ["07"], "day": ["01"],
    "time": ["00:00", "06:00", "12:00", "18:00"],
    "area": [52, 5, 49, 9],          # North, West, South, East
    "download_format": "unarchived",
}

client = cdsapi.Client()
for fmt, ext in [("grib", "grib"), ("netcdf", "nc")]:
    target = OUT / f"era5_t2m_tp_bonn_20240701.{ext}"
    if target.exists():
        print("exists:", target)
        continue
    client.retrieve("reanalysis-era5-single-levels", {**request, "data_format": fmt}, str(target))
    # The CDS may still return a zip (e.g. NetCDF split by step type: instantaneous t2m vs accumulated tp).
    if zipfile.is_zipfile(target):
        folder = target.with_suffix("")
        zipfile.ZipFile(target).extractall(folder)
        print(f"received a zip -> extracted to {folder}: {sorted(p.name for p in folder.iterdir())}")
    print("saved:", target)
