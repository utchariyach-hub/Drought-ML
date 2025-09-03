from pathlib import Path
import geopandas as gpd
import rasterio
from rasterio.mask import mask
import rasterio.warp
from shapely.geometry import mapping
import numpy as np
import pandas as pd

# Input paths
landuse_fp = "data/landuse_economic.geojson"
dri_dir = Path("data")
output_csv_dir = Path("results")
output_csv_dir.mkdir(parents=True, exist_ok=True)

# Load land use polygon and filter
gdf = gpd.read_file(landuse_fp)
gdf = gdf[gdf.geometry.notnull()]

# Define target CRS (meters)
target_crs = "EPSG:32647"

# Helper: Classify DRI value into 5 levels
def classify_dri(val):
    if val is None:
        return None
    if val <= 20:
        return "Severe drought risk"
    elif val <= 40:
        return "High drought risk"
    elif val <= 60:
        return "Moderate drought risk"
    elif val <= 80:
        return "Mild drought risk"
    else:
        return "Low drought risk"


# Reproject polygon
gdf_projected = gdf.to_crs(target_crs)

results = []

# Process each DRI file
for dri_fp in dri_dir.glob("DRI_*.tif"):
    dri_date = dri_fp.stem.replace("DRI_", "")
    print(f"▶ Processing {dri_fp.name}")

    with rasterio.open(dri_fp) as src:
        # Reproject raster to target CRS
        transform, width, height = rasterio.warp.calculate_default_transform(
            src.crs, target_crs, src.width, src.height, *src.bounds
        )

        kwargs = src.meta.copy()
        kwargs.update({
            "crs": target_crs,
            "transform": transform,
            "width": width,
            "height": height
        })

        with rasterio.io.MemoryFile() as memfile:
            with memfile.open(**kwargs) as dst:
                for i in range(1, src.count + 1):
                    rasterio.warp.reproject(
                        source=rasterio.band(src, i),
                        destination=rasterio.band(dst, i),
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=transform,
                        dst_crs=target_crs,
                        resampling=rasterio.enums.Resampling.nearest
                    )

                for idx, row in gdf_projected.iterrows():
                    geom = [mapping(row.geometry)]
                    try:
                        out_image, _ = mask(dst, geom, crop=True)
                        data = out_image[0]
                        data = data[data != dst.nodata]
                        data = data[data >= 0]

                        if data.size == 0:
                            continue

                        pixel_area = abs(dst.res[0] * dst.res[1])
                        dri_levels, counts = np.unique([classify_dri(v) for v in data], return_counts=True)

                        for level, count in zip(dri_levels, counts):
                            area_m2 = count * pixel_area
                            area_rai = area_m2 / 1600
                            results.append({
                                "date": dri_date,
                                "LU_CODE": row["LU_CODE"],
                                "dri_level": level,
                                "area_m2": area_m2,
                                "area_rai": area_rai
                            })

                    except Exception as e:
                        print(f"  ❌ Error polygon {idx}: {e}")

    df = pd.DataFrame(results)

    # Normalize ค่า text
    df["LU_CODE"] = df["LU_CODE"].str.strip().str.upper()
    df["dri_level"] = df["dri_level"].str.strip().str.lower()

    # ลบแถวที่ซ้ำกันแบบเป๊ะๆ ทั้งหมด
    df = df.drop_duplicates()

    # Group และ sum
    summary = df.groupby(["date", "LU_CODE", "dri_level"], as_index=False)[["area_m2", "area_rai"]].sum()


    # Save each DRI date as CSV
    # df_out = pd.DataFrame([r for r in results if r["date"] == dri_date])
    summary.to_csv(output_csv_dir / f"dri_summary_{dri_date}.csv", index=False)
    print(f"✅ Saved result: dri_summary_{dri_date}.csv")

print("🎉 All done.")
