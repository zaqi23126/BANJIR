import torch
import geopandas as gpd
import json
import random
from model import PolicyNetwork
from evaluation import evaluate_only_and_log

MODEL_PATH     = "model_banjir_final.pt"
FLOOD_SHP_PATH = "dataset/Genangan Revisi Lagi.shp"
EVAC_GEOJSON_PATH = "dataset/titik_evakuasi_2_dengan_alamat baru.geojson"   # pastikan file ini ada
EVENT_ID       = "tes_final_akurasiku"
JUMLAH_USER    = 1000

print("1. Loading model...")
model = PolicyNetwork()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()
print("   Model OK!\n")

print("2. Loading zona banjir...")
flood_gdf = gpd.read_file(FLOOD_SHP_PATH)
print(f"   {len(flood_gdf)} poligon banjir dimuat\n")

print("3. Loading titik evakuasi dari GeoJSON...")
with open(EVAC_GEOJSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

evac_candidates = []
for feature in data["features"]:
    lon, lat = feature["geometry"]["coordinates"]
    evac_candidates.append((lat, lon))

print(f"   {len(evac_candidates)} titik evakuasi siap!\n")

print(f"4. Membuat {JUMLAH_USER} user acak di Surabaya...")
user_coords = [(random.uniform(-7.35, -7.15), random.uniform(112.63, 112.85)) for _ in range(JUMLAH_USER)]
print(f"   {JUMLAH_USER} user siap!\n")

print("Mulai evaluasi...")
evaluate_only_and_log(
    model=model,
    event_id=EVENT_ID,
    user_coords=user_coords,
    evac_candidates=evac_candidates,
    flood_polygons_gdf=flood_gdf,
    output_dir="evaluation_logs_banjir"
)

print("\nSELESAI! Cek folder evaluation_logs_banjir untuk lihat akurasi modelmu!")