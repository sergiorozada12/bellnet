"""Geometry + GPS trips for the multi-borough NYC model (Manhattan, Brooklyn, Queens;
the Bronx and Staten Island are left out). Frame: NY State Plane Long Island, km,
not rotated.

Output data/nyc_boro.npz (shipped with the repository):
  rings / ring_zone / zones / borough   TLC zone polygons of the three boroughs
  box (x0, x1, y0, y1)                  bounding box of those polygons
  bridges (nb, 2, 2)                    river crossings (end points), passable cells
  px, py, dx, dy, fare                  GPS trips with a pickup inside the box

Needs the raw data (sh data/fetch_nyc.sh) and pandas, pyproj, pyshp (not in requirements.txt):
  python data/prepare_nyc.py [RAW_DIR] [OUT.npz]      (defaults: data/raw, data/nyc_boro.npz)
"""
import glob, sys

import numpy as np
import pandas as pd
import shapefile
from pyproj import Transformer

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
GPS = f"{DATA}/gps"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/nyc_boro.npz"
FT = 0.0003048
BOROS = ("Manhattan", "Brooklyn", "Queens")
tr = Transformer.from_crs("EPSG:4326", "EPSG:2263", always_xy=True)
km = lambda lon, lat: tuple(np.asarray(v) * FT for v in tr.transform(lon, lat))

# East River / Harlem River crossings usable by car between the three boroughs (lat, lon end points)
BRIDGES = {
    "Brooklyn-Battery Tunnel": ((40.7037, -74.0137), (40.6889, -74.0006)),
    "Brooklyn Bridge":         ((40.7115, -74.0035), (40.7022, -73.9901)),
    "Manhattan Bridge":        ((40.7139, -73.9946), (40.7004, -73.9887)),
    "Williamsburg Bridge":     ((40.7179, -73.9790), (40.7116, -73.9618)),
    "Queens-Midtown Tunnel":   ((40.7468, -73.9733), (40.7437, -73.9540)),
    "Queensboro Bridge":       ((40.7600, -73.9620), (40.7517, -73.9405)),
    "RFK (Triborough) Bridge": ((40.8018, -73.9312), (40.7791, -73.9232)),
}

sf = shapefile.Reader(f"{DATA}/zones/taxi_zones/taxi_zones.shp")
fields = [f[0] for f in sf.fields[1:]]
rings, ring_zone, zones, boro = [], [], [], []
for rec, shp in zip(sf.records(), sf.shapes()):
    r = dict(zip(fields, rec))
    if r["borough"] not in BOROS:
        continue
    z = int(r["LocationID"]); zones.append(z); boro.append(r["borough"])
    pts = np.asarray(shp.points) * FT
    parts = list(shp.parts) + [len(pts)]
    for a, b in zip(parts[:-1], parts[1:]):
        rings.append(pts[a:b]); ring_zone.append(len(zones) - 1)
allp = np.vstack(rings)
x0, y0 = allp.min(0); x1, y1 = allp.max(0)
print(f"zones {len(zones)}, box {x1 - x0:.1f} x {y1 - y0:.1f} km")
br = np.array([[km(lon, lat) for lat, lon in ends] for ends in BRIDGES.values()])

t = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{GPS}/2015-01-*.csv"))], ignore_index=True).dropna()
t = t[(t.fare_amount > 0) & (t.fare_amount < 200)]
t = t[t.pickup_latitude.between(40.4, 41.0) & t.dropoff_latitude.between(40.4, 41.0)
      & t.pickup_longitude.between(-74.3, -73.6) & t.dropoff_longitude.between(-74.3, -73.6)]
px, py = km(t.pickup_longitude.values, t.pickup_latitude.values)
dx, dy = km(t.dropoff_longitude.values, t.dropoff_latitude.values)
m = (px >= x0) & (px < x1) & (py >= y0) & (py < y1)
print(f"trips {len(t)}, pickup in box {m.sum()}, mean fare ${t.fare_amount.values[m].mean():.2f}")
ra = np.empty(len(rings), dtype=object)
for k, r in enumerate(rings):
    ra[k] = r
f32 = lambda a: a[m].astype(np.float32)
np.savez(OUT, rings=ra, ring_zone=np.array(ring_zone), zones=np.array(zones), borough=np.array(boro),
         box=np.array([x0, x1, y0, y1]), bridges=br, bridge_names=np.array(list(BRIDGES)),
         px=f32(px), py=f32(py), dx=f32(dx), dy=f32(dy), fare=f32(t.fare_amount.values))
print("saved", OUT)
