#!/bin/sh
# Raw data of the NYC taxi MDP (only needed to rebuild data/nyc_boro.npz with prepare_nyc.py).
#  * TLC taxi zone polygons (shapefile).
#  * Yellow-taxi trips with GPS coordinates (NYC Open Data, 2015 dataset 2yzn-sicd):
#    January 2015 weekdays, pickups 8:00-9:59 (~50k trips per day). Jan 27 (blizzard) is skipped.
# Usage: sh data/fetch_nyc.sh [RAW_DIR]   (default data/raw)
RAW=${1:-data/raw}
mkdir -p "$RAW/zones" "$RAW/gps"
[ -s "$RAW/zones/taxi_zones.zip" ] || curl -s -L -o "$RAW/zones/taxi_zones.zip" \
  https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip
(cd "$RAW/zones" && unzip -o -q taxi_zones.zip -d taxi_zones)
for d in 02 05 06 07 08 09 12 13 14 15 16 19 20 21 22 23 26 28 29 30; do
  f="$RAW/gps/2015-01-$d.csv"; [ -s "$f" ] && continue
  curl -s -m 600 "https://data.cityofnewyork.us/resource/2yzn-sicd.csv?\$select=pickup_latitude,pickup_longitude,dropoff_latitude,dropoff_longitude,fare_amount&\$where=pickup_datetime%20between%20'2015-01-${d}T08:00:00'%20and%20'2015-01-${d}T09:59:59'&\$limit=500000" -o "$f.tmp" && mv "$f.tmp" "$f"
  echo "$d $(wc -l < "$f")"
done
