#!/usr/bin/env bash
# Download the race data (f1db) and the wet/dry labels into data/
set -euo pipefail
mkdir -p data/f1db out
curl -fsSL -o data/f1db.zip https://github.com/f1db/f1db/releases/latest/download/f1db-csv.zip
unzip -qo data/f1db.zip -d data/f1db
curl -fsSL -o data/weather.csv "https://raw.githubusercontent.com/RoverKnight/F1-Wet-Race-Finder/main/Exported%20Dataframes/weather_description.csv"
echo "Data ready in data/"
