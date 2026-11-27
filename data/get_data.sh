#!/usr/bin/env bash
#Downloads the USC-SIPI Textures, Miscellaneous and Aerials volumes and
#converts the TIFF files to PNG in data/input/. Run from the repository root.
set -euo pipefail

mkdir -p data/raw data/input lib

#Header-only image libraries
for f in stb_image.h stb_image_write.h; do
  if [ ! -f "lib/$f" ]; then
    wget -q -O "lib/$f" "https://raw.githubusercontent.com/nothings/stb/master/$f"
  fi
done

#Datasets: textures, miscellaneous and aerials volumes
for vol in textures misc aerials; do
  if [ ! -f "data/raw/$vol.zip" ]; then
    wget -O "data/raw/$vol.zip" "https://sipi.usc.edu/database/$vol.zip"
  fi
  unzip -oq "data/raw/$vol.zip" -d data/raw
done

#TIFF -> PNG (stb cannot read TIFF)
python3 -c "import PIL" 2>/dev/null || pip3 install --user pillow
python3 - <<'EOF'
from pathlib import Path
from PIL import Image

src, dst = Path("data/raw"), Path("data/input")
files = [p for p in src.rglob("*") if p.suffix.lower() in (".tif", ".tiff")]
for p in sorted(files):
    Image.open(p).convert("L").save(dst / f"{p.stem}.png")
print(f"Converted {len(files)} images into {dst}/")
EOF