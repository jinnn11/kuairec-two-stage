#!/usr/bin/env bash
# Download KuaiRec (CSV files only) from the authors' Zenodo record:
#   https://zenodo.org/records/18164998  (linked from github.com/chongminggao/KuaiRec)
# KuaiRec.zip is 431,964,858 bytes (~432 MB); unzipped into data/raw/KuaiRec/data/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
if [ ! -f data/raw/KuaiRec.zip ]; then
  curl -L --fail -o data/raw/KuaiRec.zip https://zenodo.org/records/18164998/files/KuaiRec.zip
fi
ls -l data/raw/KuaiRec.zip
unzip -o -q data/raw/KuaiRec.zip '*.csv' -d data/raw
ls -l data/raw/KuaiRec/data/
