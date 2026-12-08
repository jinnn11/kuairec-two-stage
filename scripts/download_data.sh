#!/usr/bin/env bash
# Download KuaiRec (CSV files only) from the authors' Zenodo record:
#   https://zenodo.org/records/18164998  (linked from github.com/chongminggao/KuaiRec)
# KuaiRec.zip is 431,964,858 bytes (~432 MB); unzipped into data/raw/KuaiRec/data/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
if [ ! -f data/raw/KuaiRec.zip ]; then
  curl -sS -L --fail -o data/raw/KuaiRec.zip https://zenodo.org/records/18164998/files/KuaiRec.zip
fi
ls -l data/raw/KuaiRec.zip
unzip -o -q data/raw/KuaiRec.zip '*.csv' -d data/raw
# the archive unpacks to "KuaiRec 2.0/"; use a path without spaces
if [ -d "data/raw/KuaiRec 2.0" ]; then rm -rf data/raw/KuaiRec && mv "data/raw/KuaiRec 2.0" data/raw/KuaiRec; fi
ls -l data/raw/KuaiRec/data/
