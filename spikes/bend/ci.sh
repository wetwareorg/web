#!/usr/bin/env bash
# Non-normative, pinned Linux x64 toolchain for the Ubuntu CI runner.
set -euo pipefail

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export BEND_NO_TELEMETRY=1
export ELAN_HOME="$work/elan"
export ELAN_TOOLCHAIN=leanprover/lean4:v4.34.0

curl --retry 3 -fsSL https://github.com/bendlang/bend/releases/download/v2.0.40/bend-2.0.40-linux-x64.tar.gz -o "$work/bend.tar.gz"
printf '%s  %s\n' c9ff8d67bd903fb6ad9a26b43d8a62c01021de82a44d55ce4a3dcd4732113d6b "$work/bend.tar.gz" | sha256sum -c
tar -xzf "$work/bend.tar.gz" -C "$work"

curl --retry 3 -fsSL https://github.com/leanprover/elan/releases/download/v4.5.0/elan-x86_64-unknown-linux-gnu.tar.gz -o "$work/elan.tar.gz"
printf '%s  %s\n' 797beeb1244d07a6887942f85b32b5c03339c5a69adbb24ffa6ca747eb6bd5e4 "$work/elan.tar.gz" | sha256sum -c
tar -xzf "$work/elan.tar.gz" -C "$work"
"$work/elan-init" -y --no-modify-path --default-toolchain none

export PATH="$work/bend/bin:$ELAN_HOME/bin:$PATH"
elan toolchain install "$ELAN_TOOLCHAIN"
bend version
bend spikes/bend/PROOF.bend --verdict
python3 spikes/bend/compare.py --threads 4
