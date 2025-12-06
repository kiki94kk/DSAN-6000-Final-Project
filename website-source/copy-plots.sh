#!/bin/bash
# Copy plots from data/plots to docs/data/plots after Quarto render
cd "$(dirname "$0")/.."
mkdir -p docs/data/plots
cp -r data/plots/* docs/data/plots/
echo "Plots copied to docs/data/plots/"
