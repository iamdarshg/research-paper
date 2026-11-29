#!/usr/bin/env bash
export FOAM_INST_DIR=/usr/lib/openfoam
. /usr/lib/openfoam/openfoam2406/etc/bashrc 2>/dev/null
echo "WM_PROJECT_DIR=$WM_PROJECT_DIR"
echo "FOAM_APPBIN=$FOAM_APPBIN"
echo
for b in simpleFoam sonicFoam foamRun blockMesh snappyHexMesh checkMesh rhoSimpleFoam; do
  p=$(command -v "$b" 2>/dev/null || true)
  echo "$b -> ${p:-MISSING}"
done
echo
echo "=== version ==="
simpleFoam -help 2>&1 | head -3
echo
echo "=== foamRun / sonic ==="
sonicFoam -help 2>&1 | head -3