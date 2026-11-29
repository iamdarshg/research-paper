#!/usr/bin/env bash
echo "=== openfoam2406 tree (top 2 levels) ==="
ls -1 /usr/lib/openfoam/openfoam2406 2>&1
echo
echo "=== look for binaries ==="
for b in simpleFoam sonicFoam foamRun blockMesh snappyHexMesh checkMesh; do
  hits=$(find /usr/lib/openfoam -maxdepth 4 -name "$b" -type f 2>/dev/null | head -3)
  echo "$b -> ${hits:-NONE}"
done
echo
echo "=== etc/bashrc ==="
ls -la /usr/lib/openfoam/openfoam2406/etc/bashrc 2>&1
echo
echo "=== etc/config ==="
find /usr/lib/openfoam/openfoam2406/etc -maxdepth 2 -name 'config*' 2>/dev/null | head