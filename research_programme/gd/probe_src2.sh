#!/usr/bin/env bash
B=/usr/lib/openfoam/openfoam2406/etc/bashrc
echo "== dot-source WITH redirect to /dev/null =="
( . "$B" >/dev/null 2>&1; echo "DIR=[$WM_PROJECT_DIR] SOLVER=[$(command -v simpleFoam)]" )
echo
echo "== dot-source, stderr to /dev/null only =="
( . "$B" 2>/dev/null; echo "DIR=[$WM_PROJECT_DIR] SOLVER=[$(command -v simpleFoam)]" )
echo
echo "== dot-source, stdout to /dev/null only =="
( . "$B" >/dev/null; echo "DIR=[$WM_PROJECT_DIR] SOLVER=[$(command -v simpleFoam)]" )
echo
echo "== tutorials dir contents =="
( . "$B"; ls "$FOAM_TUTORIALS" 2>&1 | head -10; echo "---find simpleFoam tutorials---"; find "$FOAM_TUTORIALS" -maxdepth 3 -type d -name 'pitzDaily' 2>/dev/null | head -5 )
echo
echo "== case dirs shipped? =="
ls -d /usr/lib/openfoam/openfoam2406/tutorials/* 2>&1 | head