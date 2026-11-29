#!/usr/bin/env bash
B=/usr/lib/openfoam/openfoam2406/etc/bashrc
echo "== A: dot-source, no redirect, no FOAM_INST_DIR =="
( . "$B"; echo "DIR=[$WM_PROJECT_DIR] SOLVER=[$(command -v simpleFoam)]" )
echo
echo "== B: dot-source with FOAM_INST_DIR =="
( export FOAM_INST_DIR=/usr/lib/openfoam; . "$B"; echo "DIR=[$WM_PROJECT_DIR] SOLVER=[$(command -v simpleFoam)] V=[$WM_PROJECT_VERSION]" )
echo
echo "== C: source with stderr shown =="
( export FOAM_INST_DIR=/usr/lib/openfoam; source "$B" 2>&1 | tail -5; echo "DIR=[$WM_PROJECT_DIR]" )
echo
echo "== D: tutorials var after B =="
( export FOAM_INST_DIR=/usr/lib/openfoam; . "$B"; echo "TUT=[$FOAM_TUTORIALS]"; ls -d "$FOAM_TUTORIALS"/incompressible/simpleFoam/pitzDaily 2>&1 )