#!/usr/bin/env bash
echo "=== uname ==="
uname -a
echo "=== os-release ==="
cat /etc/os-release | head -4
echo "=== foam on PATH ==="
for b in simpleFoam sonicFoam pisoFoam blockMesh snappyHexMesh foamRun; do
  p=$(command -v "$b" 2>/dev/null || true)
  echo "$b -> ${p:-MISSING}"
done
echo "=== /opt ==="
ls -1 /opt 2>&1
echo "=== /usr/lib/openfoam ==="
ls -1 /usr/lib/openfoam 2>&1 | head
echo "=== python3 ==="
python3 -c "import sys; print(sys.version)" 2>&1
echo "=== apt candidates (cached only) ==="
apt-cache policy openfoam 2>&1 | head -6
echo "=== nproc / mem ==="
nproc; free -g | head -2
echo "=== disk ==="
df -h / | tail -1