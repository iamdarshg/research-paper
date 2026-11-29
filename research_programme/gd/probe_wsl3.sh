#!/usr/bin/env bash
echo "=== bin/ ==="
ls -1 /usr/lib/openfoam/openfoam2406/bin 2>&1 | head -40
echo
echo "=== platforms/ ==="
ls -1R /usr/lib/openfoam/openfoam2406/platforms 2>&1 | head -30
echo
echo "=== count binaries anywhere ==="
find /usr/lib/openfoam/openfoam2406 -type f -executable 2>/dev/null | wc -l
echo "=== sample executables ==="
find /usr/lib/openfoam/openfoam2406 -type f -executable 2>/dev/null | head -10
echo
echo "=== third party tarballs? ==="
ls -1 /usr/lib/openfoam/openfoam2406/ThirdParty 2>&1 | head
echo
echo "=== dpkg list openfoam ==="
dpkg -l 2>/dev/null | grep -i foam | head