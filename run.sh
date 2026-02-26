#!/bin/bash
# Particle Life launcher — uses Miniconda Python where numpy/pygame/numba live
PYTHON="/opt/miniconda3/bin/python3"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Install missing deps silently if needed
"$PYTHON" -c "import numba" 2>/dev/null || {
    echo "Installing numba (first-time setup)..."
    conda install -y numba 2>/dev/null || "$PYTHON" -m pip install numba
}

"$PYTHON" "$SCRIPT_DIR/main.py"
