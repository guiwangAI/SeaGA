"""SeaGA: Geometry-Aware Gaussian Splatting for Underwater Reconstruction and Rendering."""

import sys
from pathlib import Path

# The reference Gaussian Splatting code imports scene, utils and arguments
# as top-level packages. Keep these imports local to this Python process.
_reference = str(Path(__file__).resolve().parents[1] / 'third_party' / 'gaussian_splatting')
if _reference not in sys.path:
    sys.path.insert(0, _reference)
