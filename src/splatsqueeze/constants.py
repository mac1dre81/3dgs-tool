"""Shared constants, format limits, and compression presets."""

VERSION = "1.0.0"
TOOL_NAME = "splatsqueeze"

# 3DGS spherical-harmonics convention (graphdeco-inria / gsplat).
SH_C0 = 0.28209479177387814

# PlayCanvas compressed PLY layout: 256 splats per chunk.
CHUNK_SIZE = 256
CHUNK_SHIFT = 8

Q11 = 2047.0
Q10 = 1023.0
Q8 = 255.0

SQRT1_2 = 0.7071067811865476
SQRT2 = 1.4142135623730951

SCALE_MIN = -20.0
SCALE_MAX = 20.0
SH_MIN = -4.0
SH_MAX = 4.0

# Coefficients per channel for each SH degree.
SH_COEFFS_BY_DEGREE = {0: 0, 1: 3, 2: 8, 3: 15}
# Total f_rest values per splat (3 channels) for each SH degree.
SH_REST_COUNT_BY_DEGREE = {0: 0, 1: 9, 2: 24, 3: 45}
SH_DEGREE_BY_REST_COUNT = {0: 0, 9: 1, 24: 2, 45: 3}
MAX_SH_DEGREE = 3

PRESETS = {
    "web": {
        "sh_degree": 0,
        "opacity_threshold": 0.01,
        "summary": "Smallest output for web and mobile. Drops view-dependent SH color.",
    },
    "balanced": {
        "sh_degree": 1,
        "opacity_threshold": 0.005,
        "summary": "Keeps first-order view-dependent color. Good for desktop viewers.",
    },
    "quality": {
        "sh_degree": 3,
        "opacity_threshold": 0.001,
        "summary": "Keeps the input SH degree (up to 3) and nearly all splats.",
    },
}
DEFAULT_PRESET = "web"
