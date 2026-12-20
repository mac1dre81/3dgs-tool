"""Error type for expected, user-facing failures."""


class SplatSqueezeError(Exception):
    """An input, format, or runtime error that should be shown without a traceback."""
