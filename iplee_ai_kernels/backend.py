from enum import Enum


class Backend(str, Enum):
    """Supported reference and kernel backends."""

    TORCH = "torch"
    TILELANG = "tilelang"
    TRITON = "triton"
