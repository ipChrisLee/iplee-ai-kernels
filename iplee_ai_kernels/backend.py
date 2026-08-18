from enum import Enum


class Backend(str, Enum):
    """Supported reference and kernel backends."""

    TORCH = "torch"
    TILELANG = "tilelang"
    TRITON = "triton"


GLOBAL_BACKEND = Backend.TILELANG


def get_default_backend() -> Backend:
    return Backend(GLOBAL_BACKEND)
