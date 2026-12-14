"""Core security limits, exceptions, and hardened carrier loading."""

from stego_workbench.core.carrier import CarrierImage, load_carrier
from stego_workbench.core.security import (
    MAX_FILE_BYTES,
    MAX_IMAGE_PIXELS,
    CapacityError,
    CarrierFormat,
    CarrierSecurityError,
    CryptoError,
    MalformedCarrierError,
    StegoError,
    UnsupportedCarrierFormatError,
    detect_magic_format,
)

__all__ = [
    "CapacityError",
    "CarrierFormat",
    "CarrierImage",
    "CarrierSecurityError",
    "CryptoError",
    "MAX_FILE_BYTES",
    "MAX_IMAGE_PIXELS",
    "MalformedCarrierError",
    "StegoError",
    "UnsupportedCarrierFormatError",
    "detect_magic_format",
    "load_carrier",
]
