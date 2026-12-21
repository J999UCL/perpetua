"""Errors raised by the image-owned runtime support package."""


class RuntimeContractError(RuntimeError):
    """The immutable runtime contract or a mounted source violates its contract."""
