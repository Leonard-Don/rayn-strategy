"""Validation for ordered research symbol lists."""

from argparse import ArgumentTypeError
from collections.abc import Sequence


def validate_symbols(symbols: Sequence[str]) -> list[str]:
    normalized = [symbol.strip().upper() for symbol in symbols]
    if not normalized or not all(normalized):
        raise ValueError("provide at least one symbol and no empty symbols")
    seen = set()
    for symbol in normalized:
        if symbol in seen:
            raise ValueError(f"duplicate symbol: {symbol}")
        seen.add(symbol)
    return normalized


def parse_symbols(value: str) -> list[str]:
    try:
        return validate_symbols(value.split(","))
    except ValueError as exc:
        raise ArgumentTypeError(str(exc)) from exc
