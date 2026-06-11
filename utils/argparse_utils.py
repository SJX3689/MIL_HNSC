from __future__ import annotations

from typing import List, Optional


def parse_int_list(value: Optional[str]) -> Optional[List[int]]:
    if value is None:
        return None
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def parse_float_list(value: Optional[str]) -> Optional[List[float]]:
    if value is None:
        return None
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def parse_str_list(value: Optional[str]) -> Optional[List[str]]:
    if value is None:
        return None
    return [x.strip() for x in value.split(",") if x.strip()]
