"""Shared request dependencies."""

from typing import Annotated

from fastapi import Header


async def current_user(x_user_id: Annotated[str, Header()] = "demo") -> str:
    """Placeholder identity until auth lands in Milestone 7."""
    return x_user_id
