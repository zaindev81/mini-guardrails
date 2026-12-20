from datetime import datetime

from mini_guardrails import action

_ORDERS = {"A-100": "shipped", "A-101": "processing"}


@action
def current_time() -> str:
    return datetime.now().strftime("%H:%M")


@action
def order_status(order_id: str) -> str | None:
    return _ORDERS.get(order_id)
