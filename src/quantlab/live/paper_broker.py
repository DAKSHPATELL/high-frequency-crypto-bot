"""Paper broker: position and P&L accounting with no venue attached.

Deliberately the *only* execution path in this project. Nothing here can place
a real order, and no exchange trading key is ever read. Going live is a
separate, explicit piece of work -- see the README's "Going live" section.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Fill:
    """A single simulated execution."""

    timestamp: datetime
    side: str            # "buy" | "sell"
    quantity: float      # units of the base asset
    price: float         # fill price, after slippage
    fee: float
    reason: str = ""

    def to_dict(self) -> dict:
        row = asdict(self)
        row["timestamp"] = self.timestamp.isoformat()
        return row


@dataclass
class PaperBroker:
    """Cash + one crypto position, marked to market.

    ``target_weight`` drives everything: the broker computes the delta between
    the position it holds and the fraction of equity it should hold, then fills
    the difference at the current price plus slippage.
    """

    initial_capital: float = 10_000.0
    fee_rate: float = 0.001
    slippage_rate: float = 0.0005
    allow_short: bool = False

    cash: float = field(init=False)
    quantity: float = field(init=False, default=0.0)
    fills: list[Fill] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self.cash = float(self.initial_capital)

    # ----------------------------------------------------------- accounting

    def equity(self, price: float) -> float:
        return self.cash + self.quantity * price

    def weight(self, price: float) -> float:
        """Current position as a fraction of equity."""
        total = self.equity(price)
        return (self.quantity * price / total) if total > 0 else 0.0

    def unrealized_pnl(self, price: float) -> float:
        return self.equity(price) - self.initial_capital

    # ------------------------------------------------------------ execution

    def rebalance(
        self, target_weight: float, price: float, when: datetime | None = None, reason: str = ""
    ) -> Fill | None:
        """Move the position to ``target_weight`` of equity. Returns the fill, if any."""
        if price <= 0:
            raise ValueError(f"price must be positive, got {price}")
        if not self.allow_short:
            target_weight = max(0.0, target_weight)
        target_weight = max(-1.0, min(1.0, target_weight))

        when = when or datetime.now(timezone.utc)
        equity = self.equity(price)
        target_quantity = target_weight * equity / price
        delta = target_quantity - self.quantity

        # Ignore dust: rebalancing sub-basis-point drift just burns fees.
        if abs(delta * price) < max(1e-8, equity * 1e-4):
            return None

        side = "buy" if delta > 0 else "sell"
        fill_price = price * (1 + self.slippage_rate) if delta > 0 else price * (1 - self.slippage_rate)
        notional = abs(delta) * fill_price
        fee = notional * self.fee_rate

        self.cash -= delta * fill_price + fee
        self.quantity = target_quantity

        fill = Fill(when, side, abs(delta), fill_price, fee, reason)
        self.fills.append(fill)
        return fill

    def close(self, price: float, when: datetime | None = None) -> Fill | None:
        return self.rebalance(0.0, price, when, reason="close")

    # -------------------------------------------------------------- reporting

    def state(self, price: float) -> dict:
        return {
            "cash": round(self.cash, 2),
            "quantity": self.quantity,
            "price": price,
            "equity": round(self.equity(price), 2),
            "weight": round(self.weight(price), 4),
            "pnl": round(self.unrealized_pnl(price), 2),
            "return_pct": round(self.unrealized_pnl(price) / self.initial_capital * 100, 3),
            "n_fills": len(self.fills),
            "total_fees": round(sum(f.fee for f in self.fills), 2),
        }

    def save_fills(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for fill in self.fills:
                handle.write(json.dumps(fill.to_dict()) + "\n")
