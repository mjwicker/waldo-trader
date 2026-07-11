"""
Configuration model for the Generic Broker MCP Socket (Phase 2).

Uses dataclasses for zero-dependency typed config.
Future: can easily swap to Pydantic BaseModel if pydantic is added to deps.

Supports:
- Multiple named broker connections
- Paper vs live
- Toolset filtering (e.g. only "read" tools)
- Env var friendly

Example config (in addition to or instead of alpaca.json):

brokers:
  alpaca-paper:
    provider: alpaca
    paper: true
    credentials:
      api_key: ...
      api_secret: ...
  ibkr-paper:
    provider: ibkr
    paper: true
    ...

toolsets: ["account", "positions", "orders"]
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BrokerConnectionConfig:
    """Config for a single named broker connection."""
    provider: str  # "alpaca", "ibkr", etc.
    paper: bool = True
    credentials: dict[str, str] = field(default_factory=dict)
    # future: endpoint overrides, etc.


@dataclass
class MCPBrokerConfig:
    """Top level config for the MCP broker socket."""
    default_broker: str = "alpaca-paper"
    brokers: dict[str, BrokerConnectionConfig] = field(default_factory=dict)
    enabled_toolsets: list[str] = field(default_factory=lambda: ["account", "positions", "orders", "market"])

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MCPBrokerConfig":
        """Build from a dict (e.g. loaded from json or combined env+file)."""
        brokers = {}
        for name, bdata in data.get("brokers", {}).items():
            brokers[name] = BrokerConnectionConfig(
                provider=bdata.get("provider", "alpaca"),
                paper=bdata.get("paper", True),
                credentials=bdata.get("credentials", {}),
            )

        return cls(
            default_broker=data.get("default_broker", "alpaca-paper"),
            brokers=brokers,
            enabled_toolsets=data.get("toolsets", ["account", "positions", "orders", "market"]),
        )

    def get_connection(self, name: str | None = None) -> BrokerConnectionConfig:
        name = name or self.default_broker
        if name not in self.brokers:
            # fallback to legacy single-broker behavior
            return BrokerConnectionConfig(provider="alpaca", paper=True)
        return self.brokers[name]
