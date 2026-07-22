"""
Configuration model for the Generic Broker MCP Socket (Phase 2).

Uses dataclasses for zero-dependency typed config.
Future: can easily swap to Pydantic BaseModel if pydantic is added to deps.

Supports:
- Multiple named broker connections
- Paper vs live
- Toolset filtering via config or BROKER_MCP_TOOLSETS env var
- Env var friendly (credentials + default broker + optional JSON file)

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

toolsets: ["account", "positions", "orders", "market"]

Environment variables:
  BROKER_MCP_TOOLSETS       comma-separated toolset names
  BROKER_MCP_DEFAULT_BROKER name of default broker connection
  BROKER_MCP_PROVIDER       provider for the default connection (default: alpaca)
  BROKER_MCP_PAPER          true/false for default connection (default: true)
  BROKER_MCP_CONFIG         path to multi-broker JSON config file
  ALPACA_API_KEY / ALPACA_SECRET_KEY  injected into alpaca connections
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

# Known toolset names used by the MCP server tool filter.
DEFAULT_TOOLSETS: list[str] = ["account", "positions", "orders", "market"]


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
    enabled_toolsets: list[str] = field(default_factory=lambda: list(DEFAULT_TOOLSETS))

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> MCPBrokerConfig:
        """Build from a dict (e.g. loaded from json or combined env+file)."""
        brokers: dict[str, BrokerConnectionConfig] = {}
        brokers_raw = data.get("brokers", {})
        if isinstance(brokers_raw, dict):
            for name_obj, bdata_obj in brokers_raw.items():
                name = str(name_obj)
                if not isinstance(bdata_obj, dict):
                    continue
                bdata = cast(dict[str, object], bdata_obj)
                creds_raw = bdata.get("credentials") or {}
                creds: dict[str, str] = {}
                if isinstance(creds_raw, dict):
                    for k_obj, v_obj in cast(dict[str, object], creds_raw).items():
                        creds[str(k_obj)] = str(v_obj)
                provider_raw = bdata.get("provider", "alpaca")
                paper_raw = bdata.get("paper", True)
                brokers[name] = BrokerConnectionConfig(
                    provider=str(provider_raw) if provider_raw is not None else "alpaca",
                    paper=bool(paper_raw) if paper_raw is not None else True,
                    credentials=creds,
                )

        toolsets_raw = data.get("toolsets", data.get("enabled_toolsets", DEFAULT_TOOLSETS))
        toolsets: list[str]
        if isinstance(toolsets_raw, list):
            toolsets = [str(t) for t in toolsets_raw]
        else:
            toolsets = list(DEFAULT_TOOLSETS)

        default_raw = data.get("default_broker", "alpaca-paper")
        return cls(
            default_broker=str(default_raw) if default_raw is not None else "alpaca-paper",
            brokers=brokers,
            enabled_toolsets=toolsets,
        )

    @classmethod
    def from_env(cls, file_path: str | None = None) -> MCPBrokerConfig:
        """Load config from optional JSON file + environment overrides.

        Precedence (highest last / wins):
          1. Built-in defaults
          2. BROKER_MCP_CONFIG JSON file (or explicit file_path)
          3. Env vars (toolsets, default broker, credentials)
        """
        data: dict[str, object] = {}
        path = file_path or os.environ.get("BROKER_MCP_CONFIG")
        if path:
            config_file = Path(path)
            if config_file.is_file():
                with open(config_file, encoding="utf-8") as f:
                    loaded: object = json.load(f)
                if isinstance(loaded, dict):
                    data = cast(dict[str, object], loaded)

        config = cls.from_dict(data) if data else cls()

        # Env: default broker name
        default_broker = os.environ.get("BROKER_MCP_DEFAULT_BROKER")
        if default_broker:
            config.default_broker = default_broker.strip()

        # Env: toolset filter (comma-separated)
        toolsets_env = os.environ.get("BROKER_MCP_TOOLSETS")
        if toolsets_env is not None:
            parsed = [t.strip() for t in toolsets_env.split(",") if t.strip()]
            if parsed:
                config.enabled_toolsets = parsed

        # Ensure at least one named broker connection exists
        if not config.brokers:
            paper_raw = os.environ.get("BROKER_MCP_PAPER", "true").strip().lower()
            paper = paper_raw in ("1", "true", "yes", "on")
            provider = os.environ.get("BROKER_MCP_PROVIDER", "alpaca").strip() or "alpaca"
            creds: dict[str, str] = {}
            api_key = os.environ.get("ALPACA_API_KEY")
            api_secret = os.environ.get("ALPACA_SECRET_KEY")
            if api_key:
                creds["api_key"] = api_key
            if api_secret:
                creds["api_secret"] = api_secret
            config.brokers[config.default_broker] = BrokerConnectionConfig(
                provider=provider,
                paper=paper,
                credentials=creds,
            )
        else:
            # Inject env credentials into alpaca connections when missing
            api_key = os.environ.get("ALPACA_API_KEY")
            api_secret = os.environ.get("ALPACA_SECRET_KEY")
            for conn in config.brokers.values():
                if conn.provider != "alpaca":
                    continue
                if api_key and not conn.credentials.get("api_key"):
                    conn.credentials["api_key"] = api_key
                if api_secret and not conn.credentials.get("api_secret"):
                    conn.credentials["api_secret"] = api_secret

        return config

    def get_connection(self, name: str | None = None) -> BrokerConnectionConfig:
        """Return a named connection, or a legacy alpaca fallback."""
        name = name or self.default_broker
        if name not in self.brokers:
            # fallback to legacy single-broker behavior
            return BrokerConnectionConfig(provider="alpaca", paper=True)
        return self.brokers[name]

    def toolset_enabled(self, toolset: str) -> bool:
        """Return True if the named toolset is enabled."""
        return toolset in self.enabled_toolsets
