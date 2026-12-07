# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for the paper-only Windows exe (TR-SHIP-EXE-1).
# Built on GitHub Actions windows-latest. Do not collect live-order modules
# or secrets. README.md is bundled so the disclaimer ships in the build.
#
# Algorithmic trading can help and can lose money. No guaranteed results.
# The user is responsible. Paper only — do not send live orders.

block_cipher = None

# Live-order / broker / key-bearing modules — never collect into this exe.
_LIVE_EXCLUDES = [
    "live_executor",
    "alpaca_client",
    "manual_trade",
    "trading.live_record",
    "portfolio.weekly_rotation",
    "broker_mcp",
    "fetch_live_equity",
]

a = Analysis(
    ["paper_app.py"],
    pathex=[],
    binaries=[],
    datas=[("README.md", ".")],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=_LIVE_EXCLUDES,
    noarchive=False,
)

# Refuse to pack local secrets if they somehow appear as collected data.
_FORBIDDEN_DATA_SUFFIXES = (
    "alpaca.json",
    ".env",
    "recovery_code.txt",
    "secrets.json",
    "openrouter.json",
)
a.datas = [
    dest_src
    for dest_src in a.datas
    if not any(
        str(dest_src[0]).replace("\\", "/").endswith(sfx)
        for sfx in _FORBIDDEN_DATA_SUFFIXES
    )
]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="WaldoTrader-Paper",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
