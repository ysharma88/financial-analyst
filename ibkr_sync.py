"""IBKR → platform feed. READ-ONLY.

Reads positions, NetLiq and open orders from TWS / IB Gateway with
`readonly=True` and loads them into position_manager's `positions` table and
the regime book's cost fields. Calls only managedAccounts, accountSummary,
positions, reqAllOpenOrders/openTrades and disconnect — nothing here can place,
modify or cancel an order.

    fetch_snapshot()          -> live read (env IBKR_HOST / IBKR_PORT / IBKR_CLIENT_ID)
    save_snapshot(snap)       -> portfolio/ibkr_snapshot.json (chmod 600)
    load_snapshot()           -> last saved read, else the newest reports/ibkr-positions-*.json
    sync_positions(snap)      -> positions table + regime costs/stops
    sync_from_broker()        -> fetch + save + sync
    account_equity()          -> NetLiq from the last read (replaces the hardcoded $100k)

Snapshot shape (normalised): as_of, source, account (masked), net_liquidation,
cash, gross_position_value, positions[{ticker, sec, qty, avg_cost}],
open_orders[{ticker, action, qty, type, stop, limit, tif, status}] or None when
the source had no order data.
"""
from __future__ import annotations

import asyncio
import datetime
import glob
import json
import os
from typing import Any, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
SNAPSHOT_PATH = os.path.join(_HERE, "portfolio", "ibkr_snapshot.json")
_LEGACY_GLOB = os.path.join(_HERE, "reports", "ibkr-positions-*.json")
_BIG = 1e300  # IB's "unset" double


def _mask(acct: str) -> str:
    return acct[:2] + "***" + acct[-2:] if len(acct) > 4 else "***"


def _num(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if abs(v) < _BIG else None


def _order_stop(otype: str, aux, trail) -> Optional[float]:
    """Trigger price of a sell stop. TRAIL's aux is the trail amount, not a price."""
    if otype.startswith("TRAIL"):
        return _num(trail)
    if otype.startswith("STP"):
        return _num(aux)
    return None


# ── read ──────────────────────────────────────────────────────────────────────
def fetch_snapshot(host: Optional[str] = None, port: Optional[int] = None,
                   client_id: Optional[int] = None, timeout: float = 15.0) -> dict[str, Any]:
    """One read-only pass over the account. Raises on connection failure."""
    host = host or os.environ.get("IBKR_HOST", "127.0.0.1")
    port = int(port or os.environ.get("IBKR_PORT", 7497))
    client_id = int(client_id or os.environ.get("IBKR_CLIENT_ID", 91))
    try:
        asyncio.get_event_loop()
    except RuntimeError:  # worker thread (MCP runs this via asyncio.to_thread)
        asyncio.set_event_loop(asyncio.new_event_loop())
    from ib_insync import IB

    ib = IB()
    ib.connect(host, port, clientId=client_id, readonly=True, timeout=timeout)
    try:
        accts = ib.managedAccounts()
        summ = {v.tag: v.value for v in ib.accountSummary()
                if v.tag in ("NetLiquidation", "TotalCashValue", "GrossPositionValue")}
        positions = [{"ticker": p.contract.symbol, "sec": p.contract.secType,
                      "qty": float(p.position), "avg_cost": float(p.avgCost)}
                     for p in ib.positions()]
        ib.reqAllOpenOrders()  # readonly=True skips the startup order fetch
        ib.sleep(2)
        orders = []
        for tr in ib.openTrades():
            o, c = tr.order, tr.contract
            orders.append({"ticker": c.symbol, "action": o.action, "qty": float(o.totalQuantity),
                           "type": o.orderType,
                           "stop": _order_stop(o.orderType, o.auxPrice, getattr(o, "trailStopPrice", None)),
                           "limit": _num(o.lmtPrice), "tif": o.tif, "status": tr.orderStatus.status})
    finally:
        ib.disconnect()
    return {
        "as_of": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": f"ibkr live read-only ({host}:{port})",
        "account": ", ".join(_mask(a) for a in accts),
        "net_liquidation": _num(summ.get("NetLiquidation")),
        "cash": _num(summ.get("TotalCashValue")),
        "gross_position_value": _num(summ.get("GrossPositionValue")),
        "positions": positions,
        "open_orders": orders,
    }


def normalize(raw: dict, source: str = "") -> dict[str, Any]:
    """Accept a normalised snapshot, the Oct-29 ad-hoc read (summary + aux/lmt
    orders) or a legacy reports/ibkr-positions-*.json (rows + summary, no orders)."""
    if "net_liquidation" in raw:
        return raw
    summ = raw.get("summary") or {}
    if "rows" in raw:  # legacy report
        positions = [{"ticker": r["sym"], "sec": r.get("sec", "STK"), "qty": float(r["qty"]),
                      "avg_cost": float(r["avg"])} for r in raw["rows"]]
        orders = None
    else:
        positions = [{"ticker": p["ticker"], "sec": p.get("sec", "STK"), "qty": float(p["qty"]),
                      "avg_cost": float(p["avg_cost"])} for p in raw.get("positions", [])]
        orders = None if "open_orders" not in raw else [
            {"ticker": o["ticker"], "action": o["action"], "qty": float(o["qty"]),
             "type": o.get("type", ""),
             "stop": o.get("stop", _order_stop(o.get("type", ""), o.get("aux"), o.get("trail"))),
             "limit": o.get("limit", o.get("lmt")), "tif": o.get("tif"), "status": o.get("status")}
            for o in raw["open_orders"]]
    accts = raw.get("accounts") or []
    return {
        "as_of": raw.get("as_of"),
        "source": source or raw.get("source") or "file",
        "account": ", ".join(accts) if isinstance(accts, list) else str(accts),
        "net_liquidation": _num(summ.get("NetLiquidation")),
        "cash": _num(summ.get("TotalCashValue")),
        "gross_position_value": _num(summ.get("GrossPositionValue")),
        "positions": positions,
        "open_orders": orders,
    }


def save_snapshot(snap: dict, path: Optional[str] = None) -> str:
    path = path or SNAPSHOT_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(normalize(snap), f, indent=1)
    os.chmod(path, 0o600)
    return path


def load_snapshot(path: Optional[str] = None) -> dict[str, Any]:
    """Last saved read; falls back to the newest legacy report. Raises if neither exists."""
    if path:
        with open(path) as f:
            return normalize(json.load(f), source=os.path.basename(path))
    if os.path.exists(SNAPSHOT_PATH):
        with open(SNAPSHOT_PATH) as f:
            return normalize(json.load(f))
    legacy = sorted(glob.glob(_LEGACY_GLOB))
    if not legacy:
        raise FileNotFoundError("no IBKR snapshot — run sync_from_broker() with TWS open")
    with open(legacy[-1]) as f:
        snap = normalize(json.load(f), source=f"legacy {os.path.basename(legacy[-1])}")
    if not snap.get("as_of"):  # legacy files carry the time in the name: ...-YYYYMMDD-HHMM.json
        stem = os.path.basename(legacy[-1]).rsplit(".", 1)[0].split("-")[-2:]
        try:
            snap["as_of"] = datetime.datetime.strptime("".join(stem), "%Y%m%d%H%M").isoformat()
        except ValueError:
            pass
    return snap


# ── write into the platform ───────────────────────────────────────────────────
def sync_positions(snap: dict, dry_run: bool = False) -> dict[str, Any]:
    """Broker holdings -> positions table (upsert; close what's gone) and
    broker average cost -> regime triggers. Open rows also get the regime
    hard stop as current_stop so stop_monitor checks the plan's number."""
    import position_manager as pm
    import regime_module as rm

    snap = normalize(snap)
    held = {p["ticker"]: p for p in snap["positions"] if p.get("sec", "STK") == "STK" and p["qty"]}
    tracked = {p["ticker"] for p in pm.get_open_positions()}
    gone = sorted(tracked - set(held))
    first_seen = (snap.get("as_of") or datetime.date.today().isoformat())[:10]
    plan = {"inserted": sorted(set(held) - tracked), "updated_or_unchanged": sorted(set(held) & tracked),
            "closed": gone}
    if dry_run:
        return {"dry_run": True, **plan}

    results = [pm.upsert_position(t, p["qty"], p["avg_cost"], first_seen,
                                  thesis={"source": "IBKR sync",
                                          "note": f"first seen in IBKR snapshot {first_seen}; "
                                                  "real entry date unknown"})
               for t, p in sorted(held.items())]
    closed = pm.close_positions(gone)
    costs = {t: p["avg_cost"] for t, p in held.items()}
    costs.update({t: None for t in gone})
    cost_changes = rm.set_costs(costs)
    triggers = rm.load_regime()["triggers"]
    stops = {t: (triggers.get(t) or {}).get("hard_stop") for t in held}
    for t, s in stops.items():
        pm.set_stop(t, s)
    return {"as_of": snap.get("as_of"), "source": snap.get("source"),
            "net_liquidation": snap.get("net_liquidation"),
            "positions": len(held),
            "inserted": [r["ticker"] for r in results if r["action"] == "inserted"],
            "updated": [r["ticker"] for r in results if r["action"] == "updated"],
            "closed": closed, "regime_costs_changed": cost_changes,
            "no_regime_stop": sorted(t for t, s in stops.items() if not s)}


def sync_from_broker(dry_run: bool = False, **conn) -> dict[str, Any]:
    snap = fetch_snapshot(**conn)
    if dry_run:
        return {"snapshot": {k: v for k, v in snap.items() if k != "positions"},
                **sync_positions(snap, dry_run=True)}
    path = save_snapshot(snap)
    return {"snapshot_path": os.path.relpath(path, _HERE), **sync_positions(snap)}


# ── NetLiq for sizing ─────────────────────────────────────────────────────────
def account_equity_info(max_age_days: int = 7) -> dict[str, Any]:
    """NetLiq from the last read, with its age. `stale` when older than max_age_days."""
    try:
        snap = load_snapshot()
    except Exception:
        return {"net_liquidation": None, "as_of": None, "source": None, "stale": True}
    nl, as_of = snap.get("net_liquidation"), snap.get("as_of")
    age = None
    if as_of:
        try:
            age = (datetime.datetime.now() - datetime.datetime.fromisoformat(as_of)).days
        except ValueError:
            pass
    return {"net_liquidation": nl, "as_of": as_of, "source": snap.get("source"),
            "age_days": age, "stale": age is None or age > max_age_days}


def account_equity(default: float = 100_000) -> float:
    """NetLiq from the last IBKR read; `default` only when no read exists."""
    nl = account_equity_info().get("net_liquidation")
    return float(nl) if nl else float(default)


if __name__ == "__main__":  # CLI
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
    if cmd == "sync":
        print(json.dumps(sync_from_broker(dry_run="--dry-run" in sys.argv), indent=2, default=str))
    elif cmd == "import":  # load a saved read-only JSON (e.g. an ad-hoc read) without TWS
        path = save_snapshot(normalize(json.load(open(sys.argv[2])), source="file " + os.path.basename(sys.argv[2])))
        print(json.dumps({"snapshot_path": path, **sync_positions(load_snapshot())}, indent=2, default=str))
    else:
        print(json.dumps(account_equity_info(), indent=2, default=str))
