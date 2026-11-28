from __future__ import annotations

import ast
import asyncio
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pandas as pd
from shiny import ui

from engine import manual_paper_trading as manual
from engine import margin_simulator as margin
from scripts.test_recommended_paper_plan import order


class Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def callback_namespace(root: Path, market_open: bool):
    manual.MANUAL_TRADE_FILE = root / "trades.csv"
    margin.MARGIN_ACCOUNT_FILE = root / "accounts.csv"
    config = margin.MarginConfig(starting_equity=1000, max_leverage=1.0)
    dialogs, navigation = [], []
    state = {
        "client_paper_plan_busy": Value(False),
        "client_paper_plan_applied": Value(False),
        "client_paper_plan_status": Value(""),
        "client_paper_plan_id": Value("feedback-test"),
        "client_paper_plan_generated_at": Value(time.monotonic()),
        "client_recommendation_signature": Value("profile"),
        "client_recommendation_frame": Value(pd.DataFrame([order()])),
        "manual_live_tracking_active": Value(False),
        "manual_trade_tick": Value(0),
        "margin_tick": Value(0),
        "manual_trade_message": Value(""),
    }
    state.update({
        "input": SimpleNamespace(language=lambda: "en", client_holdings=lambda: "", client_budget=lambda: 1000),
        "ui": SimpleNamespace(
            modal=ui.modal, modal_button=ui.modal_button,
            modal_show=lambda modal, **kwargs: dialogs.append(str(modal)),
            notification_show=lambda *args, **kwargs: None,
            update_numeric=lambda *args, **kwargs: None,
            update_select=lambda *args, **kwargs: None,
            update_navs=lambda name, **kwargs: navigation.append((name, kwargs["selected"])),
        ),
        "session": None, "pd": pd, "time": time, "asyncio": asyncio,
        "current_client_profile_signature": lambda: "profile",
        "market_session_status": lambda: {"state": "Regular open" if market_open else "After hours"},
        "parse_holdings": lambda text: {},
        "current_account": lambda: True,
        "manual_storage": nullcontext,
        "read_owned_manual_trades": manual.read_manual_trades,
        "manual_paper_holdings": manual.manual_paper_holdings,
        "read_manual_trades": manual.read_manual_trades,
        "read_margin_accounts": margin.read_margin_accounts,
        "manual_margin_config": lambda: config,
        "margin_config_from_inputs": lambda capital, account_type, leverage: margin.MarginConfig(starting_equity=capital, account_type=account_type, max_leverage=leverage),
        "schwab_realtime_quotes": lambda symbols, timeout: {symbol: 100.0 for symbol in symbols},
        "apply_recommended_paper_plan": manual.apply_recommended_paper_plan,
        "update_manual_position_tracker": lambda *args, **kwargs: None,
    })
    # Exercise the actual nested callback without starting the app or using real credentials.
    path = Path(__file__).resolve().parents[1] / "app.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    server = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "server")
    callback = next(node for node in server.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "_apply_home_paper_plan")
    callback.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[callback], type_ignores=[]))
    exec(compile(module, str(path), "exec"), state)
    return state, dialogs, navigation


def main():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        state, dialogs, navigation = callback_namespace(root / "closed", False)
        asyncio.run(state["_apply_home_paper_plan"]())
        assert "Paper allocation not executed" in dialogs[-1]
        assert "regular market hours" in dialogs[-1]
        assert manual.read_manual_trades().empty and not navigation
        state["input"].language = lambda: "zh"
        asyncio.run(state["_apply_home_paper_plan"]())
        assert "\u672a\u6267\u884c\u6a21\u62df\u5206\u914d" in dialogs[-1]
        assert "\u672a\u8c03\u6574\u6a21\u62df\u6301\u4ed3" in dialogs[-1]

        state, dialogs, navigation = callback_namespace(root / "expired-plan", True)
        state["client_paper_plan_generated_at"].set(time.monotonic() - 301)
        asyncio.run(state["_apply_home_paper_plan"]())
        assert "older than 5 minutes" in dialogs[-1]
        assert manual.read_manual_trades().empty and not navigation

        state, dialogs, navigation = callback_namespace(root / "missing-quote", True)
        state["schwab_realtime_quotes"] = lambda *args: {}
        asyncio.run(state["_apply_home_paper_plan"]())
        assert "Fresh Schwab quotes" in dialogs[-1]
        assert manual.read_manual_trades().empty and not navigation

        state, dialogs, navigation = callback_namespace(root / "success", True)
        asyncio.run(state["_apply_home_paper_plan"]())
        assert "Paper plan applied" in dialogs[-1]
        assert "Applied 1 AI paper order legs" in dialogs[-1]
        assert navigation == [("main_nav", "Manual Paper Trading")]
        assert manual.manual_paper_holdings(manual.read_manual_trades()) == {"AAA": 5}
        assert state["client_paper_plan_applied"].get()
        asyncio.run(state["_apply_home_paper_plan"]())
        assert "not applied again" in dialogs[-1]
        assert len(manual.read_manual_trades()) == 1

        state, dialogs, navigation = callback_namespace(root / "refresh-error", True)
        def broken_tracker(*args, **kwargs):
            raise ValueError("Display refresh failed")
        state["update_manual_position_tracker"] = broken_tracker
        asyncio.run(state["_apply_home_paper_plan"]())
        assert "were saved" in dialogs[-1]
        assert "Paper plan applied" in dialogs[-1]
        assert len(manual.read_manual_trades()) == 1
        assert state["client_paper_plan_applied"].get()
        assert not state["client_paper_plan_busy"].get()
    print("Paper plan feedback tests passed.")


if __name__ == "__main__":
    main()
