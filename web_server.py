"""
FastAPI + WebSocket Web Server for Deriv Quantitative Algorithmic Trading Bot.

Exposes REST API endpoints for bot control, configuration, market scanning, and
walk-forward parity backtesting, plus a real-time /ws stream for live ticks,
signals, risk telemetry, trade ledger updates, and logs.
"""

import asyncio
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from bot_manager import BOT_MANAGER
from config import CONFIG


logger = logging.getLogger("WebServer")

ROOT_DIR = Path(__file__).resolve().parent.parent
WEB_DIST_DIR = ROOT_DIR / "web" / "dist"


class StartBotRequest(BaseModel):
    execution_mode: str = Field(default="offline_sim", pattern="^(offline_sim|real_sim|live)$")
    confirm_live: bool = False
    api_token: Optional[str] = None
    app_id: Optional[str] = None
    account_id: Optional[str] = None

    strategy_type: str = Field(default="EVEN_ODD", pattern="^(EVEN_ODD|MATCHES_DIFFERS)$")
    strategy_mode: str = Field(default="DIFFERS", pattern="^(DIFFERS|MATCH|EVEN_ODD)$")
    symbol: str = Field(default="1HZ100V")
    pin_symbol: bool = False
    dynamic_mode_switch: bool = False
    scan_on_loss: bool = True

    stake_amount: float = Field(default=0.35, gt=0)
    duration: int = Field(default=1, ge=1, le=10)
    daily_take_profit: float = Field(default=5.0, gt=0)
    daily_stop_loss: float = Field(default=25.0, gt=0)
    cooldown_seconds: float = Field(default=3.0, ge=0)
    max_consecutive_losses: int = Field(default=6, ge=1)
    use_martingale: bool = False
    martingale_multiplier: float = Field(default=11.0, gt=1)
    martingale_max_steps: int = Field(default=2, ge=1)
    paper_starting_balance: float = Field(default=100.0, gt=0)
    scanner_interval: float = Field(default=60.0, ge=5)

    # Matches / Differs settings
    digit_window_size: int = Field(default=1000, ge=10, le=5000)
    differs_cold_threshold: float = Field(default=9.0, ge=0.0, le=50.0)
    match_hot_threshold: float = Field(default=11.5, ge=5.0, le=100.0)
    match_max_attempts: int = Field(default=2, ge=1)
    digit_blacklist_trades: int = Field(default=10, ge=0)

    # Parity Engine settings
    parity_min_ticks: int = Field(default=100, ge=20, le=2000)
    parity_buffer_size: int = Field(default=2000, ge=100, le=5000)
    parity_min_ev: float = Field(default=0.002)
    parity_require_confidence_hurdle: bool = True
    parity_allow_even: bool = True
    parity_allow_odd: bool = True
    parity_payout_multiplier: float = Field(default=1.8857, gt=1.0)
    exec_test: bool = False
    exec_test_every: int = Field(default=5, ge=1)
    min_probability: Optional[float] = None


class ScanRequest(BaseModel):
    exclude_symbol: Optional[str] = None


class BacktestRequest(BaseModel):
    symbol: str = Field(default="1HZ100V")
    source: str = Field(default="synthetic", pattern="^(synthetic|deriv)$")
    ticks: int = Field(default=2000, ge=200, le=15000)
    stake: float = Field(default=0.35, gt=0)
    payout_multiplier: float = Field(default=1.8857, gt=1.0)
    buffer_size: int = Field(default=2000, ge=100, le=5000)
    min_ev: float = Field(default=0.002)
    require_confidence_hurdle: bool = False
    seed: Optional[int] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logging.basicConfig(
        level=getattr(logging, CONFIG.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s.%(msecs)03d [%(levelname)-8s] %(name)-14s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    BOT_MANAGER.bind_loop(asyncio.get_running_loop())
    yield
    try:
        await BOT_MANAGER.stop_bot()
    except Exception:
        pass


app = FastAPI(
    title="Deriv Quantitative Trading Bot Web API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {"ok": True, "status": BOT_MANAGER.get_snapshot()["status"]}


@app.get("/api/config")
async def get_config() -> Dict[str, Any]:
    return BOT_MANAGER.get_default_config_payload()


@app.get("/api/state")
async def get_state() -> Dict[str, Any]:
    return BOT_MANAGER.get_snapshot()


@app.post("/api/bot/start")
async def start_bot(req: StartBotRequest) -> Dict[str, Any]:
    try:
        return await BOT_MANAGER.start_bot(req.model_dump())
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except Exception as err:
        logger.error(f"Failed to start bot: {err}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(err))


@app.post("/api/bot/stop")
async def stop_bot() -> Dict[str, Any]:
    try:
        return await BOT_MANAGER.stop_bot()
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@app.post("/api/bot/reset")
async def reset_bot() -> Dict[str, Any]:
    try:
        return await BOT_MANAGER.reset_session()
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@app.post("/api/scanner/run")
async def run_scanner(req: Optional[ScanRequest] = None) -> Dict[str, Any]:
    try:
        exclude = req.exclude_symbol if req else None
        return await BOT_MANAGER.run_market_scan(exclude_symbol=exclude)
    except Exception as err:
        logger.error(f"Scanner failed: {err}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(err))


@app.post("/api/backtest/run")
async def run_backtest(req: BacktestRequest) -> Dict[str, Any]:
    try:
        return await BOT_MANAGER.run_backtest(req.model_dump())
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except Exception as err:
        logger.error(f"Backtest failed: {err}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(err))


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    queue = BOT_MANAGER.subscribe()
    try:
        await websocket.send_json({
            "type": "snapshot",
            "data": BOT_MANAGER.get_snapshot(),
        })
        while True:
            try:
                msg = await asyncio.wait_for(queue.get(), timeout=20.0)
                await websocket.send_json(msg)
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "heartbeat"})
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        BOT_MANAGER.unsubscribe(queue)


# Serve built React SPA if present
if WEB_DIST_DIR.exists():
    assets_dir = WEB_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web-assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path == "ws":
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (WEB_DIST_DIR / full_path).resolve()
        if full_path and candidate.is_file() and WEB_DIST_DIR.resolve() in candidate.parents:
            return FileResponse(str(candidate))
        index_file = WEB_DIST_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        raise HTTPException(status_code=404, detail="Web UI build not found. Run npm run build in web/.")
