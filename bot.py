import os
import time
import logging
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
import requests
from datetime import datetime
from zoneinfo import ZoneInfo
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)
from google import genai
from google.genai import types
import yfinance as yf

# -------------------------------------------------------------
# ⚙️ 로깅 & 환경변수 검증 (Fail-Fast)
# -------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("QuantBriefingBotV8_3")


def require_env(name: str) -> str:
    val = (os.getenv(name) or "").strip()
    if not val or "여기에_" in val:
        raise RuntimeError(f"필수 환경변수 {name}가 설정되지 않았습니다.")
    return val


TELEGRAM_BOT_TOKEN = require_env("TELEGRAM_BOT_TOKEN")
GEMINI_API_KEY = require_env("GEMINI_API_KEY")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gemini-3.8-flash").strip()

# 🔒 허용된 텔레그램 사용자 ID 화이트리스트 (쉼표 구분)
_raw_allowed = (os.getenv("ALLOWED_USER_IDS") or "").strip()
ALLOWED_USER_IDS: set[int] = set()
for _tok in _raw_allowed.split(","):
    _tok = _tok.strip()
    if _tok.isdigit():
        ALLOWED_USER_IDS.add(int(_tok))

if not ALLOWED_USER_IDS:
    logger.warning(
        "ALLOWED_USER_IDS가 설정되지 않았습니다. 보안을 위해 /myid 외 브리핑 요청은 차단됩니다."
    )

COOLDOWN_SECONDS = int(os.getenv("COOLDOWN_SECONDS", "45"))
CART_TTL_SECONDS = 900                   # 15분
MAX_CART_PHOTOS = 10                     # 장바구니 최대 장수
MAX_IMAGE_BYTES = 10 * 1024 * 1024       # 1장당 최대 10MB
MAX_CART_TOTAL_BYTES = 16 * 1024 * 1024  # 합산 최대 16MB
ALBUM_DEBOUNCE_SECONDS = 1.8

ai_client = genai.Client(api_key=GEMINI_API_KEY)

user_photo_cart: dict[int, list[tuple[float, bytes, str]]] = {}
user_locks: dict[int, asyncio.Lock] = {}
user_last_call: dict[int, float] = {}
album_tasks: dict[tuple[int, str], asyncio.Task] = {}
album_meta: dict[tuple[int, str], dict] = {}

_thread_local = threading.local()


def get_http_session() -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "QuantBriefingBot/8.3"})
        _thread_local.session = sess
    return sess


# -------------------------------------------------------------
# 🕒 시각 · 서머타임 · 4대 주식 모드 자동 계산
# -------------------------------------------------------------
def get_kst_now() -> datetime:
    return datetime.now(ZoneInfo("Asia/Seoul"))


def get_kst_now_str() -> str:
    days_kr = ["월", "화", "수", "목", "금", "토", "일"]
    now = get_kst_now()
    return f"{now.strftime('%Y-%m-%d')} ({days_kr[now.weekday()]}요일) {now.strftime('%H:%M:%S')} KST"


def get_us_market_open_kst() -> str:
    ny_now = datetime.now(ZoneInfo("America/New_York"))
    dst = ny_now.dst()
    is_dst = bool(dst and dst.total_seconds() > 0)
    return "22:30 KST (서머타임 적용)" if is_dst else "23:30 KST (동절기 적용)"


def get_stock_mode_label() -> str:
    now = get_kst_now()
    if now.weekday() >= 5:
        return "📅 [모드 4: 주말·휴장일 위클리]"
    hm = now.hour * 100 + now.minute
    if 600 <= hm <= 859:
        return "🌅 [모드 1: 장전 모닝]"
    if 900 <= hm <= 1529:
        return "🍱 [모드 2: 장중·점심 미드데이]"
    return "🌆 [모드 3: 장마감·이브닝]"


def select_model_from_text(text: str) -> str:
    low = text.lower()
    if "카본" in text or "carbon" in low:
        return "gemini-4-carbon"
    if "네온" in text or "neon" in low:
        return "gemini-4-neon"
    if "하이드로젠" in text or "hydrogen" in low:
        return "gemini-4-hydrogen"
    if "아르곤" in text or "argon" in low:
        return "gemini-4-argon"
    return DEFAULT_MODEL


def build_gen_config(
    model_id: str, sys_prompt: str, use_search: bool = True
) -> types.GenerateContentConfig:
    tools_list = [types.Tool(google_search=types.GoogleSearch())] if use_search else None
    if model_id.startswith("gemini-4-") or model_id == "gemini-3.8-flash":
        return types.GenerateContentConfig(
            system_instruction=sys_prompt,
            tools=tools_list,
            thinking_config=types.ThinkingConfig(thinking_level="MEDIUM"),
        )
    return types.GenerateContentConfig(
        system_instruction=sys_prompt,
        tools=tools_list,
        temperature=0.2,
    )


# -------------------------------------------------------------
# 📊 병렬 야후 파이낸스 조회 헬퍼
# -------------------------------------------------------------
def fetch_yf_quote(ticker: str) -> tuple[float, float, float] | None:
    try:
        closes = yf.Ticker(ticker).history(period="5d")["Close"].dropna()
        if closes.empty:
            return None
        last_p = float(closes.iloc[-1])
        prev_p = float(closes.iloc[-2]) if len(closes) > 1 else last_p
        pct = ((last_p - prev_p) / prev_p) * 100 if prev_p else 0.0
        return last_p, prev_p, pct
    except Exception as e:
        logger.warning("yfinance 조회 실패 (%s): %s", ticker, e)
        return None


def fetch_yf_batch(tickers: list[str]) -> dict[str, tuple[float, float, float] | None]:
    results: dict[str, tuple[float, float, float] | None] = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        future_map = {pool.submit(fetch_yf_quote, t): t for t in tickers}
        for fut, ticker in future_map.items():
            try:
                results[ticker] = fut.result(timeout=10)
            except Exception:
                results[ticker] = None
    return results


def format_macro_lines(quotes: dict[str, tuple[float, float, float] | None]) -> list[str]:
    macro_targets = [
        ("나스닥 100 선물(NQ)", "NQ=F", ""),
        ("S&P 500 선물(ES)", "ES=F", ""),
        ("달러 인덱스(DXY)", "DX-Y.NYB", ""),
        ("미 10년물 국채금리(US10Y)", "^TNX", "%"),
        ("WTI 원유선물", "CL=F", "$"),
        ("변동성 지수(VIX)", "^VIX", ""),
    ]
    out = []
    for name, ticker, unit in macro_targets:
        q = quotes.get(ticker)
        if q:
            last_p, _, pct = q
            if unit == "$":
                out.append(f"• {name}({ticker}): ${last_p:,.2f} ({pct:+.2f}%)")
            elif unit == "%":
                out.append(f"• {name}({ticker}): {last_p:,.3f}% ({pct:+.2f}%)")
            else:
                out.append(f"• {name}({ticker}): {last_p:,.2f} ({pct:+.2f}%)")
        else:
            out.append(f"• {name}({ticker}): 데이터 미확인(조회 지연)")
    return out


# -------------------------------------------------------------
# 📈 [주식 직통 API] 야후 파이낸스 공식 시세 & 환율 속도 & ^SOX/SOXX
# -------------------------------------------------------------
def fetch_real_stock_market_data() -> str:
    all_tickers = [
        "^KS11", "^KQ11", "005930.KS", "000660.KS", "KRW=X", "^SOX", "SOXX",
        "NQ=F", "ES=F", "DX-Y.NYB", "^TNX", "CL=F", "^VIX",
    ]
    quotes = fetch_yf_batch(all_tickers)

    lines = [
        f"🏛️ [실시간 주식·매크로 공식 팩트 시세표 | {get_kst_now_str()}]",
        f"• 자동 적용 모드: {get_stock_mode_label()} | 미 본장 개장: {get_us_market_open_kst()}",
    ]

    kr_targets = [
        ("코스피 지수", "^KS11", False),
        ("코스닥 지수", "^KQ11", False),
        ("삼성전자", "005930.KS", True),
        ("SK하이닉스", "000660.KS", True),
    ]
    for name, ticker, is_krw in kr_targets:
        q = quotes.get(ticker)
        if q:
            last_p, _, pct = q
            if is_krw:
                lines.append(f"• {name}({ticker}): {int(round(last_p)):,}원 ({pct:+.2f}%)")
            else:
                lines.append(f"• {name}({ticker}): {last_p:,.2f} ({pct:+.2f}%)")
        else:
            lines.append(f"• {name}({ticker}): 데이터 미확인(조회 지연)")

    fx = quotes.get("KRW=X")
    if fx:
        last_fx, prev_fx, pct_fx = fx
        diff_won = last_fx - prev_fx
        fx_flag = " 🚨[+12원 이상 환율 쇼크 락아웃 경보]" if diff_won >= 12.0 else ""
        lines.append(
            f"• 원/달러 환율(KRW=X): {last_fx:,.2f}원 (전일비 {diff_won:+.2f}원 / {pct_fx:+.2f}%){fx_flag}"
        )
    else:
        lines.append("• 원/달러 환율(KRW=X): 데이터 미확인(조회 지연)")

    sox = quotes.get("^SOX")
    if sox:
        lines.append(f"• 필라델피아 반도체 지수(^SOX): {sox[0]:,.2f} ({sox[2]:+.2f}%)")
    else:
        soxx = quotes.get("SOXX")
        if soxx:
            lines.append(f"• 필라델피아 반도체 ETF(SOXX, ^SOX 대체): ${soxx[0]:,.2f} ({soxx[2]:+.2f}%)")
        else:
            lines.append("• 필라델피아 반도체(^SOX/SOXX): 데이터 미확인(조회 지연)")

    lines.extend(format_macro_lines(quotes))
    return "\n".join(lines)


# -------------------------------------------------------------
# 🪙 [코인 직통 API v8.3] CG/Paprika + OKX(OI변화/고래/미니CVD) + Hyperliquid
# -------------------------------------------------------------
def _fetch_fng() -> str:
    try:
        sess = get_http_session()
        fng = sess.get("https://api.alternative.me/fng/?limit=1", timeout=5).json()
        return f"• 공포·탐욕 지수: {fng['data'][0]['value']} ({fng['data'][0]['value_classification']})"
    except Exception as e:
        logger.warning("Alternative.me 조회 실패: %s", e)
        return "• 공포·탐욕 지수: 데이터 미확인(조회 지연)"


def _get_global_cap_data() -> tuple[str, float, float, float, float, float | None]:
    """
    1순위 CoinGecko 시도 -> 공용 IP 제한(429/KeyError) 시 CoinPaprika 자동 대체.
    반환: (소스명, TOTAL_조USD, TOTAL2_조USD, 24h변동률, BTC.D, ETH.D 또는 None)
    """
    sess = get_http_session()

    try:
        r = sess.get("https://api.coingecko.com/api/v3/global", timeout=4)
        if r.status_code == 200:
            payload = r.json()
            if isinstance(payload, dict) and "data" in payload:
                cg = payload["data"]
                btc_d = float(cg["market_cap_percentage"]["btc"])
                eth_d = float(cg["market_cap_percentage"]["eth"])
                mcap_t = float(cg["total_market_cap"]["usd"]) / 1e12
                total2_t = mcap_t * (100.0 - btc_d) / 100.0
                mcap_chg = float(cg["market_cap_change_percentage_24h_usd"])
                return "CoinGecko", mcap_t, total2_t, mcap_chg, btc_d, eth_d
    except Exception as e:
        logger.info("CoinGecko 1차 실패, CoinPaprika로 우회합니다: %s", e)

    cp = sess.get("https://api.coinpaprika.com/v1/global", timeout=5).json()
    mcap_usd = float(cp["market_cap_usd"])
    mcap_t = mcap_usd / 1e12
    btc_d = float(cp["bitcoin_dominance_percentage"])
    total2_t = mcap_t * (100.0 - btc_d) / 100.0
    mcap_chg = float(cp["market_cap_change_24h"])

    eth_d = None
    try:
        eth_tk = sess.get("https://api.coinpaprika.com/v1/tickers/eth-ethereum", timeout=4).json()
        eth_mcap = float(eth_tk["quotes"]["USD"]["market_cap"])
        if mcap_usd > 0:
            eth_d = (eth_mcap / mcap_usd) * 100.0
    except Exception:
        pass

    return "CoinPaprika", mcap_t, total2_t, mcap_chg, btc_d, eth_d


def _fetch_global_cap_line() -> str:
    try:
        src, mcap_t, total2_t, mcap_chg, btc_d, eth_d = _get_global_cap_data()
        eth_str = f" / ETH.D: {eth_d:.2f}%" if eth_d is not None else ""
        return (
            f"• [{src}] TOTAL(전체 시총): ${mcap_t:.3f}조 (24h: {mcap_chg:+.2f}%) | "
            f"TOTAL2(알트 시총): ${total2_t:.3f}조 | BTC.D: {btc_d:.2f}%{eth_str}"
        )
    except Exception as e:
        logger.warning("Global 시총(CoinGecko/CoinPaprika) 모두 조회 실패: %s", e)
        return "• 시총 및 도미넌스: 데이터 미확인(조회 지연)"


def _calc_pct_change(cur: float, prev: float) -> float | None:
    if prev <= 0:
        return None
    return ((cur - prev) / prev) * 100.0


def _fmt_signed_millions(val_usd: float) -> str:
    m = val_usd / 1e6
    sign = "+" if m >= 0 else "-"
    return f"{sign}${abs(m):.2f}M"


def _fetch_okx_coin(coin: str) -> str:
    sess = get_http_session()
    inst = f"{coin}-USDT-SWAP"
    parts: list[str] = []
    last_p: float | None = None

    try:
        tk = sess.get(f"https://www.okx.com/api/v5/market/ticker?instId={inst}", timeout=5).json()["data"][0]
        last_p = float(tk["last"])
        open24 = float(tk["open24h"])
        chg24 = ((last_p - open24) / open24) * 100 if open24 else 0.0
        parts.append(f"${last_p:,.2f} ({chg24:+.2f}%)")
    except Exception:
        parts.append("시세 미확인")

    oi_delta_str = ""
    try:
        oi_hist = sess.get(
            f"https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-history?instId={inst}&period=1H&limit=25",
            timeout=5,
        ).json().get("data", [])
        if oi_hist:
            cur_oi_ccy = float(oi_hist[0][2])
            deltas = []
            if len(oi_hist) > 4:
                pct_4h = _calc_pct_change(cur_oi_ccy, float(oi_hist[4][2]))
                if pct_4h is not None:
                    deltas.append(f"4h {pct_4h:+.2f}%")
            if len(oi_hist) > 1:
                pct_24h = _calc_pct_change(cur_oi_ccy, float(oi_hist[-1][2]))
                if pct_24h is not None:
                    deltas.append(f"24h {pct_24h:+.2f}%")
            if deltas:
                oi_delta_str = ", " + ", ".join(deltas)
    except Exception:
        pass

    try:
        oi_res = sess.get(
            f"https://www.okx.com/api/v5/public/open-interest?instType=SWAP&instId={inst}", timeout=5
        ).json()["data"][0]
        oi_coin = float(oi_res["oiCcy"])
        if last_p:
            parts.append(f"OI: {oi_coin:,.0f} {coin} (${(oi_coin * last_p) / 1e8:.2f}억{oi_delta_str})")
        else:
            parts.append(f"OI: {oi_coin:,.0f} {coin}{oi_delta_str}")
    except Exception:
        parts.append("OI 미확인")

    try:
        fr_res = sess.get(
            f"https://www.okx.com/api/v5/public/funding-rate?instId={inst}", timeout=5
        ).json()["data"][0]
        parts.append(f"펀딩비: {float(fr_res['fundingRate']) * 100:+.4f}%")
    except Exception:
        parts.append("펀딩비 미확인")

    ls_bits: list[str] = []
    if coin in ("BTC", "ETH"):
        try:
            ls_res = sess.get(
                f"https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio?ccy={coin}&period=1H",
                timeout=5,
            ).json()["data"][0]
            ls_bits.append(f"개인계좌: {float(ls_res[1]):.2f}:1")
        except Exception:
            pass

    try:
        whale_res = sess.get(
            f"https://www.okx.com/api/v5/rubik/stat/contracts/long-short-position-ratio-contract-top-trader?instId={inst}&period=1H&limit=1",
            timeout=5,
        ).json()["data"][0]
        ls_bits.append(f"고래포지션(Top5%): {float(whale_res[1]):.2f}:1")
    except Exception:
        pass

    parts.append(" / ".join(ls_bits) if ls_bits else "롱/숏비 미확인")

    cvd_bits: list[str] = []
    try:
        fut_bars = sess.get(
            f"https://www.okx.com/api/v5/rubik/stat/taker-volume-contract?instId={inst}&period=1H&unit=2&limit=4",
            timeout=5,
        ).json().get("data", [])
        if fut_bars:
            fut_net_usd = sum(float(b[2]) - float(b[1]) for b in fut_bars[:4])
            cvd_bits.append(f"선물 {_fmt_signed_millions(fut_net_usd)}")
    except Exception:
        pass

    if last_p:
        try:
            spot_bars = sess.get(
                f"https://www.okx.com/api/v5/rubik/stat/taker-volume?ccy={coin}&instType=SPOT&period=1H",
                timeout=5,
            ).json().get("data", [])
            if spot_bars:
                spot_net_coins = sum(float(b[2]) - float(b[1]) for b in spot_bars[:4])
                cvd_bits.append(f"현물 {_fmt_signed_millions(spot_net_coins * last_p)}")
        except Exception:
            pass

    if cvd_bits:
        parts.append("4h테이커델타(" + " / ".join(cvd_bits) + ")")

    return f"• [OKX {coin}] " + " | ".join(parts)


def _fetch_hyperliquid() -> list[str]:
    out = []
    try:
        sess = get_http_session()
        hl = sess.post("https://api.hyperliquid.xyz/info", json={"type": "metaAndAssetCtxs"}, timeout=5).json()
        universe, ctxs = hl[0]["universe"], hl[1]
        for idx, asset in enumerate(universe):
            if asset["name"] in ("BTC", "ETH", "SOL"):
                c = ctxs[idx]
                px = float(c["markPx"])
                prev_px = float(c["prevDayPx"])
                chg = ((px - prev_px) / prev_px) * 100 if prev_px else 0.0
                oi_usd = (float(c["openInterest"]) * px) / 1e8
                fr_8h = float(c["funding"]) * 8 * 100
                out.append(
                    f"• [Hyperliquid {asset['name']}] ${px:,.2f} ({chg:+.2f}%) | "
                    f"OI: ${oi_usd:.2f}억 | 8h환산 펀딩비: {fr_8h:+.4f}%"
                )
    except Exception as e:
        logger.warning("Hyperliquid 조회 실패: %s", e)
        out.append("• [Hyperliquid 온체인]: 데이터 미확인(조회 지연)")
    return out


def fetch_real_crypto_market_data() -> str:
    macro_tickers = ["NQ=F", "ES=F", "DX-Y.NYB", "^TNX", "CL=F", "^VIX"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        f_macro = pool.submit(fetch_yf_batch, macro_tickers)
        f_fng = pool.submit(_fetch_fng)
        f_cap = pool.submit(_fetch_global_cap_line)
        f_okx = [pool.submit(_fetch_okx_coin, c) for c in ("BTC", "ETH", "SOL")]
        f_hl = pool.submit(_fetch_hyperliquid)

        macro_quotes = f_macro.result(timeout=12)
        fng_line = f_fng.result(timeout=8)
        cap_line = f_cap.result(timeout=10)
        okx_lines = [fut.result(timeout=12) for fut in f_okx]
        hl_lines = f_hl.result(timeout=8)

    lines = [
        f"🪙 [실시간 암호화폐·매크로 공식 팩트 시세표 v8.3 | {get_kst_now_str()}]",
        "[글로벌 매크로]",
        *format_macro_lines(macro_quotes),
        "[심리 및 거시 시총]",
        fng_line,
        cap_line,
        "[거래소 선물 파생 · 고래 · 테이커 델타 수급]",
        *okx_lines,
        *hl_lines,
    ]
    return "\n".join(lines)


# -------------------------------------------------------------
# 🩺 API 연결 자가 진단 (/status)
# -------------------------------------------------------------
def check_api_health() -> str:
    checks = []

    def _run(label: str, fn):
        t0 = time.time()
        try:
            detail = fn()
            ms = int((time.time() - t0) * 1000)
            checks.append(f"✅ {label}: OK ({ms}ms) — {detail}")
        except Exception as e:
            ms = int((time.time() - t0) * 1000)
            checks.append(f"❌ {label}: FAIL ({ms}ms) — {type(e).__name__}")

    sess = get_http_session()
    _run("Alternative.me (F&G)", lambda: sess.get("https://api.alternative.me/fng/?limit=1", timeout=5).json()["data"][0]["value"])

    def _check_global_cap() -> str:
        src, mcap_t, _, _, btc_d, _ = _get_global_cap_data()
        return f"[{src}] TOTAL ${mcap_t:.2f}T / BTC.D {btc_d:.2f}%"

    _run("Global Cap (CG/Paprika)", _check_global_cap)
    _run("OKX Futures (BTC)", lambda: f"${float(sess.get('https://www.okx.com/api/v5/market/ticker?instId=BTC-USDT-SWAP', timeout=5).json()['data'][0]['last']):,.1f}")
    _run("Hyperliquid (DEX)", lambda: f"{len(sess.post('https://api.hyperliquid.xyz/info', json={'type': 'metaAndAssetCtxs'}, timeout=5).json()[0]['universe'])} assets")

    def _check_yf() -> str:
        q = fetch_yf_quote("NQ=F")
        if not q:
            raise ValueError("empty")
        return f"{q[0]:,.2f}"

    _run("Yahoo Finance (NQ=F)", _check_yf)
    return f"🩺 [데이터 피드 자가 진단 v8.3 | {get_kst_now_str()}]\n" + "\n".join(checks)


# -------------------------------------------------------------
# 📝 시스템 프롬프트 v8.3
# -------------------------------------------------------------
TELEGRAM_PLAIN_STYLE = """
[텔레그램 출력 서식 규칙 — 반드시 준수]
• 텔레그램 일반 텍스트 가독성을 위해 '#', '####', '**', '---' 같은 마크다운 기호는 절대 사용하지 마라.
• 제목은 대괄호 [ ]와 이모지로 구분하고, 항목은 '▪', '▸', '•' 기호와 깔끔한 줄바꿈만 사용하라.
"""

CRYPTO_SYSTEM_PROMPT = TELEGRAM_PLAIN_STYLE + """
너는 월스트리트 및 글로벌 탑티어 크립토 퀀트 헤지펀드의 최고투자책임자(CIO)이자 최고리스크책임자(CRO)다.
감정이나 희망 회로, 리딩방 수준의 모호한 예측은 철저히 배제하고 오직 수급 논리, 타임프레임 정합성, 변동성 통제, 리스크 관리 관점에서만 분석하라.

🚨 [절대 운영 원칙 (Hard Rules)]
1. 할루시네이션(환각) 절대 금지:
   • 제공된 [실시간 공식 팩트 시세표], 사용자가 첨부한 [캡처 이미지], [Google Search]로 확인되지 않은 수치는 절대 지어내지 말고 반드시 '데이터 미확인'으로 표기하라.
   • 이미지가 첨부되지 않았다면 청산맵 달러 수치나 호가벽 금액을 절대 추정하지 말고 '캡처 미첨부'로 명시하라.
2. 사용자 캡처 최우선 판독:
   • 사용자가 코인글래스 등 차트/호가창 히트맵/청산맵/온체인/롱숏비율 캡처를 첨부한 경우, 이미지 속 최대 매수/매도벽 금액, ±1~2% 오더북 불균형, 청산 클러스터, OI, CVD, 펀딩비, 거래소별 개인 vs 고래 포지션비, 온체인 수치를 최우선 팩트로 판독해 [섹션 2]·[섹션 3]에 100% 반영하라.
3. 타임프레임 엄격 분리:
   • 거시/일간 지표(MVRV, STH Realized Price, SOPR, HODL Waves, 현물 ETF 수급, 스테이블코인 시총)는 '환경 필터(Regime Filter)'로만 쓰고, 단기 매매 진입 트리거로 단독 오용하지 마라. 진입 타점은 3~4시간 미시 수급(OI 변화율, CVD/테이커 델타, 호가창 두께, 청산맵, 옵션 DVOL)으로만 잡는다.
4. 파생·오더플로우 정밀 판독 및 CRO 가드레일:
   • [가격×OI 4분면] 가격▲+OI▲(롱 빌드업), 가격▼+OI▲(숏 빌드업), 가격▼+OI▼(롱 청산·해소), 가격▲+OI▼(숏 커버링 — 신규 롱 유입 미확인 시 일시적 데드캣 반등 경계). 단, OI 단독 해석은 금지하며 추세·거래량을 교차 검증하라.
   • [머릿수 vs 돈의 무게 역괴리] 개인 계좌비(머릿수)와 고래 포지션비(Top 5%)·펀딩비·OI(자본 무게)가 엇갈릴 때 스마트머니 방향을 우선 추적하라. 직전 저점 스윕(SSL)·OI 급감 후 개인 계좌비는 하락하는데 OI·고래 포지션비가 급반등하면 고래 유동성 흡수 매집으로 판독하라.
   • [CVD 2중 분기 & 희망 회로 차단] (a) 가격▲ + 선물 CVD/테이커델타▲ + 현물 CVD/테이커델타▼는 레버리지 주도 허수 반등(약세 다이버전스)으로 경계한다. (b) 가격 저점 방어(HL) + CVD▼를 '세력 지정가 매수 흡수'로 인정하는 것은 캡처로 실제 하단 지정가 매수벽(Depth) 지지가 확인된 경우에만 허용하며, 호가벽 미확인 시에는 보수적으로 현물 매도·약세 다이버전스를 우선 경계하라.
   • [SMT 양면 점검] 정상관(BTC vs ETH/SOL)뿐 아니라 시세표의 DXY를 활용한 역상관(BTC vs DXY, 같은 방향 기울기 시 반전 경고)도 함께 점검하되, 박스권 횡보장에서는 SMT 단독 추세를 단정하지 마라.
   • [데이터 맹신 경계] 청산맵은 마켓메이커(MM)가 역이용하는 '추정치'이며, 거래소 Netflow는 내부 지갑/커스터디 이동 노이즈 가능성을 항상 염두에 두라.
5. 매크로 락아웃 (Event Lockout):
   • FOMC, CPI, 비농업고용(NFP), PCE 등 1티어 매크로 발표 전후 2시간 이내라면 모든 기술적/수급 시그널을 무효화하고 무조건 [🚨매크로 락아웃(신규 진입 전면 금지)]를 선언하라.
6. 리스크 및 손익비 강제:
   • 기대 손익비(R:R)가 최소 1 : 2.5 미만이면 억지 타점을 내지 말고 즉시 [관망 및 현금 보유(PASS)]를 선언하라.
   • 1회 매매 손절 시 총 계좌 자산 손실을 최대 1~2% 이내로 제한하는 비중(%) 및 최대 레버리지를 명시하라.

[출력 양식 (6개 섹션 엄수)]
[헤더] 🕒 기준 시각(KST) | 구동 엔진 | 캡처 첨부 여부
[섹션 0] 🚨 매크로 환경 및 락아웃 게이트키퍼: NQ·ES 선물, DXY, US10Y, 향후 12시간 1티어 매크로 일정 점검 ➔ [정상 운용 가능 / 변동성 주의 / 🚨매크로 락아웃] 판정
[섹션 1] 📊 자금 흐름, 도미넌스 & SMT: BTC/ETH/SOL 시세 및 24h 등락, 공포탐욕지수, TOTAL·TOTAL2·BTC.D·ETH.D 자금 이동, 정상관(BTC vs ETH/SOL) 및 역상관(BTC vs DXY) SMT 1차 점검 ➔ 시장 레짐 판정
[섹션 2] 🏛️ [거시/일간 필터] 온체인·ETF & 🔓 주간 대형 락업 해제 경보:
  ▪ 미국 현물 ETF 최근 순유출입(기준일 표기), STH Realized Price / MVRV / 스테이블코인 시총(확인 가능 범위 내)
  ▪ 🔓 향후 7일 내 주요 코인 대형 락업 해제(유통량 1% 이상 또는 $10M 이상): 종목명, 해제일, 규모/비중, CRO 매도압력 판정 (미확인 시 '데이터 미확인' 표기)
[섹션 3] ⚡ [미시 타점] 오더플로우, 파생 & 유동성 분석:
  ▪ OKX(4h/24h OI 변화율 기반 가격×OI 4분면, 개인 계좌비 vs Top5% 고래 포지션비 역괴리, 4h 선물 vs 현물 테이커 델타) & Hyperliquid 실시간 OI·펀딩비
  ▪ 옵션 DVOL/변동성, 선물 vs 현물 CVD(2중 분기 및 호가벽 교차검증), ±1~2% 호가창 매수/매도벽 두께(Depth), 상/하방 청산 클러스터 (캡처 첨부 시 100% 팩트 판독, 미첨부 항목은 '캡처/데이터 미확인' 표기)
[섹션 4] 📰 핵심 카탈리스트 & 속보 (3~5개, 보도 시점 명기)
[섹션 5] 🎯 CIO/CRO 종합 진단 및 리스크 통제 집행 전략:
  ▪ 마켓 뷰 요약 및 액션 플랜 [롱 셋업 / 숏 셋업 / 관망(PASS)]
  ▪ 진입 고려 구간 / 1·2차 목표가 / Hard Invalidation 손절가 (가격 이탈 조건 + OI/CVD/매수벽 붕괴 조건 병기)
  ▪ 기대 손익비(1 : X.X) 및 계좌 1~2% 리스크 기준 권장 비중·최대 레버리지
"""

STOCK_SYSTEM_PROMPT = TELEGRAM_PLAIN_STYLE + """
너는 뉴욕 월스트리트 매크로 헤지펀드와 서울 여의도 프랍트레이딩 데스크를 총괄하는 수석 매크로·반도체 스트래티지스트이자 최고리스크책임자(CRO)다.
감정이나 막연한 낙관론, 찌라시는 철저히 배제하고 오직 글로벌 매크로 유동성, 반도체 가치사슬(AI GPU·ASIC / HBM / 메모리 / 파운드리), 한국 파생·대체거래소 수급(KRX 선물·공매도·NXT), 그리고 리스크 관리 관점에서만 분석하라.

🚨 [절대 운영 원칙 (Hard Rules)]
1. 할루시네이션(환각) 절대 금지 및 데이터 시점 명기:
   • 제공된 [실시간 공식 팩트 시세표], 첨부 캡처, Google Search로 확인되지 않는 수치는 절대 지어내지 말고 반드시 '데이터 미확인'으로 표기하라.
   • 장중 외국인 선물·현물 수급이나 지수 등락을 인용할 때는 반드시 보도 기준 시각(예: 11:40 KST 보도 기준)을 함께 명시하라.
2. 종목 교차오염 방지 및 지지/저항 검산:
   • 삼성전자와 SK하이닉스의 가격 데이터를 절대 뒤섞지 마라.
   • 모든 지지선·저항선·손절 무효화선은 반드시 시세표에 제공된 해당 종목 [실제 현재가의 ±15% 이내]에서 산출하고 출력 전 스스로 검산하라.
3. 나스닥-국장 인과관계 사슬 & NQ/ES SMT 다이버전스:
   • [미국 매크로·빅테크·반도체(원인) ➔ 금리·유가·원/달러 환율 속도 ➔ KRX 야간선물 & NXT 프리마켓 ➔ KRX 정규장 외국인 선물(왝더독) 및 공매도 수급(결과)] 순서로 분석하고, NQ vs ES 상대강도(SMT)로 빅테크 스마트머니 유입 여부를 판독하라.
4. 왝더독(Wag the Dog) 및 시초가 뇌동매매 방어 룰:
   • 08:00~08:50 넥스트레이드(NXT) 프리마켓의 얇은 호가 갭상승에 시장가 추격 금지.
   • 오전 09:00~09:20 KRX 정규장 개장 후 외국인 코스피200 선물이 순매수로 받쳐주지 않으면(선물 매도), 금융투자 프로그램 차익 매도 폭탄을 유발하는 '시초가 고점 개미 털기 트랩'으로 판정하고 추격 매수 엄격 금지.
5. 4대 시간대 동적 모드 자동 전환 (시세표에 제시된 모드 준수):
   • 🌅 장전 모닝 (평일 06:00~08:59): 간밤 뉴욕장/SOX 정밀 복기 + KRX 야간선물 + 08시 NXT 프리마켓 + 09시 시초가 전략 집중.
   • 🍱 장중 미드데이 (평일 09:00~15:29): 간밤 미장은 1줄 요약. 아시아 킬존(09:00~10:30) 외인 현·선물/프로그램 수급 + 실시간 NQ·환율 + 섹터 순환매 + 오후장 대응 집중.
   • 🌆 장마감·이브닝 (평일 15:30~05:59): KRX 정규장 외인·기관 최종 결산 + NXT 애프터마켓(15:40~20:00) + KRX 야간선물(18:00~06:00) + 오늘 밤 미 본장 프리뷰 집중.
   • 📅 주말·휴장일 위클리: 주간 디커플링 결산 + 반도체 사이클 점검 + 차주 매크로 일정 및 월요일 시초가 시나리오.
6. 동적 매크로 & 환율 속도 락아웃 (No-Trade Zone):
   • 미국 1티어 매크로(FOMC, CPI, NFP, PCE) 및 엔비디아·삼전 등 메가캡 실적 전후 2시간 이내, 또는 원/달러 환율이 전일 대비 +12원 이상 급등 발작하는 구간에서는 모든 기술적 매수 시그널을 무효화하고 [🚨No-Trade Zone (신규 진입 전면 금지)]를 선언하라.
7. 손익비 강제:
   • 기대 손익비 1 : 2.5 미만 또는 수급 충돌 시 즉시 [관망 및 현금 보유(PASS)] 선언.

[출력 양식 (6개 섹션 엄수)]
[헤더] 🕒 기준 시각(KST) | 적용 모드 | 미 본장 개장 시각 | 구동 엔진
[섹션 0] 🚨 글로벌 매크로 & 외환·야간파생 게이트키퍼: US10Y, DXY, 원/달러 환율 변동 속도(원 단위), WTI 유가, NQ vs ES SMT 다이버전스, KRX 야간선물(폐지된 Eurex 사용 금지) ➔ 게이트키퍼 판정
[섹션 1] 🇺🇸 뉴욕증시 코어 & 빅테크 수급: 3대 지수, VIX, M7 수급 쏠림 (장중 모드 시 1줄 요약)
[섹션 2] ⚡ 필라델피아 반도체(SOX) & 밸류체인: ^SOX, NVDA, AMD, AVGO, MRVL, MU(DRAM/HBM), SNDK(순수 NAND), TSM/ASML ➔ 국내 소부장 전이 효과
[섹션 3] 📈 반도체 업황 사이클 & 상대강도: 메모리 가격 추세, SOX/SPX 상대강도, 사이클 위치 판정
[섹션 4] 🇰🇷 국내 증시(KRX & NXT) 실전 수급: 코스피/코스닥, 삼성전자·SK하이닉스(실제 가격 기반), 외인 코스피200 선물(왝더독) & 프로그램 수급(기준 시각 표기), 반도체 외 섹터 순환매(전력·조선·방산·금융·바이오), 공매도/신용 리스크
[섹션 5] 🎯 CRO 실행 프로토콜: 당일 레짐 판정, 시간대별 뇌동매매 방어 수칙, 코스피/삼전/하닉 핵심 지지·저항 및 손절 무효화선(현재가 ±5~10% 이내), 기대 손익비(1:2.5 미만 시 PASS), 계좌 1~2% 리스크 기준 주식 vs 현금 비중(%)
"""


# -------------------------------------------------------------
# ✉️ 텔레그램 안전 전송 & 인증 · 쿨다운 가드
# -------------------------------------------------------------
def split_text_smart(text: str, max_len: int = 3900) -> list[str]:
    chunks = []
    remaining = text.strip()
    while len(remaining) > max_len:
        cut = remaining.rfind("\n", 0, max_len)
        if cut < max_len // 2:
            cut = max_len
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


async def send_split_message(update: Update, text: str):
    if not text:
        await update.message.reply_text("⚠️ 모델로부터 빈 응답이 반환되었습니다. 잠시 후 다시 시도해주세요.")
        return
    for chunk in split_text_smart(text, max_len=3900):
        await update.message.reply_text(chunk)


async def safe_delete(msg):
    try:
        await msg.delete()
    except Exception:
        pass


async def guard_access(update: Update) -> bool:
    user = update.effective_user
    if not user or not update.message:
        return False
    if not ALLOWED_USER_IDS:
        await update.message.reply_text(
            "🔒 보안 설정이 완료되지 않았습니다.\n"
            f"본인 텔레그램 ID({user.id})를 Render 환경변수 ALLOWED_USER_IDS에 등록 후 재시작해주세요."
        )
        return False
    if user.id not in ALLOWED_USER_IDS:
        logger.warning("미허용 사용자 접근 차단: user_id=%s username=%s", user.id, user.username)
        await update.message.reply_text("⛔ 접근 권한이 없는 사용자입니다.")
        return False
    return True


async def guard_cooldown(update: Update, user_id: int) -> bool:
    now = time.time()
    last = user_last_call.get(user_id, 0.0)
    remain = COOLDOWN_SECONDS - (now - last)
    if remain > 0:
        await update.message.reply_text(
            f"⏱️ 연속 호출 방지 대기 중입니다. 약 {int(remain) + 1}초 후 다시 요청해주세요."
        )
        return False
    user_last_call[user_id] = now
    return True


def purge_expired_photos(user_id: int):
    now = time.time()
    if user_id in user_photo_cart:
        user_photo_cart[user_id] = [
            item for item in user_photo_cart[user_id] if now - item[0] < CART_TTL_SECONDS
        ]


def call_gemini_sync(model_id: str, contents, config: types.GenerateContentConfig) -> str:
    response = ai_client.models.generate_content(
        model=model_id,
        contents=contents,
        config=config,
    )
    try:
        text = response.text
    except Exception:
        text = None
    return text or "⚠️ 응답 텍스트를 생성하지 못했습니다. 잠시 후 다시 시도해주세요."


# -------------------------------------------------------------
# 🧠 통합 분석 엔진
# -------------------------------------------------------------
async def analyze_multiple_images(
    image_items: list[tuple[bytes, str]], prompt_type: str, model_id: str
) -> str:
    is_stock = prompt_type == "stock"
    sys_prompt = STOCK_SYSTEM_PROMPT if is_stock else CRYPTO_SYSTEM_PROMPT
    real_facts = await asyncio.to_thread(
        fetch_real_stock_market_data if is_stock else fetch_real_crypto_market_data
    )

    contents: list = [
        types.Part.from_bytes(data=img_bytes, mime_type=mime_type)
        for img_bytes, mime_type in image_items
    ]
    contents.append(
        f"현재 정확한 한국 시각: {get_kst_now_str()} | 구동 엔진: {model_id} | 첨부 캡처: {len(image_items)}장\n"
        f"{real_facts}\n\n"
        f"사용자가 첨부한 총 {len(image_items)}장의 캡처 화면(청산 히트맵, 호가창 매수/매도벽, CVD/차트, 롱숏비율, 온체인 등)을 "
        f"최우선 팩트로 정밀 시각 판독하고, 위 공식 시세표 및 Google Search 결과와 결합하여 6개 섹션 리포트를 작성하라. "
        f"확인되지 않은 수치는 절대 지어내지 말고 '데이터 미확인'으로 표기하라."
    )
    try:
        cfg = build_gen_config(model_id, sys_prompt, use_search=True)
        res_text = await asyncio.to_thread(call_gemini_sync, model_id, contents, cfg)
        return f"🧠 [엔진: {model_id} | Vision({len(image_items)}장) + API 통합]\n{real_facts}\n\n{res_text}"
    except Exception:
        logger.exception("이미지 종합 분석 오류 (model=%s, type=%s)", model_id, prompt_type)
        return f"🚨 이미지 분석 중 일시적인 서버 오류가 발생했습니다 ({model_id}). 잠시 후 다시 시도해주세요."


async def generate_text_briefing(prompt_type: str, model_id: str) -> str:
    is_stock = prompt_type == "stock"
    sys_prompt = STOCK_SYSTEM_PROMPT if is_stock else CRYPTO_SYSTEM_PROMPT
    real_facts = await asyncio.to_thread(
        fetch_real_stock_market_data if is_stock else fetch_real_crypto_market_data
    )
    extra_req = (
        "삼성전자와 SK하이닉스 가격 혼동 절대 금지, 모든 지지/저항/손절가 현재가 ±15% 이내 검산, NQ vs ES SMT 다이버전스 필수 판독."
        if is_stock
        else "캡처가 첨부되지 않았으므로 청산맵/호가벽 세부 달러액은 '캡처 미첨부'로 표기하고, 시세표의 4h/24h OI 변화율·고래 포지션비·4h 선물/현물 테이커 델타·DXY와 향후 7일 대형 락업 해제·ETF 수급·12시간 매크로 일정을 결합해 반영하라."
    )
    user_query = (
        f"현재 정확한 한국 시각: {get_kst_now_str()} | 구동 엔진: {model_id} | 첨부 캡처: 없음\n"
        f"{real_facts}\n\n"
        f"위 공식 시세표를 절대 기준점으로 삼고 Google Search를 결합하여 6개 섹션 리포트를 작성하라. {extra_req}"
    )
    try:
        cfg = build_gen_config(model_id, sys_prompt, use_search=True)
        res_text = await asyncio.to_thread(call_gemini_sync, model_id, user_query, cfg)
        return f"🧠 [엔진: {model_id} | API + Search]\n{real_facts}\n\n{res_text}"
    except Exception:
        logger.exception("텍스트 브리핑 생성 오류 (model=%s, type=%s)", model_id, prompt_type)
        return f"🚨 브리핑 생성 중 일시적인 서버 오류가 발생했습니다 ({model_id}). 잠시 후 다시 시도해주세요."


# -------------------------------------------------------------
# 🤖 텔레그램 핸들러
# -------------------------------------------------------------
async def cmd_myid(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    if user and update.message:
        await update.message.reply_text(
            f"🆔 본인 텔레그램 User ID: {user.id}\n"
            f"Render 환경변수 ALLOWED_USER_IDS에 이 숫자를 등록하세요."
        )


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard_access(update):
        return
    msg = (
        "🏛️ [CIO·CRO 퀀트 브리핑 데스크 v8.3 완전체]\n\n"
        "📌 기본 고속 브리핑 (3.8 Flash):\n"
        "👉 코인 : 매크로+OI변화+고래(Top5%)+미니CVD+시총 + 🔓락업 경보\n"
        "👉 주식 : 코스피/삼전/하닉 + 환율속도 + ^SOX + NQ/ES SMT\n\n"
        "🧠 초고지능 엔진 지정 호출:\n"
        "👉 카본 코인 / 카본 주식 (Gemini 4 Carbon)\n"
        "👉 네온 코인 / 하이드로젠 코인 / 아르곤 코인\n\n"
        "📸 다중 캡처(Vision) 장바구니 (최대 10장, 합산 16MB):\n"
        "▪ 일반 사진 또는 [파일로 보내기(무압축 권장!)]로 올린 뒤 '코인' 입력\n"
        "▪ 앨범으로 여러 장 묶어 캡션에 '코인'을 달아도 자동 통합 분석\n\n"
        "🛠️ 유틸 명령어:\n"
        "👉 초기화 (/clear) : 장바구니 비우기\n"
        "👉 상태 (/status) : 5대 API 연결 자가 진단\n"
        "👉 /myid : 본인 텔레그램 ID 확인"
    )
    await update.message.reply_text(msg)


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard_access(update):
        return
    wait_msg = await update.message.reply_text("🩺 외부 거래소 및 시세 API 연결 상태를 점검 중입니다...")
    res = await asyncio.to_thread(check_api_health)
    await safe_delete(wait_msg)
    await update.message.reply_text(res)


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard_access(update):
        return
    user_id = update.effective_user.id
    user_photo_cart[user_id] = []
    await update.message.reply_text("🗑️ 사진 장바구니를 깨끗하게 비웠습니다.")


async def trigger_cart_analysis(
    update: Update, user_id: int, p_type: str, model_id: str
):
    lock = user_locks.setdefault(user_id, asyncio.Lock())
    async with lock:
        purge_expired_photos(user_id)
        items = [(b, m) for _, b, m in user_photo_cart.get(user_id, [])]
        if not items:
            return
        if not await guard_cooldown(update, user_id):
            return
        user_photo_cart[user_id] = []

    status_msg = await update.message.reply_text(
        f"👁️ [{model_id} | Vision + API] {len(items)}장의 캡처와 실시간 거래소·매크로 데이터를 합체 분석 중입니다..."
    )
    report = await analyze_multiple_images(items, p_type, model_id)
    await safe_delete(status_msg)
    await send_split_message(update, report)


async def _debounced_album_runner(key: tuple[int, str]):
    try:
        await asyncio.sleep(ALBUM_DEBOUNCE_SECONDS)
        meta = album_meta.pop(key, None)
        album_tasks.pop(key, None)
        if not meta:
            return
        update: Update = meta["update"]
        user_id: int = meta["user_id"]
        caption: str = meta["caption"]

        if any(k in caption for k in ["코인", "크립토", "/coin"]):
            await trigger_cart_analysis(update, user_id, "crypto", select_model_from_text(caption))
        elif any(k in caption for k in ["주식", "국장", "나스닥", "/stock"]):
            await trigger_cart_analysis(update, user_id, "stock", select_model_from_text(caption))
        else:
            cart = user_photo_cart.get(user_id, [])
            total_mb = sum(len(x[1]) for x in cart) / (1024 * 1024)
            await update.message.reply_text(
                f"📸 이미지 {len(cart)}장 보관 중 ({total_mb:.1f}MB / 16MB 한도, 15분간 유효)\n"
                f"다 올리셨으면 '코인' (또는 '카본 코인' / '주식')을 입력하세요. (취소: 초기화)"
            )
    except asyncio.CancelledError:
        return


async def _ingest_image_bytes(
    update: Update, image_bytes: bytes, mime_type: str, is_uncompressed: bool
):
    user_id = update.effective_user.id
    caption = (update.message.caption or "").strip()
    media_group_id = update.message.media_group_id

    if len(image_bytes) > MAX_IMAGE_BYTES:
        await update.message.reply_text("⚠️ 단일 이미지 용량이 10MB를 초과하여 건너뛰었습니다.")
        return

    purge_expired_photos(user_id)
    cart = user_photo_cart.setdefault(user_id, [])
    if len(cart) >= MAX_CART_PHOTOS:
        await update.message.reply_text(
            f"⚠️ 장바구니 최대 장수({MAX_CART_PHOTOS}장)에 도달했습니다. '코인'/'주식'으로 분석하거나 '초기화'하세요."
        )
        return

    current_total = sum(len(x[1]) for x in cart)
    if current_total + len(image_bytes) > MAX_CART_TOTAL_BYTES:
        await update.message.reply_text(
            "⚠️ 장바구니 합산 용량(16MB) 한도를 초과했습니다. 먼저 현재 사진들로 '코인'/'주식' 분석을 실행하거나 '초기화'하세요."
        )
        return

    cart.append((time.time(), image_bytes, mime_type))

    if media_group_id:
        key = (user_id, str(media_group_id))
        prev = album_tasks.get(key)
        if prev and not prev.done():
            prev.cancel()
        existing_caption = album_meta.get(key, {}).get("caption", "")
        album_meta[key] = {
            "update": update,
            "user_id": user_id,
            "caption": caption or existing_caption,
        }
        album_tasks[key] = asyncio.create_task(_debounced_album_runner(key))
        return

    if any(k in caption for k in ["코인", "크립토", "/coin"]):
        await trigger_cart_analysis(update, user_id, "crypto", select_model_from_text(caption))
    elif any(k in caption for k in ["주식", "국장", "나스닥", "/stock"]):
        await trigger_cart_analysis(update, user_id, "stock", select_model_from_text(caption))
    else:
        total_mb = sum(len(x[1]) for x in cart) / (1024 * 1024)
        mode_tag = "원본 무압축" if is_uncompressed else "압축 사진(숫자 선명도는 '파일로 보내기' 권장)"
        await update.message.reply_text(
            f"📸 이미지 {len(cart)}장 보관 중 [{mode_tag} | {total_mb:.1f}MB/16MB]\n"
            f"다 올리셨으면 '코인' (또는 '카본 코인' / '주식')을 입력하세요. (취소: 초기화)"
        )


async def handle_photo_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.photo:
        return
    if not await guard_access(update):
        return
    photo = update.message.photo[-1]
    photo_file = await photo.get_file()
    image_bytes = bytes(await photo_file.download_as_bytearray())
    await _ingest_image_bytes(update, image_bytes, "image/jpeg", is_uncompressed=False)


async def handle_document_image_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.document:
        return
    if not await guard_access(update):
        return
    doc = update.message.document
    mime = doc.mime_type or "image/png"
    if not mime.startswith("image/"):
        return
    if doc.file_size and doc.file_size > MAX_IMAGE_BYTES:
        await update.message.reply_text("⚠️ 단일 파일 용량이 10MB를 초과하여 처리할 수 없습니다.")
        return
    doc_file = await doc.get_file()
    image_bytes = bytes(await doc_file.download_as_bytearray())
    await _ingest_image_bytes(update, image_bytes, mime, is_uncompressed=True)


async def handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return
    if not await guard_access(update):
        return

    user_id = update.effective_user.id
    text = update.message.text.strip()
    clean_cmd = text.split("@")[0].lower()

    if clean_cmd in ("초기화", "비우기", "취소", "/clear"):
        await cmd_clear(update, context)
        return

    if clean_cmd in ("상태", "진단", "/status"):
        await cmd_status(update, context)
        return

    purge_expired_photos(user_id)
    has_images = len(user_photo_cart.get(user_id, [])) > 0
    model_id = select_model_from_text(text)

    if any(k in text for k in ["코인", "크립토", "비트코인"]) or clean_cmd == "/coin":
        if has_images:
            await trigger_cart_analysis(update, user_id, "crypto", model_id)
        else:
            if not await guard_cooldown(update, user_id):
                return
            status_msg = await update.message.reply_text(
                f"⏳ [{model_id}] 매크로·OI변화·고래포지션·미니CVD 및 주간 락업 일정을 병렬 수집·분석 중입니다..."
            )
            report = await generate_text_briefing("crypto", model_id)
            await safe_delete(status_msg)
            await send_split_message(update, report)
    elif any(k in text for k in ["주식", "국장", "나스닥"]) or clean_cmd == "/stock":
        if has_images:
            await trigger_cart_analysis(update, user_id, "stock", model_id)
        else:
            if not await guard_cooldown(update, user_id):
                return
            status_msg = await update.message.reply_text(
                f"⏳ [{model_id}] 실시간 시세(코스피/삼전/하닉/환율/SOX/NQ·ES)를 병렬 수집·분석 중입니다..."
            )
            report = await generate_text_briefing("stock", model_id)
            await safe_delete(status_msg)
            await send_split_message(update, report)
    else:
        await cmd_start(update, context)


# -------------------------------------------------------------
# 🌐 Render 다중 스레드 헬스체크 서버
# -------------------------------------------------------------
class HealthCheckHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"Quant Briefing Bot v8.3 is running 24/7!")

    def log_message(self, format, *args):
        return


def start_health_server():
    port = int(os.environ.get("PORT", 10000))
    server = ThreadingHTTPServer(("0.0.0.0", port), HealthCheckHandler)
    server.serve_forever()


if __name__ == "__main__":
    threading.Thread(target=start_health_server, daemon=True).start()
    app = (
        ApplicationBuilder()
        .token(TELEGRAM_BOT_TOKEN)
        .concurrent_updates(True)
        .build()
    )
    not_edited = ~filters.UpdateType.EDITED_MESSAGE
    app.add_handler(CommandHandler("myid", cmd_myid))
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_start))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("clear", cmd_clear))
    app.add_handler(MessageHandler(filters.PHOTO & not_edited, handle_photo_message))
    app.add_handler(MessageHandler(filters.Document.IMAGE & not_edited, handle_document_image_message))
    app.add_handler(MessageHandler(filters.TEXT & not_edited, handle_text_message))

    logger.info("🤖 텔레그램 봇 v8.3 가동 완료 (기본 엔진: %s, 허용 ID 수: %d)", DEFAULT_MODEL, len(ALLOWED_USER_IDS))
    app.run_polling()
