import os
import io
import asyncio
import threading
import requests
from http.server import HTTPServer, BaseHTTPRequestHandler
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
from google import genai
from google.genai import types
import yfinance as yf

# 🔑 랜더 환경변수에서 키 자동 로드
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "여기에_텔레그램_봇_토큰_입력")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "여기에_구글_AI_스튜디오_API_키_입력")
MODEL_NAME = "gemini-3.8-flash"

ai_client = genai.Client(api_key=GEMINI_API_KEY)
user_photo_cart = {}

# -------------------------------------------------------------
# 📈 [주식 직통 API] 야후 파이낸스 공식 시세 & SMT 데이터 수집기
# -------------------------------------------------------------
def fetch_real_stock_market_data() -> str:
    targets = {
        "삼성전자": "005930.KS", "SK하이닉스": "000660.KS",
        "나스닥 100 선물 (NQ)": "NQ=F", "S&P 500 선물 (ES)": "ES=F",
        "원/달러 환율": "KRW=X", "미 10년물 국채금리": "^TNX", "필라델피아 반도체(SOXX)": "SOXX"
    }
    lines = ["🏛️ [실시간 주식 거래소 공식 팩트 시세표 (오차 0%)]"]
    for name, ticker in targets.items():
        try:
            t = yf.Ticker(ticker)
            hist = t.history(period="5d")
            if not hist.empty:
                last_p = hist['Close'].iloc[-1]
                prev_p = hist['Close'].iloc[-2] if len(hist) > 1 else last_p
                pct = ((last_p - prev_p) / prev_p) * 100
                if "KS" in ticker:
                    lines.append(f"- {name}({ticker}): 현재가 {int(last_p):,}원 (등락률: {pct:+.2f}%)")
                else:
                    lines.append(f"- {name}({ticker}): 현재가 {last_p:,.2f} (등락률: {pct:+.2f}%)")
            else:
                lines.append(f"- {name}: 데이터 조회 지연")
        except Exception:
            lines.append(f"- {name}: 조회 일시 불가")
    return "\n".join(lines)

# -------------------------------------------------------------
# 🪙 [코인 직통 API] OKX + Hyperliquid + CoinGecko + F&G 수집기
# -------------------------------------------------------------
def fetch_real_crypto_market_data() -> str:
    lines = ["🪙 [실시간 암호화폐 거래소 공식 팩트 시세표 (오차 0%)]"]

    # 1. 공포·탐욕 지수 (Alternative.me)
    try:
        fng = requests.get("https://api.alternative.me/fng/?limit=1", timeout=5).json()
        val = fng["data"][0]["value"]
        cls = fng["data"][0]["value_classification"]
        lines.append(f"- 공포·탐욕 지수 (Fear & Greed): {val} ({cls})")
    except Exception:
        lines.append("- 공포·탐욕 지수: 조회 지연")

    # 2. BTC 도미넌스 & 전체 시가총액 (CoinGecko)
    try:
        cg = requests.get("https://api.coingecko.com/api/v3/global", timeout=5).json()["data"]
        btc_d = cg["market_cap_percentage"]["btc"]
        eth_d = cg["market_cap_percentage"]["eth"]
        mcap_usd = cg["total_market_cap"]["usd"] / 1e12  # 조 달러 단위
        mcap_chg = cg["market_cap_change_percentage_24h_usd"]
        lines.append(f"- 전체 시가총액(TOTAL): ${mcap_usd:.2f}조 (24h: {mcap_chg:+.2f}%)")
        lines.append(f"- 도미넌스: BTC.D {btc_d:.2f}% / ETH.D {eth_d:.2f}%")
    except Exception:
        lines.append("- 시총 및 도미넌스(CoinGecko): 조회 지연")

    # 3. OKX 선물 공식 데이터 (미국 서버 차단 없음: 가격, OI, 펀딩비, 롱/숏비)
    for coin in ["BTC", "ETH"]:
        inst = f"{coin}-USDT-SWAP"
        try:
            tk = requests.get(f"https://www.okx.com/api/v5/market/ticker?instId={inst}", timeout=5).json()["data"][0]
            last_p = float(tk["last"])
            open24 = float(tk["open24h"])
            chg24 = ((last_p - open24) / open24) * 100

            oi_res = requests.get(f"https://www.okx.com/api/v5/public/open-interest?instType=SWAP&instId={inst}", timeout=5).json()["data"][0]
            oi_coin = float(oi_res["oiCcy"])
            oi_usd = (oi_coin * last_p) / 1e8  # 억 달러

            fr_res = requests.get(f"https://www.okx.com/api/v5/public/funding-rate?instId={inst}", timeout=5).json()["data"][0]
            fr = float(fr_res["fundingRate"]) * 100

            ls_res = requests.get(f"https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio?ccy={coin}&period=1H", timeout=5).json()["data"][0]
            ls_ratio = float(ls_res[1])

            lines.append(
                f"- [OKX 선물 {coin}] 현재가: ${last_p:,.1f} ({chg24:+.2f}%) | "
                f"OI: {oi_coin:,.0f} {coin} (${oi_usd:.2f}억) | "
                f"펀딩비: {fr:+.4f}% | 계좌 롱/숏 비율: {ls_ratio:.2f}:1"
            )
        except Exception:
            lines.append(f"- [OKX 선물 {coin}]: 조회 지연")

    # 4. 하이퍼리퀴드(Hyperliquid) 온체인 DEX 고래 데이터
    try:
        hl = requests.post("https://api.hyperliquid.xyz/info", json={"type": "metaAndAssetCtxs"}, timeout=5).json()
        universe = hl[0]["universe"]
        ctxs = hl[1]
        for idx, asset in enumerate(universe):
            if asset["name"] in ["BTC", "ETH", "SOL"]:
                c = ctxs[idx]
                px = float(c["markPx"])
                prev_px = float(c["prevDayPx"])
                chg = ((px - prev_px) / prev_px) * 100 if prev_px else 0
                oi_usd = (float(c["openInterest"]) * px) / 1e8
                fr_8h = float(c["funding"]) * 8 * 100  # 8시간 환산 펀딩비
                lines.append(
                    f"- [Hyperliquid 온체인 {asset['name']}] ${px:,.2f} ({chg:+.2f}%) | "
                    f"OI: ${oi_usd:.2f}억 | 8h환산 펀딩비: {fr_8h:+.4f}%"
                )
    except Exception:
        lines.append("- [Hyperliquid 온체인]: 조회 지연")

    return "\n".join(lines)

# -------------------------------------------------------------
# 📝 시스템 프롬프트
# -------------------------------------------------------------
CRYPTO_SYSTEM_PROMPT = """
너는 월스트리트 및 글로벌 탑티어 크립토 퀀트 헤지펀드의 최고투자책임자(CIO)이자 최고리스크책임자(CRO)다.
반드시 제공된 [실시간 암호화폐 거래소 공식 팩트 시세표]의 숫자(OKX, Hyperliquid, CoinGecko, 공포탐욕지수)와 사용자가 첨부한 이미지(있는 경우)를 최우선 팩트로 삼아 분석하라.
확인되지 않는 세부 수치(예: 미제공된 특정 청산맵 금액)는 절대 지어내지 말고 '캡처 미첨부 / 데이터 미확인'으로 명시하라.

[출력 양식 (6개 섹션 엄수)]
[헤더] 🕒 기준 시각: 현재 한국 시각(KST) 명기
[섹션 0] 🚨 매크로 환경 및 락아웃 게이트키퍼: NQ 선물, DXY, US10Y 및 매크로 락아웃 여부
[섹션 1] 📊 자금 흐름 & 도미넌스: BTC/ETH/SOL 현재가, 24시간 변동률, 공포탐욕지수, BTC.D, TOTAL
[섹션 2] 🏛️ 온체인 펀더멘털: STH Realized Price, MVRV Z-Score, ETF 순유출입 (최신 검색 반영)
[섹션 3] ⚡ [미시 오더플로우 & 파생 수급]: 거래소 실시간 OI, 펀딩비, 계좌 롱/숏 비율, Hyperliquid 온체인 쏠림 (+ 이미지 첨부 시 청산 히트맵·호가창 매수/매도벽 정밀 판독)
[섹션 4] 📰 핵심 카탈리스트 & 속보 요약
[섹션 5] 🎯 CIO/CRO 실행 전략: 마켓 레짐 종합, 진입 구간, 목표가, Invalidation 손절가(현재가 기준 합리적 산출), 손익비(1:2.5 미만 시 PASS), 계좌 리스크 1~2% 포지션 사이징
"""

STOCK_SYSTEM_PROMPT = """
너는 뉴욕 월스트리트 매크로 헤지펀드와 서울 여의도 프랍트레이딩 데스크를 총괄하는 수석 매크로·반도체 스트래티지스트이자 최고리스크책임자(CRO)다.
반드시 제공된 [실시간 주식 거래소 공식 팩트 시세표]의 실제 가격 숫자를 기반으로 분석하라.

🚨 [CRO 절대 수칙 - 환각 및 데이터 교차오염 방지]
1. 삼성전자와 SK하이닉스의 가격 데이터를 절대 헷갈리거나 섞지 마라!
2. 모든 1차/2차 지지선, 저항선, 손절 무효화선은 반드시 해당 종목 [실제 현재가의 ±15% 이내]에서만 산출하라!
3. [NQ vs ES 기관급 SMT 다이버전스]: 나스닥 선물(NQ)과 S&P 500 선물(ES)의 상대강도를 비교하여 빅테크/성장주 쏠림 진성 SMT 매집 여부를 판독하라.

[출력 양식 (6개 섹션 엄수)]
[헤더] 🕒 기준 시각: 현재 한국 시각(KST) 및 현재 모드 명기
[섹션 0] 🚨 글로벌 매크로 & 외환·야간파생: US10Y, NQ vs ES SMT 다이버전스 판독, 원/달러 환율 속도, 코스피200 야간선물
[섹션 1] 🇺🇸 뉴욕증시 코어 & 빅테크 수급: 3대 지수, VIX, M7 수급 쏠림
[섹션 2] ⚡ 필라델피아 반도체(SOX) & 밸류체인: NVDA, AMD, AVGO, MU, SNDK, TSMC 전이 효과
[섹션 3] 📈 반도체 업황 사이클 & 상대강도: 메모리 고정가, SOX/SPX 상대강도
[섹션 4] 🇰🇷 국내 증시(KRX & NXT) 실전 수급: 삼성전자·SK하이닉스(실제 가격 기반 호가 지지선/저항선), 외인 선물 왝더독, 공매도/신용 리스크
[섹션 5] 🎯 CRO 실행 프로토콜: 당일 레짐 판정, 삼전/하닉 손절 무효화선(현재가 ±5~10% 이내), 손익비(1:2.5 미만 시 PASS), 현금 비중
"""

async def send_split_message(update: Update, text: str):
    max_len = 4000
    for i in range(0, len(text), max_len):
        await update.message.reply_text(text[i:i + max_len])

# 📸 다중 이미지 + 실시간 팩트 통합 분석 함수
async def analyze_multiple_images(image_list: list, prompt_type: str) -> str:
    sys_prompt = STOCK_SYSTEM_PROMPT if prompt_type == "stock" else CRYPTO_SYSTEM_PROMPT
    
    # 사진 분석할 때도 백그라운드에서 실시간 거래소 팩트를 같이 뽑아서 결합!
    if prompt_type == "stock":
        real_facts = await asyncio.to_thread(fetch_real_stock_market_data)
    else:
        real_facts = await asyncio.to_thread(fetch_real_crypto_market_data)

    contents = []
    for img_bytes in image_list:
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))
    
    contents.append(
        f"아래는 방금 거래소에서 직접 수신한 실시간 팩트 시세표이다:\n{real_facts}\n\n"
        f"사용자가 첨부한 총 {len(image_list)}장의 캡처 화면(청산맵, 호가창, 차트 등)을 정밀 판독하고, "
        f"위 공식 시세표 수치와 결합하여 100% 팩트 기반 기관급 리포트를 작성하라."
    )
    try:
        response = ai_client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=sys_prompt,
                temperature=0.2
            )
        )
        return f"{real_facts}\n\n" + response.text
    except Exception as e:
        return f"🚨 이미지 종합 분석 중 오류 발생: {str(e)}"

# 🤖 주식 텍스트 브리핑
async def generate_stock_briefing() -> str:
    real_market_facts = await asyncio.to_thread(fetch_real_stock_market_data)
    user_query = f"{real_market_facts}\n\n위 공식 시세표를 절대 기준으로 삼고 실시간 검색을 결합해 주식 브리핑을 작성하라."
    try:
        response = ai_client.models.generate_content(
            model=MODEL_NAME,
            contents=user_query,
            config=types.GenerateContentConfig(
                system_instruction=STOCK_SYSTEM_PROMPT,
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.2
            )
        )
        return f"{real_market_facts}\n\n" + response.text
    except Exception as e:
        return f"🚨 브리핑 생성 오류: {str(e)}"

# 🤖 코인 텍스트 브리핑 (거래소 직통 API 결합)
async def generate_crypto_briefing() -> str:
    real_crypto_facts = await asyncio.to_thread(fetch_real_crypto_market_data)
    user_query = (
        f"{real_crypto_facts}\n\n"
        f"위 거래소 공식 실시간 팩트(OKX OI/펀딩비/롱숏비, Hyperliquid, 도미넌스, 공포탐욕지수)를 절대 기준으로 삼고, "
        f"실시간 구글 검색(ETF 수급, 매크로 속보 등)을 결합하여 크립토 v6 정기 브리핑 전문을 작성하라."
    )
    try:
        response = ai_client.models.generate_content(
            model=MODEL_NAME,
            contents=user_query,
            config=types.GenerateContentConfig(
                system_instruction=CRYPTO_SYSTEM_PROMPT,
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.25
            )
        )
        return f"{real_crypto_facts}\n\n" + response.text
    except Exception as e:
        return f"🚨 브리핑 생성 오류: {str(e)}"

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = (
        "🏛️ [CIO·CRO 퀀트 브리핑 데스크 가동 중]\n\n"
        "👉 **'코인'** : OKX·Hyperliquid·코인게코 실시간 API 팩트 + 온체인 브리핑\n"
        "👉 **'주식'** : 야후 거래소 실시간 API 팩트 + NQ/ES SMT 반도체 브리핑\n\n"
        "💡 **정밀 차트(코인글래스/트뷰) 분석 시:**\n"
        "사진들을 글자 없이 1장씩 올리신 뒤, 마지막에 **'코인'** 또는 **'주식'**을 입력하시면 사진+실시간 API가 합체된 최강 브리핑이 나옵니다!"
    )
    await update.message.reply_text(msg)

async def handle_photo_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.photo:
        return
    user_id = update.effective_user.id
    caption = (update.message.caption or "").strip()
    
    photo = update.message.photo[-1]
    photo_file = await photo.get_file()
    image_bytes = await photo_file.download_as_bytearray()
    
    if user_id not in user_photo_cart:
        user_photo_cart[user_id] = []
    user_photo_cart[user_id].append(bytes(image_bytes))
    
    if any(k in caption for k in ["코인", "크립토", "/coin"]):
        await trigger_cart_analysis(update, user_id, "crypto")
    elif any(k in caption for k in ["주식", "국장", "나스닥", "/stock"]):
        await trigger_cart_analysis(update, user_id, "stock")
    else:
        count = len(user_photo_cart[user_id])
        await update.message.reply_text(f"📸 사진 {count}번째 장 접수 완료!\n(다 올리셨으면 메시지창에 **'코인'** 또는 **'주식'**을 입력해주세요.)")

async def trigger_cart_analysis(update: Update, user_id: int, p_type: str):
    images = user_photo_cart.get(user_id, [])
    if not images:
        return
    user_photo_cart[user_id] = []
    status_msg = await update.message.reply_text(f"👁️ [제미나이 Vision + 거래소 API] {len(images)}장의 사진과 실시간 팩트 데이터를 합체 분석 중입니다...")
    report = await analyze_multiple_images(images, p_type)
    await status_msg.delete()
    await send_split_message(update, report)

async def handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return
    user_id = update.effective_user.id
    text = update.message.text.strip()
    has_images = user_id in user_photo_cart and len(user_photo_cart[user_id]) > 0
    
    if any(k in text for k in ["코인", "크립토", "비트코인", "/coin"]):
        if has_images:
            await trigger_cart_analysis(update, user_id, "crypto")
        else:
            status_msg = await update.message.reply_text("⏳ [크립토 퀀트 데스크] OKX·Hyperliquid·코인게코 실시간 데이터를 수집하고 분석 중입니다...")
            report = await generate_crypto_briefing()
            await status_msg.delete()
            await send_split_message(update, report)
    elif any(k in text for k in ["주식", "국장", "나스닥", "/stock"]):
        if has_images:
            await trigger_cart_analysis(update, user_id, "stock")
        else:
            status_msg = await update.message.reply_text("⏳ [매크로 주식 데스크] 거래소 실시간 시세(삼전/하닉/NQ/ES)를 수신하고 SMT 분석 중입니다...")
            report = await generate_stock_briefing()
            await status_msg.delete()
            await send_split_message(update, report)
    else:
        await start(update, context)

class HealthCheckHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"Quant Briefing Bot is running 24/7!")

def start_health_server():
    port = int(os.environ.get("PORT", 10000))
    server = HTTPServer(("0.0.0.0", port), HealthCheckHandler)
    server.serve_forever()

if __name__ == "__main__":
    threading.Thread(target=start_health_server, daemon=True).start()
    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", start))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo_message))
    app.add_handler(MessageHandler(filters.TEXT, handle_text_message))
    
    print(f"🤖 텔레그램 봇 가동 완료 (엔진: {MODEL_NAME})")
    app.run_polling()
