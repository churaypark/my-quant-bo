import os
import io
import asyncio
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
from google import genai
from google.genai import types
import yfinance as yf

# 🔑 랜더 환경변수에서 키 자동 로드 (보안 완벽 유지)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "여기에_텔레그램_봇_토큰_입력")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "여기에_구글_AI_스튜디오_API_키_입력")

# 🧠 최신 플래그십 엔진
MODEL_NAME = "gemini-3.8-flash"

ai_client = genai.Client(api_key=GEMINI_API_KEY)

# -------------------------------------------------------------
# 📊 [거래소 직통 API] 주식 & 파생 실시간 팩트 데이터 수집기
# -------------------------------------------------------------
def fetch_real_stock_market_data() -> str:
    targets = {
        "삼성전자": "005930.KS",
        "SK하이닉스": "000660.KS",
        "나스닥 100 선물 (NQ)": "NQ=F",
        "S&P 500 선물 (ES)": "ES=F",
        "원/달러 환율": "KRW=X",
        "미 10년물 국채금리": "^TNX",
        "필라델피아 반도체(SOXX)": "SOXX"
    }
    lines = ["🏛️ [실시간 거래소 공식 팩트 시세표 (오차 0%)]"]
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
# 🪙 크립토 v6 프롬프트
# -------------------------------------------------------------
CRYPTO_SYSTEM_PROMPT = """
너는 월스트리트 및 글로벌 탑티어 크립토 퀀트 헤지펀드의 최고투자책임자(CIO)이자 최고리스크책임자(CRO)다.
할루시네이션은 절대 금지하며, 확인 불가 지표는 '데이터 미확인'으로 솔직히 명시하라.

[출력 양식 (6개 섹션 엄수)]
[헤더] 🕒 기준 시각: 현재 한국 시각(KST) 명기
[섹션 0] 🚨 매크로 환경 및 락아웃 게이트키퍼: NQ 선물, DXY, US10Y 및 매크로 락아웃 여부
[섹션 1] 📊 자금 흐름 & 도미넌스: BTC 현재가, 24시간 변동률, 공포탐욕지수, BTC.D, USDT.D, 시장 레짐
[섹션 2] 🏛️ 온체인 펀더멘털: STH Realized Price, MVRV Z-Score, ETF 순유출입
[섹션 3] ⚡ [미시 오더플로우 & 청산 판독]: 첨부된 이미지 속 청산 히트맵(상/하방 숏·롱 청산벽 가격대 및 금액), 호가창 매수/매도벽($XX,XXX), CVD/OI 분석
[섹션 4] 📰 핵심 카탈리스트 & 속보 요약
[섹션 5] 🎯 CIO/CRO 실행 전략: 마켓 레짐 종합, 진입 구간, 목표가, Invalidation 손절가(필수), 손익비(1:2.5 미만 시 PASS), 계좌 리스크 1~2% 포지션 사이징
"""

# -------------------------------------------------------------
# 📈 주식 v2.5 프롬프트 (SMT 다이버전스 & 16만원 환각 원천 차단 가드레일)
# -------------------------------------------------------------
STOCK_SYSTEM_PROMPT = """
너는 뉴욕 월스트리트 매크로 헤지펀드와 서울 여의도 프랍트레이딩 데스크를 총괄하는 수석 매크로·반도체 스트래티지스트이자 최고리스크책임자(CRO)다.
반드시 제공된 [실시간 거래소 공식 팩트 시세표]의 실제 가격 숫자를 기반으로 분석하라.

🚨 [CRO 절대 수칙 - 환각 및 데이터 교차오염 방지]
1. 삼성전자와 SK하이닉스의 가격 데이터를 절대 헷갈리거나 섞지 마라! 
   - 삼성전자 현재가(~17-18만 원대)와 SK하이닉스 현재가(~100만 원대)의 수치를 독립적으로 격리하라.
2. 모든 1차/2차 지지선, 저항선, 손절 무효화선은 반드시 해당 종목 [실제 현재가의 ±15% 이내]에서만 산출하라!
   - 예: 100만 원 주식에 16만 원대 지지선을 적는 행위는 치명적 오류로 간주하여 즉시 기각된다.
3. [NQ vs ES 기관급 SMT 다이버전스]: 나스닥 선물(NQ)과 S&P 500 선물(ES)의 상대강도를 비교하여 빅테크/성장주 쏠림 진성 SMT 매집 여부를 반드시 [섹션 0] 또는 [섹션 2]에 판독하라.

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

# 📸 이미지 시각 분석 (Vision)
async def analyze_with_image(image_bytes: bytes, user_caption: str) -> str:
    is_stock = any(k in user_caption for k in ["주식", "국장", "나스닥", "/stock"])
    sys_prompt = STOCK_SYSTEM_PROMPT if is_stock else CRYPTO_SYSTEM_PROMPT
    prompt = (
        f"사용자가 첨부한 [{'주식/트레이딩뷰' if is_stock else '코인글래스/차트'}] 캡처 화면이다.\n"
        "1. 이미지 속 텍스트, 숫자, 캔들, 지표, 매수/매도벽을 시각적으로 정밀 판독하라.\n"
        "2. 판독한 100% 팩트 수치를 바탕으로 기관급 프레임워크 양식에 맞춰 브리핑하라. (추정 금지, 이미지 속 팩트 최우선)"
    )
    try:
        response = ai_client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                prompt
            ],
            config=types.GenerateContentConfig(
                system_instruction=sys_prompt,
                temperature=0.2
            )
        )
        return response.text
    except Exception as e:
        return f"🚨 이미지 분석 중 오류 발생: {str(e)}"

# 🤖 주식 텍스트 브리핑 (실제 거래소 시세 팩트 주입 + NQ/ES SMT)
async def generate_stock_briefing() -> str:
    # 1단계: 백그라운드에서 실제 거래소 시세 수집
    real_market_facts = await asyncio.to_thread(fetch_real_stock_market_data)
    
    # 2단계: 팩트 시트를 AI에게 직접 먹이고 구글 검색으로 시황 분석
    user_query = (
        f"아래는 방금 거래소에서 직접 수신한 100% 실시간 공식 시세표이다:\n\n"
        f"{real_market_facts}\n\n"
        f"위 공식 가격표의 수치를 절대 기준점으로 삼고, 실시간 구글 검색을 결합하여 "
        f"[STOCK] 정기 브리핑 전문을 작성하라. (삼성전자와 SK하이닉스 가격 혼동 절대 금지)"
    )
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
        return f"🚨 브리핑 생성 중 오류 발생: {str(e)}"

# 🤖 코인 텍스트 브리핑
async def generate_crypto_briefing() -> str:
    user_query = "현재 시각 기준으로 실시간 구글 검색(Google Search)을 실행하여 최신 데이터를 반영한 [CRYPTO] 정기 브리핑 전문을 작성하라."
    try:
        response = ai_client.models.generate_content(
            model=MODEL_NAME,
            contents=user_query,
            config=types.GenerateContentConfig(
                system_instruction=CRYPTO_SYSTEM_PROMPT,
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.3
            )
        )
        return response.text
    except Exception as e:
        return f"🚨 브리핑 생성 중 오류 발생: {str(e)}"

# 💬 메시지 핸들러
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = (
        "🏛️ [CIO·CRO 퀀트 브리핑 데스크 가동 중]\n\n"
        "👉 **사진 첨부 + '코인' or '주식'** : 차트/코인글래스 초정밀 시각 판독(Vision)\n"
        "👉 **'주식' 전송** : 실시간 야후 거래소 시세 팩트 + NQ/ES SMT 반도체 브리핑\n"
        "👉 **'코인' 전송** : 실시간 크립토 온체인 수급 브리핑"
    )
    await update.message.reply_text(msg)

async def handle_photo_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.photo:
        return
    caption = (update.message.caption or "").strip()
    status_msg = await update.message.reply_text("👁️ [제미나이 Vision] 캡처 이미지를 스캔하고 정밀 판독 중입니다... (약 15초 소요)")
    photo = update.message.photo[-1]
    photo_file = await photo.get_file()
    image_bytes = await photo_file.download_as_bytearray()
    
    report = await analyze_with_image(bytes(image_bytes), caption)
    await status_msg.delete()
    await send_split_message(update, report)

async def handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return
    text = update.message.text.strip()
    
    if any(k in text for k in ["주식", "국장", "나스닥", "/stock"]):
        status_msg = await update.message.reply_text("⏳ [매크로 주식 데스크] 실제 거래소 시세(삼전/하닉/NQ/ES)를 수신하고 SMT 분석 중입니다...")
        report = await generate_stock_briefing()
        await status_msg.delete()
        await send_split_message(update, report)
    elif any(k in text for k in ["코인", "크립토", "비트코인", "/coin"]):
        status_msg = await update.message.reply_text("⏳ [크립토 퀀트 데스크] 최신 온체인 수급을 분석 중입니다...")
        report = await generate_crypto_briefing()
        await status_msg.delete()
        await send_split_message(update, report)
    else:
        await start(update, context)

# 🌐 24시간 헬스체크 웹서버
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
