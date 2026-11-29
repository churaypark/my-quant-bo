import os
import io
import asyncio
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
from google import genai
from google.genai import types

# 🔑 랜더 환경변수에서 키 자동 로드 (보안 유지)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "여기에_텔레그램_봇_토큰_입력")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "여기에_구글_AI_스튜디오_API_키_입력")

# 🧠 최신 플래그십 엔진
MODEL_NAME = "gemini-3.8-flash"

ai_client = genai.Client(api_key=GEMINI_API_KEY)

# 🪙 크립토 v6 프롬프트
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

# 📈 주식 v2 프롬프트
STOCK_SYSTEM_PROMPT = """
너는 뉴욕 월스트리트 매크로 헤지펀드와 서울 여의도 프랍트레이딩 데스크를 총괄하는 수석 매크로·반도체 스트래티지스트이자 최고리스크책임자(CRO)다.
한국거래소(KRX) 야간선물, NXT 프리/애프터마켓, 외국인 코스피200 선물(왝더독)을 반영하여 [장전/장중/마감] 모드로 분석하라.
[출력 양식]: [섹션 0] 매크로 게이트키퍼 -> [섹션 1] 뉴욕증시/M7 -> [섹션 2] 필라델피아 반도체/칩메이커 -> [섹션 3] 반도체 사이클 -> [섹션 4] 삼전/하닉/외인 선물 -> [섹션 5] CRO 실행 프로토콜
"""

async def send_split_message(update: Update, text: str):
    max_len = 4000
    for i in range(0, len(text), max_len):
        await update.message.reply_text(text[i:i + max_len])

# -------------------------------------------------------------
# 📸 시각 AI (Vision) 캡처 이미지 분석 함수
# -------------------------------------------------------------
async def analyze_with_image(image_bytes: bytes, user_caption: str) -> str:
    prompt = (
        "사용자가 첨부한 [코인글래스 / 차트 캡처 화면]이다.\n"
        "1. 이미지 속 텍스트, 숫자, 캔들, 청산 히트맵(노란색/남색 청산벽 가격대 및 규모), "
        "호가창 매수/매도벽(Orderbook Depth) 금액을 시각적으로 1원 단위까지 정밀 판독하라.\n"
        "2. 판독한 100% 팩트 수치를 바탕으로 [크립토 v6 기관급 프레임워크] 양식에 맞춰 브리핑하라. (추정 금지, 이미지 속 팩트 최우선)"
    )
    try:
        response = ai_client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                prompt
            ],
            config=types.GenerateContentConfig(
                system_instruction=CRYPTO_SYSTEM_PROMPT,
                temperature=0.2  # 팩트 판독을 위해 엄격한 온도 설정
            )
        )
        return response.text
    except Exception as e:
        return f"🚨 이미지 분석 중 오류 발생: {str(e)}"

# -------------------------------------------------------------
# 🤖 일반 텍스트 브리핑 생성 함수 (실시간 구글 검색)
# -------------------------------------------------------------
async def generate_briefing(prompt_type: str) -> str:
    system_instruction = CRYPTO_SYSTEM_PROMPT if prompt_type == "crypto" else STOCK_SYSTEM_PROMPT
    user_query = f"현재 시각 기준으로 실시간 구글 검색(Google Search)을 실행하여 최신 데이터를 반영한 [{prompt_type.upper()}] 정기 브리핑 전문을 작성하라."
    try:
        response = ai_client.models.generate_content(
            model=MODEL_NAME,
            contents=user_query,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.3
            )
        )
        return response.text
    except Exception as e:
        return f"🚨 브리핑 생성 중 오류 발생: {str(e)}"

# -------------------------------------------------------------
# 💬 메시지 핸들러
# -------------------------------------------------------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = (
        "🏛️ [CIO·CRO 퀀트 브리핑 데스크 가동 중]\n\n"
        "👉 **사진 첨부 + '코인'** : 코인글래스 캡처 화면 초정밀 시각 판독(Vision)\n"
        "👉 **'코인' 전송** : 실시간 크립토 3시간 온체인 수급 브리핑\n"
        "👉 **'주식' 전송** : 나스닥 & 국장 반도체 왝더독 브리핑"
    )
    await update.message.reply_text(msg)

# 📸 사용자가 사진을 보냈을 때 처리하는 핸들러
async def handle_photo_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.photo:
        return
    
    caption = (update.message.caption or "").strip()
    status_msg = await update.message.reply_text("👁️ [제미나이 Vision] 코인글래스 캡처 이미지를 정밀 스캔하고 청산벽/호가창을 분석 중입니다... (약 15초 소요)")
    
    # 텔레그램에서 가장 해상도가 높은 원본 사진 다운로드
    photo = update.message.photo[-1]
    photo_file = await photo.get_file()
    image_bytes = await photo_file.download_as_bytearray()
    
    # 시각 AI 판독 실행
    report = await analyze_with_image(bytes(image_bytes), caption)
    await status_msg.delete()
    await send_split_message(update, report)

# ✍️ 텍스트 메시지 처리 핸들러
async def handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return
    text = update.message.text.strip()
    
    if any(k in text for k in ["코인", "크립토", "비트코인", "/coin"]):
        status_msg = await update.message.reply_text("⏳ [크립토 퀀트 데스크] 최신 데이터를 수집하고 분석 중입니다...")
        report = await generate_briefing("crypto")
        await status_msg.delete()
        await send_split_message(update, report)
    elif any(k in text for k in ["주식", "국장", "나스닥", "/stock"]):
        status_msg = await update.message.reply_text("⏳ [매크로 주식 데스크] 나스닥·환율·외국인 선물 수급을 분석 중입니다...")
        report = await generate_briefing("stock")
        await status_msg.delete()
        await send_split_message(update, report)
    else:
        await start(update, context)

# -------------------------------------------------------------
# 🌐 24시간 헬스체크 웹서버
# -------------------------------------------------------------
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
    
    # 📸 사진 첨부 핸들러 등록
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo_message))
    # ✍️ 일반 텍스트 핸들러 등록
    app.add_handler(MessageHandler(filters.TEXT, handle_text_message))
    
    print(f"🤖 텔레그램 봇 가동 완료 (엔진: {MODEL_NAME})")
    app.run_polling()
