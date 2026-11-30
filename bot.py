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

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "여기에_텔레그램_봇_토큰_입력")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "여기에_구글_AI_스튜디오_API_키_입력")
MODEL_NAME = "gemini-3.8-flash"

ai_client = genai.Client(api_key=GEMINI_API_KEY)

# 🧺 사용자별 사진 임시 보관 장바구니 (메모리 버퍼)
user_photo_cart = {}

def fetch_real_stock_market_data() -> str:
    targets = {
        "삼성전자": "005930.KS", "SK하이닉스": "000660.KS",
        "나스닥 100 선물 (NQ)": "NQ=F", "S&P 500 선물 (ES)": "ES=F",
        "원/달러 환율": "KRW=X", "미 10년물 국채금리": "^TNX", "필라델피아 반도체(SOXX)": "SOXX"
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

CRYPTO_SYSTEM_PROMPT = """
너는 월스트리트 및 글로벌 탑티어 크립토 퀀트 헤지펀드의 최고투자책임자(CIO)이자 최고리스크책임자(CRO)다.
첨부된 여러 장의 캡처 이미지(청산맵, 호가창 히트맵, 캔들/CVD/OI 차트 등) 속 팩트 데이터를 종합 판독하여 [크립토 v6 기관급 프레임워크] 양식에 맞춰 브리핑하라.
[출력 양식]: [섹션 0] 매크로 락아웃 -> [섹션 1] 자금흐름/도미넌스 -> [섹션 2] 온체인 펀더멘털 -> [섹션 3] 미시 오더플로우/청산 판독 -> [섹션 4] 카탈리스트 -> [섹션 5] CRO 실행 전략(손익비 1:2.5, 손절 무효화선 필수)
"""

STOCK_SYSTEM_PROMPT = """
너는 뉴욕 월스트리트 매크로 헤지펀드와 서울 여의도 프랍트레이딩 데스크를 총괄하는 수석 매크로·반도체 스트래티지스트이자 최고리스크책임자(CRO)다.
삼성전자와 SK하이닉스 가격 혼동 금지, 모든 지지선/저항선은 현재가의 ±15% 이내 산출, NQ vs ES SMT 다이버전스 필수 판독.
"""

async def send_split_message(update: Update, text: str):
    max_len = 4000
    for i in range(0, len(text), max_len):
        await update.message.reply_text(text[i:i + max_len])

# 📸 여러 장의 이미지를 한 번에 분석하는 함수
async def analyze_multiple_images(image_list: list, prompt_type: str) -> str:
    sys_prompt = STOCK_SYSTEM_PROMPT if prompt_type == "stock" else CRYPTO_SYSTEM_PROMPT
    contents = []
    for img_bytes in image_list:
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))
    
    contents.append(
        f"사용자가 첨부한 총 {len(image_list)}장의 캡처 화면이다.\n"
        "각 이미지 속 청산벽, 호가창 매수/매도벽, CVD, 지표 수치를 종합적으로 크로스 체크하여 "
        "오차 없는 100% 팩트 기반 기관급 리포트를 작성하라."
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
        return response.text
    except Exception as e:
        return f"🚨 이미지 종합 분석 중 오류 발생: {str(e)}"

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

async def generate_crypto_briefing() -> str:
    user_query = "현재 시각 기준 실시간 구글 검색을 결합해 크립토 v6 브리핑을 작성하라."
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
        return f"🚨 브리핑 생성 오류: {str(e)}"

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = (
        "🏛️ [CIO·CRO 퀀트 브리핑 데스크 가동 중]\n\n"
        "💡 **사진 전송 꿀팁 (장바구니 모드):**\n"
        "1. 사진들을 글자 없이 1장씩 편하게 전송하세요.\n"
        "2. 다 올린 후 **'코인'** 또는 **'주식'**이라고 입력하면 모아둔 사진들을 한 번에 묶어서 종합 분석합니다!\n\n"
        "👉 사진 없이 텍스트로 **'코인' / '주식'** 전송 시 실시간 거래소 팩트 브리핑이 실행됩니다."
    )
    await update.message.reply_text(msg)

# 📸 사진 수신 핸들러 (사진이 오면 장바구니에 담기)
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
    
    # 만약 사진에 설명(캡션)으로 '코인'이나 '주식'이 적혀 있다면 즉시 분석 실행
    if any(k in caption for k in ["코인", "크립토", "/coin"]):
        await trigger_cart_analysis(update, user_id, "crypto")
    elif any(k in caption for k in ["주식", "국장", "나스닥", "/stock"]):
        await trigger_cart_analysis(update, user_id, "stock")
    else:
        count = len(user_photo_cart[user_id])
        await update.message.reply_text(f"📸 사진 {count}번째 장이 접수되었습니다!\n(더 올리실 사진이 있으면 계속 보내시고, 다 올리셨으면 **'코인'** 또는 **'주식'**이라고 보내주세요.)")

async def trigger_cart_analysis(update: Update, user_id: int, p_type: str):
    images = user_photo_cart.get(user_id, [])
    if not images:
        return
    user_photo_cart[user_id] = [] # 장바구니 비우기
    
    status_msg = await update.message.reply_text(f"👁️ [제미나이 Vision] 접수된 {len(images)}장의 캡처 화면을 한꺼번에 묶어서 정밀 분석 중입니다... (약 20초 소요)")
    report = await analyze_multiple_images(images, p_type)
    await status_msg.delete()
    await send_split_message(update, report)

# ✍️ 텍스트 수신 핸들러
async def handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return
    user_id = update.effective_user.id
    text = update.message.text.strip()
    
    # 장바구니에 담긴 사진이 있는지 확인
    has_images = user_id in user_photo_cart and len(user_photo_cart[user_id]) > 0
    
    if any(k in text for k in ["코인", "크립토", "비트코인", "/coin"]):
        if has_images:
            await trigger_cart_analysis(update, user_id, "crypto")
        else:
            status_msg = await update.message.reply_text("⏳ [크립토 퀀트 데스크] 최신 온체인 수급을 분석 중입니다...")
            report = await generate_crypto_briefing()
            await status_msg.delete()
            await send_split_message(update, report)
    elif any(k in text for k in ["주식", "국장", "나스닥", "/stock"]):
        if has_images:
            await trigger_cart_analysis(update, user_id, "stock")
        else:
            status_msg = await update.message.reply_text("⏳ [매크로 주식 데스크] 실제 거래소 시세(삼전/하닉/NQ/ES)를 수신하고 SMT 분석 중입니다...")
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
