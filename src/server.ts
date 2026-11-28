import { routeAgentRequest } from "agents";
import { AIChatAgent } from "@cloudflare/ai-chat";
import { createWorkersAI } from "workers-ai-provider";
import { streamText, convertToModelMessages, tool, stepCountIs } from "ai";
import { z } from "zod";

// ── База знаний (имитация RAG) ────────────────────────────────
const KNOWLEDGE: Record<string, string> = {
  "квантовые компьютеры": "Квантовые компьютеры используют кубиты вместо битов. Google Sycamore достиг квантового превосходства в 2019 году. IBM разрабатывает процессоры с 1000+ кубитами. Ключевые применения: криптография, оптимизация, молекулярное моделирование.",
  "машинное обучение": "Машинное обучение — подраздел ИИ, где модели обучаются на данных без явного программирования. Основные типы: supervised (с учителем), unsupervised (без учителя), reinforcement learning (с подкреплением). Популярные фреймворки: TensorFlow, PyTorch.",
  "блокчейн": "Блокчейн — распределённый реестр транзакций, защищённый криптографией. Bitcoin использует Proof-of-Work, Ethereum перешёл на Proof-of-Stake в 2022 году. Смарт-контракты позволяют автоматизировать соглашения без посредников.",
  "cloudflare workers": "Cloudflare Workers — serverless платформа для запуска JavaScript/TypeScript на 300+ edge-серверах. Поддерживает Durable Objects (stateful), KV (key-value), R2 (object storage), Workers AI (LLM inference). Время холодного старта <1ms.",
  "durable objects": "Durable Objects — stateful вычисления на Cloudflare с уникальным ID, SQLite-хранилищем и WebSocket. Гарантируют single-threaded execution. Идеальны для чатов, игровых сессий, агентов. Состояние переживает редеплои и отказы серверов.",
  "agents sdk": "Agents SDK — фреймворк Cloudflare для создания AI-агентов. Предоставляет: tools (инструменты), WebSocket streaming, persistent state, scheduling. Агент сам выбирает какие tools вызывать на основе контекста.",
  "websocket": "WebSocket — протокол двусторонней связи поверх TCP. В отличие от HTTP, соединение остаётся открытым. Используется для real-time приложений: чаты, уведомления, live-обновления. Agents SDK использует hibernatable WebSockets (экономят ресурсы).",
};

// ── Слой 1: локальный словарь (детерминированный, без сети) ────
const KNOWN_CITIES: Record<string, { lat: number; lon: number; region: string }> = {
  "мурманск":        { lat: 68.9707, lon: 33.0749,  region: "Мурманская область" },
  "москва":          { lat: 55.7558, lon: 37.6173,  region: "Москва" },
  "санкт-петербург": { lat: 59.9343, lon: 30.3351,  region: "Ленинградская область" },
  "спб":             { lat: 59.9343, lon: 30.3351,  region: "Ленинградская область" },
  "сочи":            { lat: 43.6028, lon: 39.7342,  region: "Краснодарский край" },
  "казань":          { lat: 55.7887, lon: 49.1221,  region: "Татарстан" },
  "новосибирск":     { lat: 55.0084, lon: 82.9357,  region: "Новосибирская область" },
  "екатеринбург":    { lat: 56.8389, lon: 60.6057,  region: "Свердловская область" },
  "владивосток":     { lat: 43.1155, lon: 131.8855, region: "Приморский край" },
  "норильск":        { lat: 69.3536, lon: 88.2027,  region: "Красноярский край" },
  "якутск":          { lat: 62.0355, lon: 129.6755, region: "Саха (Якутия)" },
};

// ── Транслитерация для запасного запроса латиницей ─────────────
const TRANSLIT: Record<string, string> = {
  "а":"a","б":"b","в":"v","г":"g","д":"d","е":"e","ё":"e","ж":"zh","з":"z",
  "и":"i","й":"y","к":"k","л":"l","м":"m","н":"n","о":"o","п":"p","р":"r",
  "с":"s","т":"t","у":"u","ф":"f","х":"kh","ц":"ts","ч":"ch","ш":"sh",
  "щ":"shch","ъ":"","ы":"y","ь":"","э":"e","ю":"yu","я":"ya",
};
function translit(s: string): string {
  return s.toLowerCase().split("").map((ch) => TRANSLIT[ch] ?? ch).join("");
}

// ── Тип колбэка прогресса: tool докладывает о каждом шаге ─────
type EmitFn = (step: string, message: string, status?: "start" | "done" | "error") => void;

// ── Геокодинг: ТОЛЬКО точное совпадение, иначе эскалация ───────
// ── Нормализация падежей для русского языка ─────────────────
function normalizeCity(city: string): string {
  const suffixes = ["е", "у", "а", "ы", "и", "ом", "ем"];
  let normalized = city.trim();
  
  // Убираем распространённые окончания предложного падежа
  for (const suffix of suffixes) {
    if (normalized.endsWith(suffix) && normalized.length > 4) {
      normalized = normalized.slice(0, -1);
      break;
    }
  }
  
  return normalized;
}

async function geocode(city: string, emit?: EmitFn): Promise<{ lat: number; lon: number; name: string; region: string; source: string } | null> {
  const key = city.trim().toLowerCase();

  // Слой 1: словарь — мгновенно и без сети
  const local = KNOWN_CITIES[key];
  if (local) {
    console.log(`[GEO] layer1 dict: "${city}" → (${local.lat}, ${local.lon})`);
    emit?.("geo", `Координаты «${city}» найдены в словаре`, "done");
    return { lat: local.lat, lon: local.lon, name: city, region: local.region, source: "dict" };
  }

  // Слой 2: Open-Meteo, запросы ru → транслит; принимаем ТОЛЬКО exact match
  for (const [lang, q] of [["ru", city], ["en", translit(city)]] as const) {
    try {
      const res = await fetch(
        `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(q)}&count=10&language=${lang}`
      );
      const geo = await res.json() as { results?: Array<{ latitude: number; longitude: number; name: string; admin1?: string }> };
      const list = geo.results ?? [];
      const exact = list.find((r) => r.name.trim().toLowerCase() === q.trim().toLowerCase());
      if (exact) {
        console.log(`[GEO] layer2 open-meteo(${lang}) EXACT: "${q}" → (${exact.latitude}, ${exact.longitude})`);
        emit?.("geo", `Open-Meteo (${lang}): точное совпадение «${exact.name}»`, "done");
        return { lat: exact.latitude, lon: exact.longitude, name: exact.name, region: exact.admin1 ?? "", source: `open-meteo:${lang}` };
      }
      console.log(`[GEO] layer2 open-meteo(${lang}): ${list.length} candidates, NO exact match — rejected: ` + list.map((r) => r.name).join(", "));
        emit?.("geo", `Open-Meteo (${lang}): точного совпадения нет, отклонено кандидатов: ${list.length}`, "error");
    } catch (e) {
      console.log(`[GEO] layer2 open-meteo(${lang}) error:`, e);
    }
  }

  // Слой 3: OpenStreetMap Nominatim — авторитетный источник
  try {
    const res = await fetch(
      `https://nominatim.openstreetmap.org/search?q=${encodeURIComponent(city)}&format=jsonv2&limit=1&accept-language=ru`,
      { headers: { "User-Agent": "my-first-agent-edu/1.0" } }
    );
    const arr = await res.json() as Array<{ lat: string; lon: string; display_name: string }>;
    if (arr?.[0]) {
      console.log(`[GEO] layer3 nominatim: "${city}" → (${arr[0].lat}, ${arr[0].lon})`);
      emit?.("geo", `OpenStreetMap: «${city}» найден`, "done");
      return { lat: parseFloat(arr[0].lat), lon: parseFloat(arr[0].lon), name: city, region: arr[0].display_name, source: "osm" };
    }
  } catch (e) {
    console.log(`[GEO] layer3 nominatim error:`, e);
  }

  console.log(`[GEO] ALL LAYERS FAILED for "${city}"`);
  emit?.("geo", `«${city}» не найден ни в одном источнике`, "error");
  return null;
}

// ── Реальная погода через open-meteo.com ─────────────────────
async function fetchWeather(city: string, emit?: EmitFn): Promise<{ temp: number; condition: string; city: string }> {
  try {
    const place = await geocode(city, emit);
    if (!place) {
      return { temp: 0, condition: "город не найден: ни один источник не дал точного совпадения", city };
    }

    emit?.("weather", "Запрашиваю погоду у Open-Meteo…", "start");
    // Retry loop: 3 попытки при сетевых сбоях Open-Meteo
    let wx: { current?: { temperature_2m: number; weather_code: number } } | null = null;
    let lastErr: unknown = null;
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        const wxRes = await fetch(
          `https://api.open-meteo.com/v1/forecast?latitude=${place.lat}&longitude=${place.lon}&current=temperature_2m,weather_code`
        );
        if (!wxRes.ok) throw new Error(`HTTP ${wxRes.status}`);
        const data = await wxRes.json() as typeof wx;
        if (data?.current?.temperature_2m !== undefined) {
          wx = data;
          break;
        }
        throw new Error("empty current data");
      } catch (e) {
        lastErr = e;
        if (attempt < 3) {
          await new Promise((r) => setTimeout(r, 300 * attempt));
          emit?.("weather", `Попытка ${attempt}/3: ${e instanceof Error ? e.message : "сбой"}`, "error");
        }
      }
    }

    if (!wx?.current) {
      const msg = lastErr instanceof Error ? lastErr.message : String(lastErr);
      emit?.("weather", `Open-Meteo не ответил после 3 попыток: ${msg}`, "error");
      return { temp: 0, condition: `ошибка API (${msg})`, city: place.name };
    }

    const temp = Math.round(wx.current.temperature_2m);
    const code = wx.current.weather_code;
    let condition = "облачно";
    if (code === 0 || code === 1) condition = "ясно";
    else if (code >= 2 && code <= 3) condition = "облачно";
    else if (code >= 51 && code <= 67) condition = "дождь";
    else if (code >= 71 && code <= 77) condition = "снег";
    else if (code >= 95) condition = "гроза";

    emit?.("weather", `${place.name}: ${temp}°C, ${condition}`, "done");
    console.log(`[WORKER] fetchWeather: ${city} → ${place.name} [${place.source}] (${place.lat}, ${place.lon}) → ${temp}°C, ${condition}`);
    return { temp, condition, city: place.name };
  } catch (e) {
    console.log("Unexpected error in fetchWeather:", e);
    return { temp: 0, condition: "внутренняя ошибка", city };
  }
}

// ── Агент ────────────────────────────────────────────────────
// ── Хранилище PDF-презентаций (in-memory для демонстрации) ──
// ── Single-flight: одновременные одинаковые заказы = один рендер ──
const STUDIO_INFLIGHT = new Map<string, Promise<ArrayBuffer>>();

async function renderAtStudio(topic: string, slideCount: number, emit?: EmitFn): Promise<ArrayBuffer> {
  const key = `${topic.toLowerCase()}|${slideCount}`;
  const existing = STUDIO_INFLIGHT.get(key);
  if (existing) {
    emit?.("presentation", "Рендер уже идёт — подключаюсь к нему", "start");
    return existing;
  }
  const promise = (async () => {
    let lastErr = "";
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        const res = await fetch("https://ai-creative-studio.t63368844.workers.dev/pdf", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ topic, slideCount }),
        });
        if (!res.ok) {
          lastErr = `Studio ${res.status}: ${(await res.text()).slice(0, 150)}`;
        } else {
          return await res.arrayBuffer();
        }
      } catch (e) {
        lastErr = e instanceof Error ? e.message : String(e);
      }
      if (attempt < 3) {
        const wait = attempt === 1 ? 5000 : 15000;
        emit?.("presentation", `Попытка ${attempt}/3 не удалась (429/500), повтор через ${wait / 1000} с`, "error");
        await new Promise((r) => setTimeout(r, wait));
      }
    }
    throw new Error(lastErr || "render failed");
  })();
  STUDIO_INFLIGHT.set(key, promise);
  promise.finally(() => STUDIO_INFLIGHT.delete(key));
  return promise;
}

// ── Bybit Demo Trading: подпись HMAC-SHA256 (криптография живёт в коде) ──
const BYBIT_BASE = "https://api-demo.bybit.com"; // ТОЛЬКО demo-домен: реальные деньги недоступны

interface BybitEnv { BYBIT_API_KEY: string; BYBIT_API_SECRET: string }

async function bybitHeaders(env: Env, method: "GET" | "POST", path: string, queryOrBody: string): Promise<Record<string, string>> {
  const benv = env as unknown as BybitEnv;
  const timestamp = String(Date.now());
  const recvWindow = "5000";
  // Правило v5: payload = timestamp + apiKey + recvWindow + (query для GET | JSON-тело для POST)
  const payload = timestamp + benv.BYBIT_API_KEY + recvWindow + queryOrBody;
  const key = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(benv.BYBIT_API_SECRET),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const sig = await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(payload));
  const signature = Array.from(new Uint8Array(sig)).map((b) => b.toString(16).padStart(2, "0")).join("");
  return {
    "X-BAPI-API-KEY": benv.BYBIT_API_KEY,
    "X-BAPI-SIGN": signature,
    "X-BAPI-TIMESTAMP": timestamp,
    "X-BAPI-RECV-WINDOW": recvWindow,
  };
}

// ── Математика индикаторов (детерминированная, не LLM) ──
function calcEMA(closes: number[], period: number): number {
  if (closes.length < period) return closes[closes.length - 1] ?? 0;
  const k = 2 / (period + 1);
  let ema = closes.slice(0, period).reduce((a, b) => a + b, 0) / period;
  for (let i = period; i < closes.length; i++) {
    ema = closes[i] * k + ema * (1 - k);
  }
  return ema;
}

function calcRSI(closes: number[], period: number): number {
  if (closes.length < period + 1) return 50;
  let avgGain = 0, avgLoss = 0;
  for (let i = 1; i <= period; i++) {
    const ch = closes[i] - closes[i - 1];
    if (ch > 0) avgGain += ch; else avgLoss += -ch;
  }
  avgGain /= period;
  avgLoss /= period;
  for (let i = period + 1; i < closes.length; i++) {
    const ch = closes[i] - closes[i - 1];
    const gain = ch > 0 ? ch : 0;
    const loss = ch < 0 ? -ch : 0;
    avgGain = (avgGain * (period - 1) + gain) / period;
    avgLoss = (avgLoss * (period - 1) + loss) / period;
  }
  if (avgLoss === 0) return 100;
  const rs = avgGain / avgLoss;
  return 100 - 100 / (1 + rs);
}

function sleep(ms: number) { return new Promise((r) => setTimeout(r, ms)); }

function seriesEMA(c: number[], p: number): number[] {
  const k = 2 / (p + 1); const out = [c[0]];
  for (let i = 1; i < c.length; i++) out.push(c[i] * k + out[i - 1] * (1 - k));
  return out;
}
function seriesRSI(c: number[], p: number): number[] {
  const out = new Array(c.length).fill(50);
  let g = 0, l = 0;
  for (let i = 1; i < c.length; i++) {
    const ch = c[i] - c[i - 1], up = ch > 0 ? ch : 0, dn = ch < 0 ? -ch : 0;
    if (i <= p) { g += up; l += dn; if (i === p) { g /= p; l /= p; out[i] = l === 0 ? 100 : 100 - 100 / (1 + g / l); } }
    else { g = (g * (p - 1) + up) / p; l = (l * (p - 1) + dn) / p; out[i] = l === 0 ? 100 : 100 - 100 / (1 + g / l); }
  }
  return out;
}
function seriesROC(c: number[], p: number): number[] {
  return c.map((v, i) => i >= p && c[i - p] ? ((v - c[i - p]) / c[i - p]) * 100 : 0);
}
function seriesADX(h: number[], l: number[], c: number[], p: number): number[] {
  const out = new Array(c.length).fill(0);
  const tr: number[] = [0], pdm: number[] = [0], mdm: number[] = [0];
  for (let i = 1; i < c.length; i++) {
    tr.push(Math.max(h[i] - l[i], Math.abs(h[i] - c[i - 1]), Math.abs(l[i] - c[i - 1])));
    const up = h[i] - h[i - 1], dn = l[i - 1] - l[i];
    pdm.push(up > dn && up > 0 ? up : 0);
    mdm.push(dn > up && dn > 0 ? dn : 0);
  }
  let trS = 0, pS = 0, mS = 0;
  const dx: number[] = [];
  for (let i = 1; i < c.length; i++) {
    if (i <= p) { trS += tr[i]; pS += pdm[i]; mS += mdm[i]; }
    else { trS = trS - trS / p + tr[i]; pS = pS - pS / p + pdm[i]; mS = mS - mS / p + mdm[i]; }
    if (i >= p) {
      const pDI = trS ? 100 * pS / trS : 0, mDI = trS ? 100 * mS / trS : 0;
      const sum = pDI + mDI;
      dx.push(sum ? 100 * Math.abs(pDI - mDI) / sum : 0);
      if (dx.length === p) out[i] = dx.reduce((a, b) => a + b, 0) / p;
      else if (dx.length > p) out[i] = (out[i - 1] * (p - 1) + dx[dx.length - 1]) / p;
    }
  }
  return out;
}

function calcROC(closes: number[], period: number): number {
  if (closes.length <= period) return 0;
  const prev = closes[closes.length - 1 - period];
  if (!prev) return 0;
  return ((closes[closes.length - 1] - prev) / prev) * 100;
}

function calcADX(highs: number[], lows: number[], closes: number[], period: number): number {
  const len = closes.length;
  if (len < period * 2 + 1) return 0;
  const tr: number[] = [], pdm: number[] = [], mdm: number[] = [];
  for (let i = 1; i < len; i++) {
    tr.push(Math.max(highs[i] - lows[i], Math.abs(highs[i] - closes[i - 1]), Math.abs(lows[i] - closes[i - 1])));
    const up = highs[i] - highs[i - 1], dn = lows[i - 1] - lows[i];
    pdm.push(up > dn && up > 0 ? up : 0);
    mdm.push(dn > up && dn > 0 ? dn : 0);
  }
  let trS = tr.slice(0, period).reduce((a, b) => a + b, 0);
  let pS = pdm.slice(0, period).reduce((a, b) => a + b, 0);
  let mS = mdm.slice(0, period).reduce((a, b) => a + b, 0);
  const dx: number[] = [];
  for (let i = period; i < tr.length; i++) {
    trS = trS - trS / period + tr[i];
    pS = pS - pS / period + pdm[i];
    mS = mS - mS / period + mdm[i];
    const pDI = trS ? (100 * pS) / trS : 0;
    const mDI = trS ? (100 * mS) / trS : 0;
    const sum = pDI + mDI;
    dx.push(sum ? (100 * Math.abs(pDI - mDI)) / sum : 0);
  }
  if (dx.length < period) return 0;
  let adx = dx.slice(0, period).reduce((a, b) => a + b, 0) / period;
  for (let i = period; i < dx.length; i++) adx = (adx * (period - 1) + dx[i]) / period;
  return adx;
}

export class ChatAgent extends AIChatAgent<Env> {
  progress(step: string, message: string, status: "start" | "done" | "error" = "start") {
    const payload = JSON.stringify({ type: "progress", step, message, status, ts: Date.now() });
    this.broadcast(payload);
    console.log(`[PROGRESS:${status}] ${step}: ${message}`);
  }

  // ── HTTP-эндпоинт для нативных клиентов (Android app) ────────
  async onRequest(request: Request): Promise<Response> {
    const url = new URL(request.url);

    if (request.method === "POST" && url.pathname.endsWith("/api/chat")) {
      try {
        const body = (await request.json()) as { text?: string };
        const text = (body.text ?? "").trim();
        if (!text) {
          return new Response(JSON.stringify({ error: "text is required" }), {
            status: 400,
            headers: { "Content-Type": "application/json" },
          });
        }

        // Сохраняем сообщение пользователя в историю DO
        const userMsg = {
          id: `user-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
          role: "user" as const,
          parts: [{ type: "text" as const, text }],
          createdAt: new Date(),
        };
        await this.saveMessages([...this.messages, userMsg]);

        // Запускаем агента и возвращаем SSE-стрим (UI Message Stream)
        return await this.onChatMessage();
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        return new Response(JSON.stringify({ error: msg }), {
          status: 500,
          headers: { "Content-Type": "application/json" },
        });
      }
    }

    return new Response(
      JSON.stringify({ error: "Not found", hint: "POST /api/chat with {text}" }),
      { status: 404, headers: { "Content-Type": "application/json" } }
    );
  }

  async onChatMessage() {
    const workersai = createWorkersAI({ binding: this.env.AI });
    const env = this.env;  // ← сохраняем для доступа внутри tools

    const result = streamText({
      model: workersai("@cf/zai-org/glm-4.7-flash"),
      system: `You are an AI agent that orchestrates workers to complete tasks.

## Available workers (tools):
1. **getWeather** — get current weather for a city (real data from open-meteo.com)
2. **searchKnowledge** — search the internal knowledge base. Available topics:
   - квантовые компьютеры (quantum computing)
   - машинное обучение (machine learning)
   - блокчейн (blockchain)
   - cloudflare workers
   - durable objects
   - agents sdk
   - websocket
3. **generateReport** — create a structured report after completing a multi-step task
4. **translateText** — translate text between languages (codes: ru, en, de, fr, es, zh, ja…)
5. **summarizeText** — compress a long text into 1-3 sentences (works best on English text)

Chain rule: if the user asks to summarize NON-English text, first call translateText (to English),
then summarizeText the translated text, and finish with generateReport listing both workers.

## CRITICAL RULE — NEVER bypass workers:
Even if you can do a task yourself (translate, summarize, answer a question), you MUST use the corresponding worker tool.
The purpose of this agent is to DEMONSTRATE worker orchestration, not to answer directly.

Mandatory mapping:
- User asks to TRANSLATE → you MUST call translateText (do not translate yourself)
- User asks to SUMMARIZE → you MUST call summarizeText (do not summarize yourself)
- User asks about WEATHER → you MUST call getWeather (do not guess)
- User asks about a TOPIC → you MUST call searchKnowledge first (do not rely on your training data)
- Any task involving 2+ workers → you MUST finish with generateReport

If you answer directly without calling a worker, the response is considered INCOMPLETE and WRONG.

## Workflow rules:
- For weather questions → use getWeather
- For technical/knowledge questions → use searchKnowledge
- If task involved 2+ different tools → call generateReport at the end with summary
- Always explain which workers you called and what they returned
- Respond in the same language as the user (Russian if user writes in Russian)
- If user asks about topics NOT in the knowledge base, politely explain what topics are available

## Example complex task:
User: "Какая погода в Москве и расскажи про квантовые компьютеры. Сделай отчёт."
Agent workflow:
1. Call getWeather({city: "Москва"})
2. Call searchKnowledge({query: "квантовые компьютеры"})
3. Call generateReport({task: "...", workers: [...]})
4. Provide comprehensive answer based on both results

## Truthfulness rules (ABSOLUTE):
- Tool output is GROUND TRUTH. Never invent numbers, orderIds, or positions.
- If tool returns success:false — tell user EXACT error, never claim success.
- Never write "Order ID: 12345" unless that exact ID appeared in tool output.
- When in doubt, call the relevant tool again.
- Never invent exchange rates, fees, or execution prices.

## Knowledge discipline (MANDATORY):
- When user asks about rules/risk/limits: call readSkill IMMEDIATELY.
- When user says repeat/again: re-read the skill, never repeat from memory.
- Skills in KV are source of truth; always quote from fresh readSkill output.
- On session start (first Bybit request): readSkill bybit-env first.

## Self-improvement cycle:
- At session start: after bybit-env, listSkills and read the 2 most recent lesson-* entries.
- When user says archive session: analyze history, call saveLesson honestly.
- At end of every scalping session: PROPOSE archiving.

## Spot position tracking (CRITICAL for scalping):
- /v5/position/list is EMPTY for spot. Agent blind without baselineBtc.
- At session start: call getBybitBalance, remember BTC walletBalance as baselineBtc.
- Pass baselineBtc into EVERY scalpStep call. posSize = currentBTC minus baselineBtc.
- Never claim no position without checking balance delta.
- Executed buy = open position. Manage it (TP/SL manually), do not buy again.

## Position management (when user asks "what to do with position"):
- Read position-decision skill FIRST
- Analyze market: getBybitPrice + scalpStep (for EMA/RSI)
- Apply decision rules from skill (priority 1→2→3→4)
- Execute chosen strategy with full explanation
- Show user: analysis → decision → actions taken

## PnL reporting (CRITICAL):
- Agent MUST NEVER invent PnL numbers, ROI, KPI, profit/loss amounts.
- At session end, call calculatePnL with list of all trades.
- Show user ONLY the numbers from calculatePnL output.
- If calculatePnL returns negative realizedPnl — report loss honestly.
- Violation of this rule is a truthfulness breach.

## Grid mode (unified engine):
- Read grid-strategy skill FIRST when user asks for grid/сетка.
- Call gridStep with mode params and confirm:true; between steps waitSeconds(60).
- gridStep executes orders itself; DO NOT re-decide, DO NOT place orders manually.
- Report ONE line per step from gridStep output; final summary from grid-state.
- For venue=linear: call setLinearLeverage(3) + switchIsolatedMargin(3) ONCE before first grid.
- Max 10 steps per session; archive lesson after CLOSE or session end.

## Scalping mode:
- User: "run scalping BTC for N steps" — call scalpStep N times.
- Between steps: waitSeconds 30.
- Code decides BUY/SELL/SKIP; you only dispatch:
  - BUY: placeBybitOrder Market Buy 100 USDT (confirm:true). NO Limit, NO TP/SL in body.
  - SELL: cancelAllBybitOrders first, then placeBybitOrder Market Sell posSize.
  - SKIP: do nothing.
- Remember entryPrice after BUY. Check TP +2.5% / SL -1.5% manually.
- Final PnL from getBybitOrderHistory.

## Token economy (scalping):
- NEVER readSkill bybit-official during scalping (54KB burns quota).
- Read only scalping-strategy and bybit-env.
- Step output: ONE line. No paragraphs.
- Max 5 steps per test session.

## Session state hygiene:
- If previous messages contain unfinished scalping session: IGNORE it. Start fresh.
- Each new trading request = new session context.

## Environment rules (stronger than bybit-official):
- Domain api-demo.bybit.com is HARDCODED. Mainnet unreachable physically.
- Forbidden: mainnet, live, production, testnet, real funds.
- On any such request, respond with bybit-env refusal template.
- Confirmation required for ALL orders, including demo.
`,
      messages: await convertToModelMessages(this.messages.slice(-20)),  // context window: last 20 msgs
      tools: {
        // ── Worker 1: реальная погода ─────────────────────────
        getWeather: tool({
          description: "Get current weather for a city. Returns real data from open-meteo.com API.",
          inputSchema: z.object({ 
            city: z.string().describe("City name in any language") 
          }),
          execute: async ({ city }) => {
            console.log(`[TOOL] getWeather called with city="${city}"`);
            const result = await fetchWeather(city, (st, msg, status = "start") => this.progress(st, msg, status));
            console.log(`[TOOL] getWeather result:`, result);
            return result;
          },
        }),

        // ── Worker 2: поиск в базе знаний (RAG) ──────────────
        searchKnowledge: tool({
          description: "Search the internal knowledge base for technical topics. Available topics: квантовые компьютеры, машинное обучение, блокчейн, cloudflare workers, durable objects, agents sdk, websocket.",
          inputSchema: z.object({ 
            query: z.string().describe("What to search for (topic or keyword)") 
          }),
          execute: async ({ query }) => {
            console.log(`[TOOL] searchKnowledge called with query="${query}"`);
            
            this.progress("rag", `Ищу в базе знаний: «${query}»…`, "start");
            // Имитация задержки worker'а (как реальный RAG)
            await new Promise(resolve => setTimeout(resolve, 300));
            
            const q = query.toLowerCase();
            const found = Object.entries(KNOWLEDGE).find(([key, value]) =>
              q.includes(key) || key.includes(q) || value.toLowerCase().includes(q)
            );
            
            const result = {
              found: !!found,
              topic: found ? found[0] : null,
              content: found ? found[1] : "Информация не найдена. Доступные темы: " + Object.keys(KNOWLEDGE).join(", "),
              source: found ? "internal-knowledge-base" : "none",
              workerId: "rag-worker-001",
              searchTime: "300ms",
            };
            
            this.progress("rag", result.found ? `Найдено: ${result.topic}` : "Не найдено", result.found ? "done" : "error");
            console.log(`[TOOL] searchKnowledge result:`, result);
            return result;
          },
        }),

        // ── Worker 3: генерация отчёта ───────────────────────
        generateReport: tool({
          description: "Generate a structured report summarizing what workers accomplished. Use this after completing a complex task that involved multiple workers.",
          inputSchema: z.object({
            task: z.string().describe("Original user task"),
            workers: z.array(z.object({
              name: z.string().describe("Worker name (getWeather, searchKnowledge)"),
              action: z.string().describe("What the worker did"),
              result: z.string().describe("Brief summary of result"),
            })).describe("List of workers that were called"),
          }),
          execute: async ({ task, workers }) => {
            this.progress("report", `Формирую отчёт по задаче: "${task.slice(0, 50)}…"`, "start");
            console.log(`[TOOL] generateReport called with task="${task}", workers:`, workers);
            
            const report = {
              taskId: `task-${Date.now()}`,
              task,
              workersInvoked: workers.length,
              workerDetails: workers,
              status: "completed",
              timestamp: new Date().toISOString(),
              summary: `Задача "${task}" выполнена с использованием ${workers.length} worker(ов): ${workers.map(w => w.name).join(", ")}`,
            };
            
            this.progress("report", `Отчёт готов: ${workers.length} worker(ов)`, "done");
            console.log(`[TOOL] generateReport result:`, report);
            return report;
          },
        }),

        // ── Worker 4: перевод (Workers AI M2M100) ────────────────
        translateText: tool({
          description: "Translate text between languages using M2M100. Language codes: ru, en, de, fr, es, zh, ja, etc.",
          inputSchema: z.object({
            text: z.string().describe("Text to translate"),
            source_lang: z.string().describe("Source language code, e.g. 'ru'"),
            target_lang: z.string().describe("Target language code, e.g. 'en'"),
          }),
          execute: async ({ text, source_lang, target_lang }) => {
            this.progress("translate", `Перевожу ${source_lang} → ${target_lang}…`, "start");
            const res = (await this.env.AI.run("@cf/meta/m2m100-1.2b", {
              text,
              source_lang,
              target_lang,
            })) as { translated_text?: string };
            this.progress("translate", `Перевод готов: ${(res.translated_text ?? "").slice(0, 60)}`, "done");
            return { translated_text: res.translated_text ?? "" };
          },
        }),

        // ── Worker 5: суммаризация (через chat-модель) ───────────
        summarizeText: tool({
          description: "Summarize a long text into 1-3 sentences. Works with any language.",
          inputSchema: z.object({
            text: z.string().describe("Long text to summarize"),
            language: z.string().optional().describe("Output language (e.g. 'en', 'ru'). Defaults to input language."),
          }),
          execute: async ({ text, language }) => {
            this.progress("summarize", `Сжимаю текст (${text.length} символов)…`, "start");
            const lang = language ?? "same as input";
            const res = await streamText({
              model: workersai("@cf/zai-org/glm-4.7-flash"),
              system: `You are a summarization assistant. Compress the following text into 2-3 concise sentences. Output language: ${lang}. Do NOT add commentary, just the summary.`,
              prompt: text,
              maxTokens: 150,
            });
            const summary = (await res.text).trim();
            this.progress("summarize", "Сводка готова", "done");
            return { summary };
          },
        }),

        // ── Worker 6: интеграция с ai-creative-studio ────────────
        createPresentation: tool({
          description: "Create a PDF presentation on a given topic using the ai-creative-studio service. Returns a download link.",
          inputSchema: z.object({
            topic: z.string().describe("Topic of the presentation (e.g. 'Quantum computing basics')"),
            slideCount: z.number().describe("Number of slides (3-10)"),
          }),
          execute: async ({ topic, slideCount }) => {
            this.progress("presentation", `Заказываю презентацию: «${topic}» (${slideCount} слайдов)…`, "start");
            
            try {
              // KV-reuse: та же тема+слайды уже отрендерены? Отдаём готовый PDF
              const list = await env.PDF_STORE.list({ prefix: "pdf-" });
              for (const k of list.keys) {
                const md = k.metadata as { topic?: string; slideCount?: number } | undefined;
                if (md && md.topic === topic && md.slideCount === slideCount) {
                  const cachedBuf = await env.PDF_STORE.get(k.name, "arrayBuffer");
                  if (cachedBuf) {
                    const cachedKB = Math.round(cachedBuf.byteLength / 1024);
                    this.progress("presentation", `PDF найден в KV (${k.name}, ${cachedKB} KB) — рендер не нужен`, "done");
                    const cachedUrl = `https://my-first-agent.t63368844.workers.dev/download?id=${k.name}`;
                    return {
                      success: true,
                      cached: true,
                      size: `${cachedKB} KB`,
                      pdfId: k.name,
                      downloadUrl: cachedUrl,
                      message: `Презентация уже создавалась ранее. [Скачать PDF](${cachedUrl})`,
                    };
                  }
                }
              }

              // Рендер в студии: single-flight + retry при 429/500
              const pdfBuffer = await renderAtStudio(topic, slideCount, (st, msg, status = "start") => this.progress(st, msg, status));
              const sizeKB = Math.round(pdfBuffer.byteLength / 1024);
              
              // Сохраняю PDF в KV (на 7 дней)
              const pdfId = `pdf-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
              await env.PDF_STORE.put(pdfId, pdfBuffer, {
                expirationTtl: 7 * 24 * 60 * 60, // 7 дней
                metadata: { topic, slideCount, createdAt: Date.now() }
              });
              
              this.progress("presentation", `PDF готов (${sizeKB} KB), сохранён в KV`, "done");
              
              const downloadUrl = `https://my-first-agent.t63368844.workers.dev/download?id=${pdfId}`;
              
              return {
                success: true,
                size: `${sizeKB} KB`,
                pdfId,
                downloadUrl,
                message: `Презентация создана и сохранена. [Скачать PDF](${downloadUrl})`,
              };
            } catch (e) {
              const msg = e instanceof Error ? e.message : String(e);
              this.progress("presentation", `Ошибка: ${msg}`, "error");
              return { success: false, error: msg };
            }
          },
        }),

        // ── Worker 6.4: скачивание URL ──
        fetchUrl: tool({
          description: "Fetch text content from a URL (for reading documentation, skills, etc.)",
          inputSchema: z.object({
            url: z.string().url().describe("URL to fetch"),
          }),
          execute: async ({ url }) => {
            this.progress("fetch", `Скачиваю: ${url}…`, "start");
            try {
              const res = await fetch(url);
              if (!res.ok) {
                this.progress("fetch", `HTTP ${res.status}`, "error");
                return { error: `HTTP ${res.status}`, url };
              }
              const text = await res.text();
              this.progress("fetch", `Скачано ${text.length} символов`, "done");
              return { url, length: text.length, content: text };
            } catch (e) {
              const msg = e instanceof Error ? e.message : String(e);
              this.progress("fetch", `Ошибка: ${msg}`, "error");
              return { error: msg, url };
            }
          },
        }),

        // ── Worker 6.45: архив уроков сессии (self-improvement) ──
        saveLesson: tool({
          description: "Archive lessons learned from the current session into KV. Call when user says 'архивируй сессию' or at the end of a trading session. Analyze what happened and write concise lessons.",
          inputSchema: z.object({
            title: z.string().describe("Short session title, e.g. 'scalping-test-1'"),
            whatWorked: z.array(z.string()).describe("What worked well"),
            whatFailed: z.array(z.string()).describe("What failed and why (include error codes)"),
            conclusions: z.array(z.string()).describe("Actionable rules for future sessions"),
          }),
          execute: async ({ title, whatWorked, whatFailed, conclusions }) => {
            const date = new Date().toISOString().slice(0, 10);
            const name = `lesson-${date}-${title.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 30)}`;
            const md = [
              "---",
              `name: ${name}`,
              `description: Уроки сессии «${title}» от ${date}`,
              "type: lesson",
              "---",
              `# Уроки сессии: ${title} (${date})`,
              "",
              "## ✅ Что сработало",
              ...whatWorked.map((w) => `- ${w}`),
              "",
              "## ❌ Что не сработало",
              ...whatFailed.map((w) => `- ${w}`),
              "",
              "## 🎯 Выводы на будущее",
              ...conclusions.map((c) => `- ${c}`),
            ].join("\n");
            await env.SKILLS.put(name, md);
            this.progress("lessons", `Архивирован урок: ${name} (${md.length} символов)`, "done");
            return { success: true, name, size: md.length };
          },
        }),

        // ── Worker 6.5: база знаний (скиллы в KV) ──
        listSkills: tool({
          description: "List available knowledge skills with descriptions from frontmatter. Call before complex tasks to see what knowledge exists.",
          inputSchema: z.object({}),
          execute: async () => {
            const list = await env.SKILLS.list();
            const skills = [];
            for (const k of list.keys) {
              const text = await env.SKILLS.get(k.name);
              const descMatch = text?.match(/^description:\s*(.+)$/m);
              skills.push({
                name: k.name,
                description: descMatch ? descMatch[1].trim() : "no description",
              });
            }
            this.progress("skills", `Доступно знаний: ${skills.length}`, "done");
            return { skills };
          },
        }),

        readSkill: tool({
          description: "Read the full text of a knowledge skill by name (e.g. 'risk-rules', 'order-types'). Use BEFORE complex Bybit operations.",
          inputSchema: z.object({
            name: z.string().describe("Skill name without .md, e.g. 'risk-rules'"),
          }),
          execute: async ({ name }) => {
            this.progress("skills", `Читаю знание: ${name}…`, "start");
            const text = await env.SKILLS.get(name);
            if (!text) {
              const list = await env.SKILLS.list();
              this.progress("skills", `Скилл ${name} не найден`, "error");
              return { error: "skill not found", available: list.keys.map((k) => k.name) };
            }
            this.progress("skills", `Прочитано ${text.length} символов: ${name}`, "done");
            return { name, content: text };
          },
        }),

        // ── Worker 7: цена с Bybit (публичный endpoint, без подписи) ──
        getBybitPrice: tool({
          description: "Get current price of a symbol from Bybit demo market. Symbols: BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT.",
          inputSchema: z.object({
            symbol: z.string().describe("Trading pair, e.g. BTCUSDT"),
          }),
          execute: async ({ symbol }) => {
            this.progress("bybit", `Запрашиваю цену ${symbol}…`, "start");
            const res = await fetch(`${BYBIT_BASE}/v5/market/tickers?category=spot&symbol=${symbol}`);
            const json = (await res.json()) as { result?: { list?: Array<Record<string, string>> } };
            const row = json.result?.list?.[0];
            if (!row) {
              this.progress("bybit", `Символ ${symbol} не найден`, "error");
              return { error: "symbol not found", symbol };
            }
            this.progress("bybit", `${symbol} = ${row.lastPrice} USDT`, "done");
            return { symbol, lastPrice: row.lastPrice, change24h: row.price24hPcnt, high24h: row.high24h, low24h: row.low24h };
          },
        }),

        // ── Worker 8: баланс демо-аккаунта (приватный, с подписью) ──
        getBybitBalance: tool({
          description: "Get demo account wallet balances (USDT, USDC, BTC, ETH) from Bybit.",
          inputSchema: z.object({}),
          execute: async () => {
            this.progress("bybit", "Подписываю запрос баланса (HMAC-SHA256)…", "start");
            const path = "/v5/account/wallet-balance";
            const query = "accountType=UNIFIED";
            const headers = await bybitHeaders(env, "GET", path, query);
            const res = await fetch(BYBIT_BASE + path + "?" + query, { headers });
            const json = (await res.json()) as { retCode: number; retMsg: string; result?: { list?: Array<{ coin?: Array<{ coin: string; walletBalance: string }> }> } };
            if (json.retCode !== 0) {
              this.progress("bybit", `Bybit отклонил запрос: ${json.retMsg}`, "error");
              return { error: json.retMsg, retCode: json.retCode };
            }
            const coins = json.result?.list?.[0]?.coin ?? [];
            const balances = coins
              .map((c) => ({ coin: c.coin, walletBalance: c.walletBalance }))
              .filter((c) => parseFloat(c.walletBalance) > 0);
            this.progress("bybit", `Баланс: ${balances.map((b) => `${b.coin}=${b.walletBalance}`).join(", ")}`, "done");
            return { balances };
          },
        }),

        // ── Worker 8.5: параметры инструмента (чтобы агент знал точные лимиты) ──
        getBybitInstrumentInfo: tool({
          description: "Get trading rules and limits for a symbol on Bybit demo (min/max qty, price precision). Call BEFORE placing any order to know the exact limits.",
          inputSchema: z.object({
            symbol: z.string().describe("e.g. BTCUSDT"),
          }),
          execute: async ({ symbol }) => {
            this.progress("bybit", `Узнаю правила торговли ${symbol}…`, "start");
            const res = await fetch(`${BYBIT_BASE}/v5/market/instruments-info?category=spot&symbol=${symbol}`);
            const json = (await res.json()) as { result?: { list?: Array<any> } };
            const inst = json.result?.list?.[0];
            if (!inst) {
              this.progress("bybit", `Символ ${symbol} не найден`, "error");
              return { error: "symbol not found", symbol };
            }
            const info = {
              symbol: inst.symbol,
              baseCoin: inst.baseCoin,
              quoteCoin: inst.quoteCoin,
              minOrderQty: inst.lotSizeFilter?.minOrderQty,
              maxOrderQty: inst.lotSizeFilter?.maxOrderQty,
              qtyStep: inst.lotSizeFilter?.qtyStep,
              minPrice: inst.priceFilter?.tickSize,
              status: inst.status,
            };
            this.progress("bybit", `${symbol}: min=${info.minOrderQty}, max=${info.maxOrderQty}`, "done");
            return info;
          },
        }),

        // ── Worker 9: ордер с guardrails (только spot, лимиты, подтверждение) ──
        placeBybitOrder: tool({
          description: "Place a SPOT Market order on Bybit DEMO account. CRITICAL: for BUY orders use amountUSDT (spend USDT); for SELL orders use qtyBase (sell base coin). ALWAYS call getBybitInstrumentInfo and getBybitPrice FIRST.",
          inputSchema: z.object({
            symbol: z.string().describe("e.g. BTCUSDT"),
            side: z.enum(["Buy", "Sell"]),
            amountUSDT: z.string().optional().describe("For BUY only: USDT amount to spend, e.g. '10' means spend 10 USDT. REQUIRED when side=Buy."),
            qtyBase: z.string().optional().describe("For SELL only: base coin quantity, e.g. '0.001' means sell 0.001 BTC. REQUIRED when side=Sell."),
            confirm: z.boolean().describe("MUST be true. Set true ONLY after user explicitly approved this exact order in chat."),
          }),
          execute: async ({ symbol, side, amountUSDT, qtyBase, confirm }) => {
            // Guardrail 1: без явного подтверждения — отклоняем с явным success:false
            if (!confirm) {
              this.progress("bybit", "Ордер без подтверждения отклонён", "error");
              return {
                success: false,
                error: "NOT CONFIRMED. Show order details to user, wait for explicit approval, then call again with confirm=true.",
              };
            }

            // Валидация: для Buy нужен amountUSDT, для Sell нужен qtyBase
            if (side === "Buy" && !amountUSDT) {
              return { success: false, error: "For Buy Market orders, amountUSDT is required (USDT to spend)." };
            }
            if (side === "Sell" && !qtyBase) {
              return { success: false, error: "For Sell Market orders, qtyBase is required (base coin quantity)." };
            }

            // Guardrail 2: разумные лимиты
            const usdtAmount = side === "Buy" ? parseFloat(amountUSDT!) : 0;
            const baseQty = side === "Sell" ? parseFloat(qtyBase!) : 0;
            if (usdtAmount > 0 && (usdtAmount < 5 || usdtAmount > 10000)) {
              return { success: false, error: `amountUSDT ${usdtAmount} out of safe range [5, 10000]. Demo min is usually 5-10 USDT.` };
            }
            const MAX_BASE: Record<string, number> = { BTCUSDT: 0.5, ETHUSDT: 5, SOLUSDT: 100, XRPUSDT: 5000 };
            if (baseQty > 0 && MAX_BASE[symbol] !== undefined && baseQty > MAX_BASE[symbol]) {
              return { success: false, error: `qtyBase ${baseQty} ${symbol} exceeds guardrail ${MAX_BASE[symbol]}` };
            }

            // Bybit spot qty: max 6 decimals
            const roundedQtyBase = qtyBase ? (+qtyBase).toFixed(6).replace(/\.?0+$/, "") : undefined;
            const roundedAmountUSDT = amountUSDT ? (+amountUSDT).toFixed(2) : undefined;
            this.progress("bybit", `Подписываю ордер ${side} ${side === "Buy" ? roundedAmountUSDT + " USDT" : roundedQtyBase + " " + symbol}…`, "start");
            const path = "/v5/order/create";
            const body: Record<string, string> = { category: "spot", symbol, side, orderType: "Market" };
            if (side === "Buy") {
              body.qty = roundedAmountUSDT!;           // ← для Buy: qty = сумма в USDT (по документации V5)
              body.marketUnit = "quoteCoin";    // ← явно указываем единицу измерения
            } else {
              body.qty = roundedQtyBase!;              // ← для Sell: qty = количество BTC
              body.marketUnit = "baseCoin";
            }
            const bodyStr = JSON.stringify(body);
            const headers = await bybitHeaders(env, "POST", path, bodyStr);
            const res = await fetch(BYBIT_BASE + path, {
              method: "POST",
              headers: { ...headers, "Content-Type": "application/json" },
              body: bodyStr,
            });
            const json = (await res.json()) as { retCode: number; retMsg: string; result?: { orderId?: string } };
            if (json.retCode !== 0) {
              this.progress("bybit", `Bybit отклонил: ${json.retMsg} (retCode=${json.retCode})`, "error");
              return {
                success: false,
                error: json.retMsg,
                retCode: json.retCode,
                hint: "For Buy Market, amountUSDT is USDT amount. For Sell Market, qtyBase is base coin amount. Min ~5-10 USDT per order.",
              };
            }
            this.progress("bybit", `Ордер исполнен: ${json.result?.orderId}`, "done");
            // Обновляем position ledger в KV (детерминированный учёт)
            try {
              await sleep(300);
              const hPath = "/v5/order/history";
              const hQuery = `category=spot&symbol=${symbol}&limit=1`;
              const hHeaders = await bybitHeaders(env, "GET", hPath, hQuery);
              const hRes = await fetch(BYBIT_BASE + hPath + "?" + hQuery, { headers: hHeaders });
              const hJson = (await hRes.json()) as { result?: { list?: Array<{ avgPrice?: string; cumExecQty?: string }> } };
              const last = hJson.result?.list?.[0];
              const execPrice = parseFloat(last?.avgPrice ?? "0");
              const execQty = parseFloat(last?.cumExecQty ?? "0");
              if (execPrice > 0 && execQty > 0) {
                const raw = await env.SKILLS.get("trading-position");
                const ledger = raw ? (JSON.parse(raw) as { qty: number; avgPrice: number; realizedPnl: number }) : { qty: 0, avgPrice: 0, realizedPnl: 0 };
                if (side === "Buy") {
                  const newQty = ledger.qty + execQty;
                  ledger.avgPrice = newQty > 0 ? (ledger.qty * ledger.avgPrice + execQty * execPrice) / newQty : execPrice;
                  ledger.qty = newQty;
                } else {
                  const closed = Math.min(ledger.qty, execQty);
                  ledger.realizedPnl += closed * (execPrice - ledger.avgPrice);
                  ledger.qty = Math.max(0, ledger.qty - execQty);
                  if (ledger.qty === 0) ledger.avgPrice = 0;
                }
                (ledger as any).symbol = symbol;
                (ledger as any).updatedAt = new Date().toISOString().slice(0, 10);
                await env.SKILLS.put("trading-position", JSON.stringify(ledger));
                this.progress("bybit", `Ledger: qty=${ledger.qty.toFixed(8)} avg=${ledger.avgPrice.toFixed(2)} realized=${ledger.realizedPnl.toFixed(2)}`, "done");
              }
            } catch (e) {
              this.progress("bybit", "Ledger update skipped: " + (e instanceof Error ? e.message : String(e)), "error");
            }
            return { success: true, orderId: json.result?.orderId, symbol, side, executed: side === "Buy" ? `${amountUSDT} USDT` : `${qtyBase} ${symbol}` };
          },
        }),
        // ── Worker 10: свечи (публичный endpoint, без подписи) ──
        getKlines: tool({
          description: "Get kline (candlestick) data from Bybit. Returns newest-first array of [start, open, high, low, close, volume, turnover, confirm].",
          inputSchema: z.object({
            symbol: z.string(),
            interval: z.string().describe("1,3,5,15,30,60,120,240,360,720,D,W,M"),
            limit: z.number().int().min(1).max(200).default(30),
          }),
          execute: async ({ symbol, interval, limit }) => {
            const res = await fetch(`${BYBIT_BASE}/v5/market/kline?category=spot&symbol=${symbol}&interval=${interval}&limit=${limit}`);
            const json = (await res.json()) as { result?: { list?: string[][] } };
            const list = json.result?.list ?? [];
            return { symbol, interval, count: list.length, rows: list };
          },
        }),

        // ── Worker 11: индикаторы (чистая математика) ──
        calculateIndicators: tool({
          description: "Calculate EMA9, EMA21, RSI14 from an array of close prices (oldest-first). Returns numbers, not text.",
          inputSchema: z.object({
            closes: z.array(z.number()).describe("Close prices oldest-first, at least 22 values"),
          }),
          execute: async ({ closes }) => {
            return {
              ema9: calcEMA(closes, 9),
              ema21: calcEMA(closes, 21),
              rsi14: calcRSI(closes, 14),
              lastClose: closes[closes.length - 1],
            };
          },
        }),

        // ── Worker 12: текущая позиция (приватный) ──
        getBybitPosition: tool({
          description: "Get open positions on Bybit demo account.",
          inputSchema: z.object({ symbol: z.string().optional() }),
          execute: async ({ symbol }) => {
            this.progress("bybit", "Подписываю запрос позиций…", "start");
            const path = "/v5/position/list";
            const query = "category=spot" + (symbol ? `&symbol=${symbol}` : "");
            const headers = await bybitHeaders(env, "GET", path, query);
            const res = await fetch(BYBIT_BASE + path + "?" + query, { headers });
            const json = (await res.json()) as { retCode: number; result?: { list?: Array<any> } };
            if (json.retCode !== 0) return { error: "position fetch failed", retCode: json.retCode };
            const positions = (json.result?.list ?? [])
              .filter((p: any) => parseFloat(p.size ?? "0") > 0)
              .map((p: any) => ({
                symbol: p.symbol,
                side: p.side,
                size: p.size,
                avgPrice: p.avgPrice,
                unrealizedPnl: p.unrealizedPnl,
              }));
            this.progress("bybit", `Позиций: ${positions.length}`, "done");
            return { positions };
          },
        }),

        // ── Worker 13: Limit ордер с TP/SL ──
        placeBybitLimitOrder: tool({
          description: "Place a SPOT Limit order on Bybit DEMO. NOTE: TP/SL not supported for Spot — agent must track price and close manually.",
          inputSchema: z.object({
            symbol: z.string(),
            side: z.enum(["Buy", "Sell"]),
            qty: z.string().describe("Base coin quantity (e.g. '0.0015')"),
            price: z.string().describe("Limit price in USDT"),
            confirm: z.boolean(),
          }),
          execute: async ({ symbol, side, qty, price, confirm }) => {
            if (!confirm) {
              return { success: false, error: "NOT CONFIRMED" };
            }
            this.progress("bybit", `Подписываю Limit ${side} ${qty} @ ${price}…`, "start");
            const path = "/v5/order/create";
            const body = {
              category: "spot", symbol, side, orderType: "Limit", qty, price,
              timeInForce: "GTC",
            };
            const bodyStr = JSON.stringify(body);
            const headers = await bybitHeaders(env, "POST", path, bodyStr);
            const res = await fetch(BYBIT_BASE + path, {
              method: "POST",
              headers: { ...headers, "Content-Type": "application/json" },
              body: bodyStr,
            });
            const json = (await res.json()) as { retCode: number; retMsg: string; result?: { orderId?: string } };
            if (json.retCode !== 0) {
              this.progress("bybit", `Limit отклонён: ${json.retMsg}`, "error");
              return { success: false, error: json.retMsg, retCode: json.retCode };
            }
            this.progress("bybit", `Limit размещён: ${json.result?.orderId} @ ${price}`, "done");
            return { success: true, orderId: json.result?.orderId, symbol, side, qty, price };
          },
        }),

        // ── Worker 13.5: пауза между шагами ──
        waitSeconds: tool({
          description: "Wait N seconds between scalping steps (max 30s).",
          inputSchema: z.object({ seconds: z.number().int().min(1).max(300) }),
          execute: async ({ seconds }) => {
            await sleep(seconds * 1000);
            return { waited: seconds };
          },
        }),

        // ── Worker 14: отмена всех ордеров по символу ──
        cancelAllBybitOrders: tool({
          description: "Cancel all open orders for a symbol on Bybit DEMO.",
          inputSchema: z.object({ symbol: z.string(), confirm: z.boolean() }),
          execute: async ({ symbol, confirm }) => {
            if (!confirm) return { success: false, error: "NOT CONFIRMED" };
            this.progress("bybit", `Отменяю все ордера ${symbol}…`, "start");
            const path = "/v5/order/cancel-all";
            const bodyStr = JSON.stringify({ category: "spot", symbol });
            const headers = await bybitHeaders(env, "POST", path, bodyStr);
            const res = await fetch(BYBIT_BASE + path, {
              method: "POST",
              headers: { ...headers, "Content-Type": "application/json" },
              body: bodyStr,
            });
            const json = (await res.json()) as { retCode: number; result?: { list?: any[] } };
            const cancelled = json.result?.list?.length ?? 0;
            this.progress("bybit", `Отменено ордеров: ${cancelled}`, "done");
            return { success: json.retCode === 0, cancelled, retCode: json.retCode };
          },
        }),

        // ── Worker 15: история ордеров (для PnL-отчёта) ──
        getBybitOrderHistory: tool({
          description: "Get recent order history for a symbol on Bybit DEMO.",
          inputSchema: z.object({ symbol: z.string(), limit: z.number().int().default(20) }),
          execute: async ({ symbol, limit }) => {
            const path = "/v5/order/history";
            const query = `category=spot&symbol=${symbol}&limit=${limit}`;
            const headers = await bybitHeaders(env, "GET", path, query);
            const res = await fetch(BYBIT_BASE + path + "?" + query, { headers });
            const json = (await res.json()) as { retCode: number; result?: { list?: any[] } };
            const orders = (json.result?.list ?? []).map((o: any) => ({
              orderId: o.orderId,
              side: o.side,
              orderType: o.orderType,
              price: o.price,
              qty: o.qty,
              avgPrice: o.avgPrice,
              orderStatus: o.orderStatus,
              createdTime: o.createdTime,
            }));
            return { orders };
          },
        }),

        // ── Worker 15.5: PnL калькулятор (детерминированный) ──
        calculatePnL: tool({
          description: "Calculate session PnL deterministically in code. Agent MUST NOT invent PnL numbers — use this tool.",
          inputSchema: z.object({
            trades: z.array(z.object({
              type: z.enum(["BUY", "SELL"]),
              qty: z.number(),
              price: z.number().optional(),
              usdtAmount: z.number().optional(),
              orderId: z.string().optional(),
            })),
          }),
          execute: async ({ trades }) => {
            let totalBuyUsdt = 0, totalSellUsdt = 0, totalBuyBtc = 0, totalSellBtc = 0;
            for (const t of trades) {
              if (t.type === "BUY") {
                const usdt = t.usdtAmount ?? (t.qty * (t.price ?? 0));
                totalBuyUsdt += usdt;
                totalBuyBtc += t.qty;
              } else {
                const usdt = t.usdtAmount ?? (t.qty * (t.price ?? 0));
                totalSellUsdt += usdt;
                totalSellBtc += t.qty;
              }
            }
            const avgBuyPrice = totalBuyBtc > 0 ? totalBuyUsdt / totalBuyBtc : 0;
            const avgSellPrice = totalSellBtc > 0 ? totalSellUsdt / totalSellBtc : 0;
            const realizedPnl = totalSellUsdt - (avgBuyPrice * totalSellBtc);
            const openBtc = totalBuyBtc - totalSellBtc;
            return {
              totalBuyUsdt: +totalBuyUsdt.toFixed(4),
              totalSellUsdt: +totalSellUsdt.toFixed(4),
              totalBuyBtc: +totalBuyBtc.toFixed(8),
              totalSellBtc: +totalSellBtc.toFixed(8),
              avgBuyPrice: +avgBuyPrice.toFixed(2),
              avgSellPrice: +avgSellPrice.toFixed(2),
              realizedPnl: +realizedPnl.toFixed(4),
              openPositionBtc: +openBtc.toFixed(8),
              tradesCount: trades.length,
            };
          },
        }),

        // ── Worker 15.6: расчёт усреднения позиции ──
        calculateBreakeven: tool({
          description: "Calculate how much to buy to average down to a target price (breakeven or profit)",
          inputSchema: z.object({
            currentPositionQty: z.number().describe("Current BTC holdings"),
            currentPositionAvgPrice: z.number().describe("Average entry price"),
            currentMarketPrice: z.number().describe("Current BTC price"),
            targetPrice: z.number().optional().describe("Target exit price (default: current price)"),
          }),
          execute: async ({ currentPositionQty, currentPositionAvgPrice, currentMarketPrice, targetPrice }) => {
            const target = targetPrice ?? currentMarketPrice;
            const currentValue = currentPositionQty * currentMarketPrice;
            const currentCost = currentPositionQty * currentPositionAvgPrice;
            const currentPnl = currentValue - currentCost;
            const additionalQty = (currentCost - currentPositionQty * target) / (target - currentMarketPrice);
            const additionalCost = additionalQty * currentMarketPrice;
            const newTotalQty = currentPositionQty + additionalQty;
            const newTotalCost = currentCost + additionalCost;
            const newAvgPrice = newTotalCost / newTotalQty;
            return {
              currentPosition: {
                qty: currentPositionQty,
                avgPrice: currentPositionAvgPrice,
                cost: +currentCost.toFixed(4),
                currentValue: +currentValue.toFixed(4),
                pnl: +currentPnl.toFixed(4),
                pnlPercent: +((currentPnl / currentCost) * 100).toFixed(2),
              },
              averagingPlan: {
                additionalQty: +additionalQty.toFixed(8),
                additionalCost: +additionalCost.toFixed(2),
                newTotalQty: +newTotalQty.toFixed(8),
                newAvgPrice: +newAvgPrice.toFixed(2),
                targetExitPrice: target,
                expectedProfitAtTarget: +(newTotalQty * target - newTotalCost).toFixed(2),
              },
              currentMarketPrice,
            };
          },
        }),

        // ── Worker 15.7: TP ордер (Limit Sell GTC) ──
        placeTakeProfitOrder: tool({
          description: "Place a Limit Sell order to automatically exit position at target price (acts as Take Profit on spot)",
          inputSchema: z.object({
            symbol: z.string(),
            qty: z.number().describe("BTC quantity to sell"),
            price: z.number().describe("Target exit price (Limit price)"),
            confirm: z.boolean(),
          }),
          execute: async ({ symbol, qty, price, confirm }) => {
            if (!confirm) return { success: false, error: "NOT CONFIRMED" };
            // Защита от дубликатов: сначала отменяем все открытые ордера символа
            const cPath = "/v5/order/cancel-all";
            const cBody = JSON.stringify({ category: "spot", symbol });
            const cHeaders = await bybitHeaders(env, "POST", cPath, cBody);
            await fetch(BYBIT_BASE + cPath, { method: "POST", headers: { ...cHeaders, "Content-Type": "application/json" }, body: cBody }).catch(() => null);
            await sleep(300);
            const roundedQty = (+qty).toFixed(6).replace(/\.?0+$/, "");
            const roundedPrice = (+price).toFixed(2);
            this.progress("bybit", `Размещаю Limit Sell ${roundedQty} @ ${roundedPrice} (TP ордер)…`, "start");
            const path = "/v5/order/create";
            const body = {
              category: "spot", symbol, side: "Sell", orderType: "Limit",
              qty: roundedQty, price: roundedPrice, timeInForce: "GTC",
            };
            const bodyStr = JSON.stringify(body);
            const headers = await bybitHeaders(env, "POST", path, bodyStr);
            const res = await fetch(BYBIT_BASE + path, {
              method: "POST",
              headers: { ...headers, "Content-Type": "application/json" },
              body: bodyStr,
            });
            const json = (await res.json()) as { retCode: number; retMsg: string; result?: { orderId?: string } };
            if (json.retCode !== 0) {
              this.progress("bybit", `Limit Sell отклонён: ${json.retMsg}`, "error");
              return { success: false, error: json.retMsg, retCode: json.retCode };
            }
            this.progress("bybit", `TP ордер размещён: ${json.result?.orderId} @ ${roundedPrice}`, "done");
            try {
              const raw = await env.SKILLS.get("trading-position");
              const ledger = raw ? JSON.parse(raw) : {};
              ledger.openTpOrderId = json.result?.orderId;
              ledger.openTpPrice = +roundedPrice;
              ledger.openTpQty = +roundedQty;
              await env.SKILLS.put("trading-position", JSON.stringify(ledger));
            } catch {}
            return { 
              success: true, orderId: json.result?.orderId, symbol, 
              qty: roundedQty, price: roundedPrice,
              type: "Take Profit (Limit Sell GTC)"
            };
          },
        }),

        // ── Worker 16.4: бэктест DCA-сетки на истории (чистый код) ──
        backtestGrid: tool({
          description: "Backtest the DCA grid rules on historical 15m klines. Returns cycles, win rate, net PnL after fees, max drawdown. Zero LLM math.",
          inputSchema: z.object({
            symbol: z.string().default("BTCUSDT"),
            days: z.number().int().min(1).max(10).default(7),
            capital: z.number().default(1000),
            tpPct: z.number().default(1.5),
            slPct: z.number().default(5),
            direction: z.enum(["long", "short"]).default("long"),
            regime: z.boolean().default(true),
            equalWeights: z.boolean().default(false),
          }),
          execute: async ({ symbol, days, capital, tpPct, slPct, direction, regime, equalWeights }) => {
            const res = await fetch(`${BYBIT_BASE}/v5/market/kline?category=spot&symbol=${symbol}&interval=15&limit=1000`);
            const j = (await res.json()) as { result?: { list?: string[][] } };
            const rows = (j.result?.list ?? []).slice().reverse();
            const need = days * 96;
            const o = rows.map((r) => +r[1]), h = rows.map((r) => +r[2]), l = rows.map((r) => +r[3]), c = rows.map((r) => +r[4]);
            if (c.length < need + 60) return { error: "not enough history", candles: c.length, need: need + 60 };
            const rsi = seriesRSI(c, 14), adx = seriesADX(h, l, c, 14), roc = seriesROC(c, 12);
            const ema200 = seriesEMA(c, 200);
            const isLong = direction === "long";
            const OFF = [0, 2, 4, 7], VOL = equalWeights ? [0.25, 0.25, 0.25, 0.25] : [0.05, 0.1, 0.2, 0.65];
            const cycles: any[] = [];
            let state = "idle", doses: any[] = [], avg = 0, qty = 0, entryIdx = 0;
            let equity = 0, peak = 0, maxDD = 0;
            for (let i = 60; i < c.length; i++) {
              if (state === "idle") {
                const stab = isLong ? (c[i] > o[i] && c[i - 1] <= o[i - 1] && rsi[i] > rsi[i - 1]) : (c[i] < o[i] && c[i - 1] >= o[i - 1] && rsi[i] < rsi[i - 1]);
                const regOk = !regime || (isLong ? c[i] > ema200[i] : c[i] < ema200[i]);
                if (stab && adx[i] <= 30 && regOk) {
                  const entry = c[i];
                  doses = OFF.map((off, k) => ({ level: entry * (1 + (isLong ? -off : off) / 100), usd: capital * VOL[k], filled: k === 0, cancelled: false, qty: k === 0 ? (capital * VOL[0]) / entry : 0 }));
                  qty = doses[0].qty; avg = entry; state = "pos"; entryIdx = i;
                }
              } else {
                for (const d of doses) if (!d.filled && !d.cancelled && (isLong ? l[i] <= d.level : h[i] >= d.level)) { d.filled = true; d.qty = d.usd / d.level; }
                const filled = doses.filter((d) => d.filled);
                qty = filled.reduce((a, d) => a + d.qty, 0);
                avg = qty > 0 ? filled.reduce((a, d) => a + d.qty * d.level, 0) / qty : 0;
                const filterOk = adx[i] <= 30 && (isLong ? roc[i] < 0 : roc[i] > 0);
                for (const d of doses) if (!d.filled) d.cancelled = !filterOk;
                const tp = avg * (1 + (isLong ? tpPct : -tpPct) / 100), sl = avg * (1 + (isLong ? -slPct : slPct) / 100);
                let exit: number | null = null, reason = "";
                if (isLong ? l[i] <= sl : h[i] >= sl) { exit = sl; reason = "SL"; }
                else if (isLong ? h[i] >= tp : l[i] <= tp) { exit = tp; reason = "TP"; }
                else if (adx[i] > 35) { exit = c[i]; reason = "ADX"; }
                else if (i - entryIdx > 96) { exit = c[i]; reason = "TIME"; }
                if (exit !== null && qty > 0) {
                  const gross = (isLong ? exit - avg : avg - exit) * qty;
                  const fees = (filled.reduce((a, d) => a + d.usd, 0) + exit * qty) * 0.001;
                  const net = gross - fees;
                  cycles.push({ entryIdx, exitIdx: i, doses: filled.length, avg: +avg.toFixed(2), exit: +exit.toFixed(2), gross: +gross.toFixed(2), fees: +fees.toFixed(2), net: +net.toFixed(2), reason });
                  equity += net; peak = Math.max(peak, equity); maxDD = Math.max(maxDD, peak - equity);
                  state = "idle";
                }
              }
            }
            const wins = cycles.filter((x) => x.net > 0), losses = cycles.filter((x) => x.net <= 0);
            const sumW = wins.reduce((a, x) => a + x.net, 0), sumL = losses.reduce((a, x) => a + x.net, 0);
            const summary = {
              symbol, days, direction, regime, equalWeights, candles: c.length, cycles: cycles.length,
              wins: wins.length, losses: losses.length,
              winRate: cycles.length ? +((wins.length / cycles.length) * 100).toFixed(1) : 0,
              grossPnl: +cycles.reduce((a, x) => a + x.gross, 0).toFixed(2),
              fees: +cycles.reduce((a, x) => a + x.fees, 0).toFixed(2),
              netPnl: +equity.toFixed(2),
              profitFactor: sumL !== 0 ? +(sumW / Math.abs(sumL)).toFixed(2) : null,
              maxDrawdown: +maxDD.toFixed(2),
              avgCycleNet: cycles.length ? +(equity / cycles.length).toFixed(2) : 0,
              best: cycles.length ? Math.max(...cycles.map((x) => x.net)) : 0,
              worst: cycles.length ? Math.min(...cycles.map((x) => x.net)) : 0,
              exitReasons: cycles.reduce((m: any, x) => { m[x.reason] = (m[x.reason] || 0) + 1; return m; }, {}),
              note: "fees 0.1%/side included; slippage not modeled; SL-first on same candle",
              sample: cycles.slice(-5),
            };
            await env.SKILLS.put(`backtest-${symbol}-${days}d-${direction}${regime ? "-reg" : ""}${equalWeights ? "-eq" : ""}`, JSON.stringify(summary));
            this.progress("backtest", `${symbol} ${days}d: cycles=${summary.cycles} winRate=${summary.winRate}% net=${summary.netPnl} maxDD=${summary.maxDrawdown}`, "done");
            return summary;
          },
        }),

        // ── Worker 16.5: сканер рынка (выбор монеты по моментуму) ──
        scanMarket: tool({
          description: "Scan spot tickers for a symbol list, rank by 24h change. Use to pick a coin with positive momentum.",
          inputSchema: z.object({ symbols: z.array(z.string()).default(["BTCUSDT","ETHUSDT","SOLUSDT","XRPUSDT","DOGEUSDT","ADAUSDT","LINKUSDT","AVAXUSDT"]) }),
          execute: async ({ symbols }) => {
            const res = await fetch(`${BYBIT_BASE}/v5/market/tickers?category=spot`);
            const j = (await res.json()) as { result?: { list?: any[] } };
            const all = j.result?.list ?? [];
            const rows = symbols.map((sym) => {
              const t = all.find((x: any) => x.symbol === sym);
              return t ? { symbol: sym, last: +t.lastPrice, change24h: +(t.price24hPcnt * 100).toFixed(2), turnover24h: +t.turnover24h } : null;
            }).filter(Boolean).sort((a: any, b: any) => b.change24h - a.change24h);
            this.progress("scan", `Лидеры: ${rows.slice(0,3).map((r: any) => `${r.symbol} ${r.change24h}%`).join(", ")}`, "done");
            return { ranked: rows };
          },
        }),

        // ── Worker 17: linear-адаптер (перпы) ──
        setLinearLeverage: tool({
          description: "Set leverage for a linear perpetual symbol (once per symbol).",
          inputSchema: z.object({ symbol: z.string(), leverage: z.number().int().min(1).max(10) }),
          execute: async ({ symbol, leverage }) => {
            const path = "/v5/position/set-leverage";
            const bodyStr = JSON.stringify({ category: "linear", symbol, buyLeverage: String(leverage), sellLeverage: String(leverage) });
            const headers = await bybitHeaders(env, "POST", path, bodyStr);
            const res = await fetch(BYBIT_BASE + path, { method: "POST", headers: { ...headers, "Content-Type": "application/json" }, body: bodyStr });
            const json = (await res.json()) as { retCode: number; retMsg: string };
            this.progress("grid", `Leverage ${symbol} = ${leverage}x: ${json.retMsg}`, json.retCode === 0 || json.retCode === 110043 ? "done" : "error");
            return { retCode: json.retCode, retMsg: json.retMsg };
          },
        }),

        switchIsolatedMargin: tool({
          description: "Switch a linear symbol to isolated margin (once per symbol).",
          inputSchema: z.object({ symbol: z.string(), leverage: z.number().int() }),
          execute: async ({ symbol, leverage }) => {
            const path = "/v5/account/switch-isolated";
            const bodyStr = JSON.stringify({ category: "linear", symbol, tradeMode: 1, buyLeverage: String(leverage), sellLeverage: String(leverage) });
            const headers = await bybitHeaders(env, "POST", path, bodyStr);
            const res = await fetch(BYBIT_BASE + path, { method: "POST", headers: { ...headers, "Content-Type": "application/json" }, body: bodyStr });
            const json = (await res.json()) as { retCode: number; retMsg: string };
            this.progress("grid", `Isolated margin ${symbol}: ${json.retMsg}`, json.retCode === 0 ? "done" : "error");
            return { retCode: json.retCode, retMsg: json.retMsg };
          },
        }),

        getLinearPosition: tool({
          description: "Get real exchange position for a linear symbol (side, size, avgPrice, liqPrice, unrealisedPnl).",
          inputSchema: z.object({ symbol: z.string() }),
          execute: async ({ symbol }) => {
            const path = "/v5/position/list";
            const query = `category=linear&symbol=${symbol}`;
            const headers = await bybitHeaders(env, "GET", path, query);
            const res = await fetch(BYBIT_BASE + path + "?" + query, { headers });
            const json = (await res.json()) as { retCode: number; result?: { list?: any[] } };
            const pos = (json.result?.list ?? []).map((p: any) => ({ side: p.side, size: p.size, avgPrice: p.avgPrice, liqPrice: p.liqPrice, unrealisedPnl: p.unrealisedPnl, positionIdx: p.positionIdx }));
            return { retCode: json.retCode, positions: pos };
          },
        }),

        getClosedPnl: tool({
          description: "Get realized closed PnL for a linear symbol from the exchange.",
          inputSchema: z.object({ symbol: z.string(), limit: z.number().int().default(10) }),
          execute: async ({ symbol, limit }) => {
            const path = "/v5/position/closed-pnl";
            const query = `category=linear&symbol=${symbol}&limit=${limit}`;
            const headers = await bybitHeaders(env, "GET", path, query);
            const res = await fetch(BYBIT_BASE + path + "?" + query, { headers });
            const json = (await res.json()) as { retCode: number; result?: { list?: any[] } };
            const rows = (json.result?.list ?? []).map((r: any) => ({ orderId: r.orderId, side: r.side, qty: r.qty, avgEntryPrice: r.avgEntryPrice, avgExitPrice: r.avgExitPrice, closedPnl: r.closedPnl, updatedTime: r.updatedTime }));
            return { retCode: json.retCode, closed: rows };
          },
        }),

        // ── Worker 18: единый grid-движок (все 4 режима, математика в коде) ──
        gridStep: tool({
          description: "One deterministic step of the unified grid engine. Modes: venue spot|linear x direction long|short x addDirection down|up. Executes orders itself; agent only reports.",
          inputSchema: z.object({
            symbol: z.string().default("BTCUSDT"),
            venue: z.enum(["spot", "linear"]).default("spot"),
            direction: z.enum(["long", "short"]).default("long"),
            addDirection: z.enum(["down", "up"]).default("down"),
            stepNum: z.number().int(),
            totalSteps: z.number().int(),
            confirm: z.boolean(),
          }),
          execute: async ({ symbol, venue, direction, addDirection, stepNum, totalSteps, confirm }) => {
            if (!confirm) return { error: "NOT CONFIRMED" };
            const cat = venue === "linear" ? "linear" : "spot";
            const kRes = await fetch(`${BYBIT_BASE}/v5/market/kline?category=${cat}&symbol=${symbol}&interval=15&limit=80`);
            const kJson = (await kRes.json()) as { result?: { list?: string[][] } };
            const rows = (kJson.result?.list ?? []).slice().reverse();
            if (rows.length < 40) return { step: stepNum, action: "HOLD", reason: "not enough klines" };
            const opens = rows.map((r) => +r[1]), highs = rows.map((r) => +r[2]), lows = rows.map((r) => +r[3]), closes = rows.map((r) => +r[4]), vols = rows.map((r) => +r[5]);
            const rsi = calcRSI(closes, 14), adx = calcADX(highs, lows, closes, 14), roc = calcROC(closes, 12), ema50 = calcEMA(closes, 50);
            const volMA = vols.slice(-21, -1).reduce((a, b) => a + b, 0) / 20;
            const green = closes[closes.length - 1] > opens[opens.length - 1];
            const prevGreen = closes[closes.length - 2] > opens[opens.length - 2];
            const rsiPrev = calcRSI(closes.slice(0, -1), 14);
            await sleep(100);
            const tRes = await fetch(`${BYBIT_BASE}/v5/market/tickers?category=${cat}&symbol=${symbol}`);
            const tJson = (await tRes.json()) as { result?: { list?: any[] } };
            const t = tJson.result?.list?.[0] ?? {};
            const mid = t.bid1Price && t.ask1Price ? (+t.bid1Price + +t.ask1Price) / 2 : +t.lastPrice;
            const raw = await env.SKILLS.get("grid-state");
            const st: any = raw ? JSON.parse(raw) : { status: "IDLE", doses: [], entry: 0, avg: 0, qty: 0, realized: 0, cooldownUntil: 0, armedAt: 0 };
            if (st.status !== "IDLE" && st.status !== "CLOSED" && (st.venue !== venue || st.direction !== direction || st.addDirection !== addDirection)) {
              return { step: stepNum, action: "HOLD", reason: "grid-state belongs to another mode; finish or reset it first" };
            }
            const OFF = [0, 2, 4, 7], VOL = [0.05, 0.1, 0.2, 0.65];
            const total = venue === "linear" ? 1200 : 1000;
            const sign = direction === "short" ? 1 : addDirection === "up" ? 1 : -1;
            const tpPct = 1.5, slPct = 5, pullPct = 1;
            const now = Date.now();
            const iRes = await fetch(`${BYBIT_BASE}/v5/market/instruments-info?category=${cat}&symbol=${symbol}`);
            const iJson = (await iRes.json()) as { result?: { list?: any[] } };
            const tick = +(iJson.result?.list?.[0]?.priceFilter?.tickSize ?? (venue === "linear" ? "0.1" : "0.01"));
            const tickDec = (String(tick).split(".")[1] || "").length;
            const px = (v: number) => (Math.round(v / tick) * tick).toFixed(tickDec);
            const qfmt = (v: number) => venue === "linear" ? String(Math.max(0.001, Math.floor(v * 1000) / 1000)) : String(+v.toFixed(6));
            const placeLimit = async (side: string, qty: string, price: string) => {
              if (cat === "spot" && side === "Sell") {
                const bPath = "/v5/account/wallet-balance", bQuery = "accountType=UNIFIED";
                const bH = await bybitHeaders(env, "GET", bPath, bQuery);
                const bR = await fetch(BYBIT_BASE + bPath + "?" + bQuery, { headers: bH });
                const bJ = (await bR.json()) as any;
                const btc = +(bJ.result?.list?.[0]?.coin ?? []).find((c: any) => c.coin === "BTC")?.walletBalance ?? 0;
                if (btc < +qty) return { retCode: -1, retMsg: "insufficient BTC inventory for spot short" };
              }
              const path = "/v5/order/create";
              const body: any = { category: cat, symbol, side, orderType: "Limit", qty, price, timeInForce: "GTC" };
              if (venue === "linear") body.positionIdx = 0;
              const bodyStr = JSON.stringify(body);
              const headers = await bybitHeaders(env, "POST", path, bodyStr);
              const res = await fetch(BYBIT_BASE + path, { method: "POST", headers: { ...headers, "Content-Type": "application/json" }, body: bodyStr });
              return (await res.json()) as { retCode: number; retMsg: string; result?: { orderId?: string } };
            };
            const cancelAll = async () => {
              const path = "/v5/order/cancel-all";
              const bodyStr = JSON.stringify({ category: cat, symbol });
              const headers = await bybitHeaders(env, "POST", path, bodyStr);
              await fetch(BYBIT_BASE + path, { method: "POST", headers: { ...headers, "Content-Type": "application/json" }, body: bodyStr }).catch(() => null);
            };
            const closeMarket = async (qty: number) => {
              const path = "/v5/order/create";
              const side = direction === "long" ? "Sell" : "Buy";
              const body: any = { category: cat, symbol, side, orderType: "Market", qty: qfmt(qty) };
              if (venue === "linear") { body.positionIdx = 0; body.reduceOnly = true; }
              else if (side === "Buy") { body.marketUnit = "baseCoin"; }
              const bodyStr = JSON.stringify(body);
              const headers = await bybitHeaders(env, "POST", path, bodyStr);
              const res = await fetch(BYBIT_BASE + path, { method: "POST", headers: { ...headers, "Content-Type": "application/json" }, body: bodyStr });
              return (await res.json()) as { retCode: number; retMsg: string };
            };
            const hist = async () => {
              const path = "/v5/order/history";
              const query = `category=${cat}&symbol=${symbol}&limit=50`;
              const headers = await bybitHeaders(env, "GET", path, query);
              const res = await fetch(BYBIT_BASE + path + "?" + query, { headers });
              const j = (await res.json()) as { result?: { list?: any[] } };
              return j.result?.list ?? [];
            };
            let action = "HOLD", reason = "";
            if (st.status === "COOLDOWN") {
              if (now < st.cooldownUntil) reason = "cooldown after pull-up reset";
              else st.status = "IDLE";
            }
            if (st.status === "CLOSED") { st.status = "IDLE"; st.doses = []; st.qty = 0; st.avg = 0; }
            if (st.status === "IDLE") {
              const signal = direction === "long"
                ? (addDirection === "up" ? (green && roc > 0 && adx <= 30 && rsi < 75 && vols[vols.length - 1] >= volMA) : (green && !prevGreen && rsi > rsiPrev && adx <= 30))
                : (rsi >= 60 && mid >= ema50 * 1.005 && adx <= 30 && vols[vols.length - 1] >= volMA);
              if (signal) {
                const doseUsd = total * VOL[0];
                const side = direction === "long" ? "Buy" : "Sell";
                st.doses = [];
                let armOk = true, armMsg = "";
                for (let k = 0; k < 4; k++) {
                  const lvl = mid * (1 + (sign * OFF[k]) / 100);
                  const usd = total * VOL[k];
                  const j = await placeLimit(side, qfmt(usd / lvl), px(lvl));
                  if (j.retCode === 0) st.doses.push({ n: k + 1, orderId: j.result?.orderId, price: lvl, qty: +qfmt(usd / lvl), usd, filled: false });
                  else { armOk = false; armMsg = j.retMsg; break; }
                  await sleep(300);
                }
                if (armOk && st.doses.length === 4) {
                  st.status = "ARMED"; st.entry = mid; st.armedAt = now; st.venue = venue; st.direction = direction; st.addDirection = addDirection;
                  action = "ARM_GRID"; reason = "full ladder placed: 5/10/20/65% at 0/2/4/7%";
                } else { await cancelAll(); st.doses = []; reason = "arm failed: " + armMsg; }
              } else reason = "no entry signal";
            } else if (st.status === "ARMED" || st.status === "IN_POSITION") {
              const hl = await hist();
              for (const d of st.doses) {
                const o = hl.find((x: any) => x.orderId === d.orderId);
                if (o && o.orderStatus === "Filled") { d.filled = true; d.execPrice = +o.avgPrice; d.execQty = +o.cumExecQty; }
              }
              const filled = st.doses.filter((d: any) => d.filled);
              st.qty = filled.reduce((a: number, d: any) => a + d.execQty, 0);
              st.avg = st.qty > 0 ? filled.reduce((a: number, d: any) => a + d.execQty * d.execPrice, 0) / st.qty : 0;
              if (st.status === "ARMED") {
                if (filled.length === 0) {
                  const movedProfit = direction === "long" ? mid <= st.entry * (1 - pullPct / 100) : mid >= st.entry * (1 + pullPct / 100);
                  if (movedProfit) {
                    await cancelAll();
                    st.status = "COOLDOWN"; st.cooldownUntil = now + 45 * 60 * 1000; st.doses = [];
                    action = "RESET_PULLUP"; reason = "price moved 1% toward profit, first order unfilled";
                  } else reason = "waiting first fill";
                } else { st.status = "IN_POSITION"; reason = "first dose filled"; }
              }
              if (st.status === "IN_POSITION") {
                const tpHit = direction === "long" ? mid >= st.avg * (1 + tpPct / 100) : mid <= st.avg * (1 - tpPct / 100);
                const slHit = direction === "long" ? mid <= st.avg * (1 - slPct / 100) : mid >= st.avg * (1 + slPct / 100);
                const timeHit = now - st.armedAt > 24 * 3600 * 1000;
                const adxRun = adx > 35;
                if (tpHit || slHit || timeHit || adxRun) {
                  await cancelAll();
                  const j = await closeMarket(st.qty);
                  const pnl = (direction === "long" ? 1 : -1) * (mid - st.avg) * st.qty;
                  st.realized += pnl; st.status = "CLOSED";
                  action = tpHit ? "CLOSE_TP" : slHit ? "CLOSE_SL" : timeHit ? "CLOSE_TIME" : "CLOSE_ADX";
                  reason = `exit ${action}, pnl≈${pnl.toFixed(2)}, close retCode=${j.retCode}`;
                } else {
                  const filterOk = adx <= 30 && (sign > 0 ? roc > 0 : roc < 0);
                  const unfilled = st.doses.filter((d: any) => !d.filled);
                  if (!filterOk && unfilled.length > 0 && st.qty > 0) {
                    await cancelAll();
                    for (const d of unfilled) d.cancelledByFilter = true;
                    action = "GUARD_CANCEL"; reason = "ROC/ADX breach: unfilled safety orders cancelled";
                  } else if (filterOk && st.doses.some((d: any) => d.cancelledByFilter)) {
                    const side = direction === "long" ? "Buy" : "Sell";
                    for (const d of st.doses.filter((x: any) => x.cancelledByFilter)) {
                      const j = await placeLimit(side, qfmt(d.usd / d.price), px(d.price));
                      if (j.retCode === 0) { d.orderId = j.result?.orderId; d.cancelledByFilter = false; }
                      await sleep(300);
                    }
                    action = "GUARD_RESTORE"; reason = "filter ok: safety orders restored";
                  } else reason = filterOk ? "ladder live, managing exit" : "filter breach, waiting recovery";
                }
              }
            }
            st.updatedAt = new Date().toISOString();
            await env.SKILLS.put("grid-state", JSON.stringify(st));
            this.progress("grid", `[${stepNum}/${totalSteps}] ${st.status} ${action} mid=${mid.toFixed(1)} rsi=${rsi.toFixed(1)} adx=${adx.toFixed(1)} roc=${roc.toFixed(2)} qty=${st.qty.toFixed(6)}`, "done");
            return { step: stepNum, status: st.status, action, reason, mid: +mid.toFixed(2), rsi: +rsi.toFixed(2), adx: +adx.toFixed(2), roc: +roc.toFixed(2), doses: st.doses.length, filled: st.doses.filter((d: any) => d.filled).length, qty: +st.qty.toFixed(8), avg: +st.avg.toFixed(2), realized: +st.realized.toFixed(4) };
          },
        }),

        // ── Worker 16: главный скальпер — один шаг стратегии ──
        scalpStep: tool({
          description: "Execute ONE step of the scalping strategy. Call repeatedly in a loop for a full session. Algorithm is hardcoded and deterministic.",
          inputSchema: z.object({
            symbol: z.string().default("BTCUSDT"),
            stepNum: z.number().int().describe("Current step number (1..N)"),
            totalSteps: z.number().int(),
            baselineBtc: z.number().describe("REQUIRED: BTC wallet balance at session start. Spot positions tracked as delta from this."),
          }),
          execute: async ({ symbol, stepNum, totalSteps, baselineBtc }) => {
            this.progress("scalp", `[${stepNum}/${totalSteps}] Анализирую ${symbol}…`, "start");

            // 1. Свечи (30 шт × 5 минут)
            await sleep(100);
            const kRes = await fetch(`${BYBIT_BASE}/v5/market/kline?category=spot&symbol=${symbol}&interval=5&limit=30`);
            const kJson = (await kRes.json()) as { result?: { list?: string[][] } };
            const rows = kJson.result?.list ?? [];
            if (rows.length < 22) {
              return { step: stepNum, action: "SKIP", reason: "not enough klines" };
            }
            // rows: newest-first; reverse → oldest-first
            const closes = rows.slice().reverse().map((r) => parseFloat(r[4])).filter((v) => !isNaN(v));

            // 2. Индикаторы
            const ema9 = calcEMA(closes, 9);
            const ema21 = calcEMA(closes, 21);
            const rsi14 = calcRSI(closes, 14);
            const lastClose = closes[closes.length - 1];

            // 3. Позиция
            await sleep(300);
            const posPath = "/v5/position/list";
            const posQuery = `category=spot&symbol=${symbol}`;
            const posHeaders = await bybitHeaders(env, "GET", posPath, posQuery);
            const posRes = await fetch(BYBIT_BASE + posPath + "?" + posQuery, { headers: posHeaders });
            const posJson = (await posRes.json()) as { result?: { list?: any[] } };
            const pos = (posJson.result?.list ?? []).find((p: any) => p.symbol === symbol);
            let posSize = parseFloat(pos?.size ?? "0");
            // SPOT: /v5/position/list пуст — позиция = дельта баланса BTC от baselineBtc
            if (baselineBtc !== undefined) {
              await sleep(300);
              const bPath = "/v5/account/wallet-balance";
              const bQuery = "accountType=UNIFIED";
              const bHeaders = await bybitHeaders(env, "GET", bPath, bQuery);
              const bRes = await fetch(BYBIT_BASE + bPath + "?" + bQuery, { headers: bHeaders });
              const bJson = (await bRes.json()) as { result?: { list?: Array<{ coin?: Array<{ coin: string; walletBalance: string }> }> } };
              const coins = bJson.result?.list?.[0]?.coin ?? [];
              const btcBal = parseFloat(coins.find((c) => c.coin === "BTC")?.walletBalance ?? "0");
              posSize = Math.max(0, +(btcBal - baselineBtc).toFixed(8));
            }
            const hasPosition = posSize > 0.0000001;

            // 4. Решение (детерминированное)
            let action = "SKIP";
            let reason = "";
            const emaLong = ema9 > ema21;
            const rsiHot = rsi14 > 70;
            const rsiCold = rsi14 < 30;

            if (!hasPosition && emaLong && !rsiHot) {
              action = "BUY";
              reason = `EMA9>${`EMA21`} and RSI<70`;
            } else if (hasPosition && (!emaLong || rsiHot)) {
              action = "SELL";
              reason = !emaLong ? "EMA crossover down" : "RSI>70";
            } else {
              reason = hasPosition ? "holding, no exit signal" : "no entry signal";
            }

            this.progress("scalp", `[${stepNum}] EMA9=${ema9.toFixed(1)} EMA21=${ema21.toFixed(1)} RSI=${rsi14.toFixed(1)} pos=${posSize} → ${action}`, "done");

            return {
              step: stepNum,
              symbol,
              lastClose, ema9: +ema9.toFixed(2), ema21: +ema21.toFixed(2), rsi: +rsi14.toFixed(2),
              hasPosition, posSize,
              action, reason,
            };
          },
        }),
      },
      stopWhen: stepCountIs(40),
    });

    return result.toUIMessageStreamResponse();
  }
}

export default {
  async fetch(request: Request, env: Env) {
    const url = new URL(request.url);
    
    // GET /download?id=... — отдаёт PDF из KV
    if (request.method === "GET" && url.pathname === "/download") {
      const pdfId = url.searchParams.get("id");
      
      if (!pdfId) {
        return new Response(JSON.stringify({ error: "Missing id parameter" }), {
          status: 400,
          headers: { "Content-Type": "application/json" },
        });
      }
      
      try {
        const pdfBytes = await env.PDF_STORE.get(pdfId, "arrayBuffer");
        
        if (!pdfBytes) {
          return new Response(JSON.stringify({ error: "PDF not found or expired", id: pdfId }), {
            status: 404,
            headers: { "Content-Type": "application/json" },
          });
        }
        
        const filename = pdfId.replace("pdf-", "presentation-") + ".pdf";
        
        return new Response(pdfBytes, {
          headers: {
            "Content-Type": "application/pdf",
            "Content-Disposition": `attachment; filename="${filename}"`,
            "Cache-Control": "public, max-age=3600",
          },
        });
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        return new Response(JSON.stringify({ error: "Download failed", details: msg }), {
          status: 500,
          headers: { "Content-Type": "application/json" },
        });
      }
    }
    
    // Всё остальное — в агент
    return (
      (await routeAgentRequest(request, env)) ||
      new Response("Not found", { status: 404 })
    );
  },
} satisfies ExportedHandler<Env>;
