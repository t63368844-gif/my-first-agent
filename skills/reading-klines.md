---
name: reading-klines
description: Интерпретация свечей OHLC с Bybit
api_version: v5
---
# Reading Klines

## Формат свечи (из /v5/market/kline)
Каждая свеча = массив строк:
[startTime, open, high, low, close, volume, turnover, confirm]

- startTime: Unix ms
- open/high/low/close: цены в USDT
- volume: количество base coin
- turnover: оборот в quote coin (USDT)
- confirm: "1" если свеча закрыта, "0" если текущая

## Важно для стратегии
- Использовать только ЗАКРЫТЫЕ свечи (confirm="1")
- Текущая незакрытая свеча даёт ложные сигналы
- getKlines возвращает newest-first — нужно reverse для расчётов

## Типичные значения BTC
- 5-минутные колебания: 0.1%–0.5%
- Волатильность: выше на открытии US-сессии (16:00 UTC)
