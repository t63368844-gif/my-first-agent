---
name: indicators-math
description: Математические формулы RSI и EMA (реализованы в коде, не в LLM)
api_version: v5
---
# Indicators Math (реализация в TypeScript)

## EMA (Exponential Moving Average)
```
k = 2 / (period + 1)
EMA[t] = close[t] * k + EMA[t-1] * (1 - k)
EMA[0] = SMA первых period свечей
```

Для period=9: k = 0.2
Для period=21: k ≈ 0.091

## RSI (Relative Strength Index, period=14)
```
change = close[t] - close[t-1]
gain = max(change, 0)
loss = max(-change, 0)
avg_gain[t] = (avg_gain[t-1] * 13 + gain) / 14
avg_loss[t] = (avg_loss[t-1] * 13 + loss) / 14
RS = avg_gain / avg_loss
RSI = 100 - (100 / (1 + RS))
```

Интерпретация:
- RSI > 70: перекуплено (сигнал на продажу)
- RSI < 30: перепродано (сигнал на покупку)
- 30-70: нейтральная зона

## Почему это в коде, а не в LLM
- LLM может галлюцинировать числа
- Код считает точно и детерминированно
- Инструменты calculateEMA/calculateRSI возвращают float, не текст
