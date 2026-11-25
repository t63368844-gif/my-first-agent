---
name: position-management
description: Управление открытыми позициями в скальпинге
api_version: v5
---
# Position Management

## Что такое позиция
- Открытый Buy = Long (держим base coin)
- Open interest по символу (getBybitPosition)
- Average price = средняя цена входа

## Выход из позиции
Три способа (в порядке приоритета):
1. **TP сработал автоматически** → позиция закрыта, ничего делать не нужно
2. **SL сработал автоматически** → позиция закрыта, лог убыток
3. **Сигнал SELL от стратегии** → cancelAllBybitOrders + Market Sell всего остатка

## Проверка позиции
Перед каждым шагом runScalpSession:
- getBybitPosition({symbol})
- Если avgPrice > 0 и size > 0 → есть открытая позиция
- Если size == 0 → позиция закрыта, можно открывать новую

## Ордера "в воздухе"
Limit-ордер может не исполниться сразу. Перед новым сигналом:
- cancelAllBybitOrders({symbol}) отменяет неисполненные
- Это безопасно: TP/SL привязаны к позиции, не к ордеру

## Финальный отчёт PnL
В конце сессии:
- История ордеров: getBybitOrderHistory({symbol})
- Сумма PnL всех закрытых сделок
- Win rate = (wins / total) × 100%
- Max drawdown (максимальный убыток за сессию)


## Reconciliation rule (CRITICAL)
- Position qty is DEFINED as: currentBTC - baselineBtc. Nothing else.
- At session start compare ledger.qty with (balance - baseline):
  if mismatch -> overwrite ledger.qty, warn user, do NOT trust stale ledger.
- NEVER check "is TP open?" via order history (demo history shows closed only).
  Trust ledger.openTpOrderId; if a new TP is needed, placeTakeProfitOrder
  cancels old orders first (built-in).
