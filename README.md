# cryptonomics

Personal BTC spot trading system for Binance.US.

## The strategy

Two rules, each on four timeframes (4h, 8h, 12h, daily), DI length 38 and ADX
smoothing 9. Every rule-and-timeframe pair is a "sleeve" with an equal share of
the money (8 x 12.5%) and its own cash and BTC:

- **DI crossover:** buy when DI+ crosses above DI-, sell when it crosses back below.
- **ADX-14 trigger:** buy when ADX rises through 14 with DI+ on top, sell when
  DI+ crosses below DI-.

Spot only: each sleeve is either in BTC or in cash.

**Bear filter (halving cycle):** days 540-910 after each halving have held the
post-top bear market in every cycle so far (2018, 2022, 2025-26). In that window
the bot takes no new longs and exits open ones (`BOT_BEAR_FILTER=halving`; next
window about Oct 2029 - Oct 2030). Tested in `bench/regime_study.py`: about 99%
a year with a 30% worst drawdown versus 91% / 39% without it. The dashboard's
Market Regime panel shows the cycle position, the bull/bear call and price
against the 200-day, 50-week and 20/21-week averages.

Tested on BTC 2016 -> Oct 2025 (`bench/strategy_scan.py`, `di_timeframes.py`,
`adx14.py`, `adx_hybrid.py`). The DI crossover alone returned about 92% a year
with a 39% worst drawdown; the 50/50 blend with the ADX trigger about 77% a year
with a 32% worst drawdown: the same return for the risk, it never fell more than
35% within any two-year window, and it held up better in choppy and falling
markets. It gives up growth in strong bull runs.

## The bot

    pip install -r requirements.txt
    cp .env.example .env            # paper mode by default
    python -m bot.run once          # evaluate the latest closed candles and act
    python -m bot.run loop          # keep running: 5 minutes past every hour
    python -m bot.run web           # dashboard app at http://127.0.0.1:8080
    python -m bot.run status
    python -m bot.run manual-buy 2000     # buy $2,000 of BTC by hand ("all" = all the cash); maker-only:
                                          # posts at the best bid, no spread, 0% fee, up to 30 min (--wait N, --now)
    python -m bot.run manual-sell         # sell the manual position, cash goes back to the sleeves
    python -m bot.run manual-stop 62000   # sell it if a 1h candle closes below 62,000 ("off" removes)
    python -m bot.run manual-handover     # hand the manual BTC to the sleeves: each takes its share at its next
                                          # buy signal (no order) and then sells on its own sell signal ("off" undoes)
    python -m bot.run manual-buy-trigger 59600 --stop 58600   # buy when a 5m candle closes above (breakout)
    python -m bot.run manual-buy-trigger 59200 --stop 58200   # buy when price dips to (below the market)
                                          # both set: first to fire buys, cancels the other; "off" removes

- **Paper mode** (default) simulates orders against the live Binance.US order
  book, starting with `BOT_PAPER_START_USD` split equally between the sleeves.
- **Timeframes:** `BOT_TIMEFRAMES` (default `4h,8h,12h,1d`).
- **Sleeve funding:** on its first live run each sleeve gets its equal share of
  the account's free quote balance; from then on it only spends its own cash
  and only sells BTC it bought itself.
- **Orders** are maker-only limit orders at the best bid/ask (0% fee, no
  spread paid), re-posted when the market moves away. After
  `BOT_MAKER_TIMEOUT_MIN` (default 10) the remainder crosses the spread (0.02%
  fee, capped at `BOT_MAX_SLIPPAGE`) unless `BOT_TAKER_FALLBACK=false`.
- **Starting mid-trend:** with `BOT_JOIN_OPEN_TREND=false` (default) the bot
  won't buy into a trend that is already running; it waits for the next fresh
  cross up.
- **Alerts** by email (`BOT_ALERT_EMAIL` plus an SMTP login; Gmail needs an
  app password) and/or the free ntfy phone app (`BOT_NTFY_TOPIC`, a hard-to-guess
  topic). Test with `python -m bot.run alert-test`. You get an alert for every buy and sell, a signal that didn't fill, a
  sleeve error or kill-switch skip (once, not every hour), and a change in the
  market-regime call.
- **Tracked shorts** (`BOT_SHORT_TRACKER=on`, default): records what a Coinbase
  BTC futures short of `BOT_SHORT_CONTRACTS` x 0.01 BTC would do under the
  "8h + 4h agree" rule (short while the 4h and 8h both have DI- on top, closed when
  the 4h DI+ crosses back above DI-; `bench/mtf_switch.py`). No orders: it marks
  the short every hour with estimated fees and funding, alerts on open / close,
  and shows on the dashboard and in `status`.
- **Manual position** (practice or live): `manual-buy <dollars>` borrows that much
  cash from the sleeves sitting in cash (in proportion to their cash) and buys BTC
  against the live book. The rules never sell it; `manual-sell` sells it and hands
  the cash back in the same proportions. It counts in the account total and shows
  as its own card on the dashboard.
- **Client accounts (paper):** `client-add "Full Name" 250000` creates a separately
  managed simulated account (its own folder, database, sleeves and trades under
  `data/clients/<id>/`; nothing is pooled) and prints the client's portal login.
  `client-list` shows them all; `client-password <id>` resets a login. Clients log
  in to the dashboard address with their id and password and see only their
  investor portal: value, gains by period, BTC equivalent, allocation, chart,
  trades and printable monthly statements. The dashboard's Clients tab lists every
  account. The main kill switch stops client trading too.
- **Fixed stop** (`BOT_STOP_PCT`, default 8%): a sleeve sells if a 1-hour candle
  closes 8% under its entry, then waits for its next fresh signal. It uses candle
  closes, not wicks, and the sell is the usual capped limit order, so a flash crash
  can't stop it out at the bottom of a wick (`bench/trail_stops.py`: tighter or
  trailing stops cut the winners and cost far more than they saved).
- **Price guard** (`BOT_PRICE_GUARD`, default 10%): if the live price is that far
  from the last hourly close (a broken order book), the bot trades nothing that
  hour and sends an alert.
- **Kill switch:** `touch data/STOP` blocks all new orders; delete it to resume.
- **Dashboard app:** overview (account vs. holding BTC, sleeves with DI gauges and
  candle-close countdowns, performance), charts (candles / Heikin Ashi, zoom and
  scroll back through history, resizable and full-screen panes, your MA/EMA set,
  volume, Bollinger, DI/ADX, RSI, MACD, Stochastic, ATR, horizontal / trend /
  Fibonacci / measure tools; click a drawing to move it, drag its end points,
  change color / thickness / style, extend it, lock it or delete it), a watchlist
  of Binance.US coins and US stocks scored with the bot's DI rule, trades with
  CSV export, activity, and trade alerts.
- **US stocks** (watchlist and charts only; the bot trades BTC): type a ticker
  such as `AAPL` in the watchlist (`$COIN` when a ticker is also a coin). Prices
  come from Yahoo Finance's public chart data, no key needed, regular hours only
  and a few minutes delayed. The DI read uses 1h / 4h / 1d / 1w; 3h-12h stock
  candles are built within each trading day (4h = 9:30-13:30 and 13:30-16:00 New
  York), and intraday history goes back about 60 days (15m) or 2 years (1h).
- Everything is recorded in `data/bot_paper.sqlite` or `data/bot_live.sqlite` (tagged by sleeve)
  and shown on the dashboard. Paper and live never share balances or trades.

### Going live

1. Create a Binance.US API key with **trading enabled, withdrawals disabled,
   and restricted to your server's IP address**.
2. Fund the account with the quote asset (USDT for `BTCUSDT`; or set
   `BOT_SYMBOL=BTCUSD` and `BOT_QUOTE=USD` to trade dollars directly).
3. In `.env`: `BOT_MODE=live`, the two keys, and a small `BOT_MAX_ORDER_USD`
   for the first trades.
4. Run on an always-on machine (a small VPS works). `deploy/` has systemd
   units for the loop and the dashboard. Set `DASHBOARD_PASSWORD` before
   exposing the dashboard beyond localhost, and put it behind HTTPS.

The bot only manages BTC it bought itself: a sell never exceeds what that
sleeve holds.

### Tests

    python -m unittest discover -s tests -t . -v

## Rule test bench

    python bench/run.py --since 2021-01-01            # 1-hour candles
    python bench/run.py --interval 1d --since 2021-01-01
    python bench/run.py --refresh                     # re-download candles
    python bench/exits.py                             # exit comparison
    python bench/exit_study.py                        # exit probability study
    python bench/di_sweep.py                          # DI length sweep + walk-forward
    python bench/short_term.py                        # 3m-1h crossovers under three cost models
    python bench/dip_buy.py                           # short-timeframe dip buying
    python bench/strategy_scan.py                     # 8 strategy families x 7 timeframes
    python bench/di_timeframes.py                     # DI cross across timeframes + ensemble
    python bench/ema_cross.py                         # EMA 8/13 cross, long / short, 15m-1d
    python bench/short_hedge.py                       # 10% short instead of cash after a sell
    python bench/mtf_switch.py                        # long/short: 4h vs 8h entry with 4h exit
    python bench/adx_plus.py                          # ADX add-ons (RSI, CHOP, ER, exits) + long/short BTC stacking
    python bench/trail_stops.py                       # trailing / fixed stops on longs and shorts
    python bench/swing_match.py                       # which rules come closest to ideal swing entries / exits

- `bench/data.py` downloads and caches Binance.US and Coinbase candles in `data/`.
- `bench/indicators.py` has EMA, SMA and ADX/DI matching TradingView.
- `bench/rules.py`, `bench/mtf.py` and `bench/exits.py` hold the rule sets tested.
- `bench/backtest.py` acts on each closed candle and fills at the next open,
  charging 0.02% fee + 0.02% slippage per side.
