import mstarpy as ms
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

DEFAULT_LOOKBACK_DAYS = 365 * 10
FULL_HISTORY_START = datetime(1900, 1, 1)


def _format_nav_rows(rows, start_date):
    formatted = []
    for row in rows:
        date_value = row.get("date")
        nav_value = row.get("nav") or row.get("value")
        if not date_value or nav_value is None:
            continue
        try:
            if isinstance(date_value, datetime):
                dt = date_value
            else:
                dt = datetime.strptime(str(date_value)[:10], "%Y-%m-%d")
        except ValueError:
            continue

        if start_date and dt.date() < start_date.date():
            continue

        try:
            close_value = round(float(nav_value), 6)
        except (ValueError, TypeError):
            continue

        formatted.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "close": close_value,
            }
        )
    formatted.sort(key=lambda item: item["date"])
    return formatted


def fetch_market_data(symbol, last_date=None):
    """
    Descarga datos históricos del fondo/ETF usando MStarpy.
    - Si no hay last_date (primera vez), usa una ventana por defecto (10 años).
    - Si hay last_date, baja solo lo nuevo a partir del día siguiente.
    """
    try:
        end_date = datetime.utcnow()

        if last_date:
            last = datetime.strptime(last_date, "%Y-%m-%d")
            start_date = last + timedelta(days=1)
            if start_date.date() > end_date.date():
                return []
        else:
            # mstarpy requiere start/end para nav(); usamos una fecha muy antigua
            # para capturar todo el histórico disponible del fondo.
            start_date = FULL_HISTORY_START
            print(f"   [INFO] Bajando historia completa de {symbol}...", end=" ")

        fund_client = ms.Funds(symbol)

        data_rows = []
        # Intento primario: serie NAV diaria
        try:
            nav_rows = fund_client.nav(start_date, end_date)
            data_rows = _format_nav_rows(nav_rows, start_date)
        except Exception:
            data_rows = []

        # Fallback: API de históricos (datos mensuales)
        if not data_rows:
            try:
                history = fund_client.historicalData(version=4)
                graph_data = history.get("graphData", {})
                fallback_rows = graph_data.get("fundNav") or graph_data.get("fundPrice") or []
                data_rows = _format_nav_rows(fallback_rows, start_date)
            except Exception:
                data_rows = []

        return data_rows

    except Exception as e:
        print(f"[ERROR] API MStarpy ({symbol}): {e}")
        return []

def calculate_metrics_from_df(df: pd.DataFrame):
    """
    Calcula rentabilidad y volatilidad siguiendo fórmulas estándar:
    - 1Y: retorno simple.
    - 3Y y 5Y: CAGR (anualizado).
    - Volatilidad: desviación muestral (N-1) anualizada.
    """
    if df.empty:
        return None

    metrics = {}

    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index)

    df = df.sort_index()

    close = df["close"].dropna()
    if close.empty:
        return None

    # Inferimos frecuencia para anualización (diaria/semanal/mensual).
    freq_days = close.index.to_series().diff().dropna().dt.days.median() if len(close) > 1 else 1
    if freq_days <= 3:
        periods_per_year = 252
    elif freq_days <= 10:
        periods_per_year = 52
    else:
        periods_per_year = 12

    horizon_years = {"12m": 1, "3y": 3, "5y": 5}
    price_now = float(close.iloc[-1])
    end_date = close.index[-1]

    def _price_at_or_before(target_date):
        eligible = close.loc[close.index <= target_date]
        if eligible.empty:
            return None
        return float(eligible.iloc[-1])

    for label, years in horizon_years.items():
        target_date = end_date - pd.DateOffset(years=years)
        price_then = _price_at_or_before(target_date)

        if price_then is None or price_then <= 0 or price_now <= 0:
            metrics[f"r_{label}"] = 0.0
        else:
            if years == 1:
                ret = (price_now / price_then) - 1
            else:
                ret = (price_now / price_then) ** (1 / years) - 1
            metrics[f"r_{label}"] = float(round(ret * 100, 2))

        # Volatilidad anualizada sobre la ventana del periodo usando retornos log.
        required_points = int(periods_per_year * years) + 1
        window_prices = close.tail(required_points)
        if len(window_prices) < 3:
            metrics[f"v_{label}"] = 0.0
            continue

        period_returns = np.log(window_prices / window_prices.shift(1)).dropna()
        if len(period_returns) < 2:
            metrics[f"v_{label}"] = 0.0
            continue

        sigma = period_returns.std(ddof=1)
        if pd.isna(sigma):
            metrics[f"v_{label}"] = 0.0
        else:
            vol = sigma * np.sqrt(periods_per_year)
            metrics[f"v_{label}"] = float(round(vol * 100, 2))

    return metrics