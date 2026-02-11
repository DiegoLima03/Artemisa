from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from typing import Optional
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from contextlib import asynccontextmanager
import market_data
import database
import pandas as pd # Necesario para manejar posibles DataFrames vacíos


def _safe_ter(value, default: float = 1.50) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


class CatalogFundIn(BaseModel):
    ticker: Optional[str] = None
    data_symbol: str | None = None
    name: str = Field(..., min_length=1)
    isin: str = Field(..., min_length=3)
    category: str = Field(..., min_length=1)
    is_available: bool = False
    ter: float | None = None

# ---------------------------------------------------------
# 1. FUNCIÓN DE ACTUALIZACIÓN (EL ROBOT INTELIGENTE)
# ---------------------------------------------------------
async def update_market_data_job():
    print("⏰ [CRON] Iniciando actualización de datos (Modo Incremental)...")

    assets = database.get_assets()
    if not assets:
        print("⚠️  Tabla assets sin registros. No hay fondos para procesar.")
        return

    for item in assets:
        ticker = item["ticker"]
        
        try:
            name = item.get("name")
            isin = item.get("isin")
            if not name or not isin:
                print(f"   ⚠️ {ticker}: registro incompleto en assets (name/isin). Se omite.")
                continue

            # 1. Asegurar registro en BD
            database.create_asset_if_missing(item)

            # 2. Descarga Incremental
            last_date = database.get_last_nav_date(ticker)
            data_symbol = (
                item.get("data_symbol")
                or item.get("symbol")
                or item.get("isin")
                or ticker
            )
            new_data = market_data.fetch_market_data(data_symbol, last_date)
            if new_data:
                database.save_nav_history(ticker, new_data)
                print(f"   💾 {ticker}: +{len(new_data)} datos.")
            
            # 3. Leer Histórico
            df = database.get_price_dataframe(ticker)
            if df.empty: continue

            # 4. Calcular Métricas Básicas (Retorno y Volatilidad)
            metrics = market_data.calculate_metrics_from_df(df)
            
            if metrics:
                # -------------------------------------------------------
                # 🧪 APLICACIÓN DE LA FÓRMULA DE INGENIERÍA INVERSA
                # Puntuación = 2.35 + (0.14*S12) + (0.20*S3) + (1.25*S5) - (0.10*TER)
                # -------------------------------------------------------
                
                # A. Obtener componentes (Sharpe = Rentabilidad / Volatilidad)
                # Protegemos división por cero
                s12 = metrics['r_12m'] / metrics['v_12m'] if metrics['v_12m'] > 0 else 0
                s3 = metrics['r_3y'] / metrics['v_3y'] if metrics['v_3y'] > 0 else 0
                s5 = metrics['r_5y'] / metrics['v_5y'] if metrics['v_5y'] > 0 else 0
                
                # B. Obtener TER (Gastos) del diccionario, default 1.50 si se te olvida ponerlo
                ter = _safe_ter(item.get("ter"))

                # C. La Ecuación Exacta
                # Nota: Si S5 es 0 (fondo joven), la nota bajará mucho, lo cual es correcto según tu modelo.
                raw_score = 2.35 + (0.14 * s12) + (0.20 * s3) + (1.25 * s5) - (0.10 * ter)
                
                # D. "Techo" manual por volatilidad extrema (Opcional según tu excel)
                # Si la volatilidad a 1 año supera el 25%, penalizamos o limitamos nota
                if metrics['v_12m'] > 25:
                    raw_score = min(raw_score, 6.0)

                final_score = round(raw_score, 2)

                # Preparar registro
                category = item.get("category") or item.get("cat")
                is_available = item.get("is_available", item.get("my", False))

                if not category:
                    print(f"   ⚠️ {ticker}: sin categoría configurada. Se omite.")
                    continue

                fund_record = {
                    "isin": item["isin"],
                    "name": item["name"],
                    "ticker": item["ticker"],
                    "category": category,
                    "is_available": is_available,
                    "r_12m": metrics['r_12m'], "v_12m": metrics['v_12m'],
                    "r_3y": metrics['r_3y'], "v_3y": metrics['v_3y'],
                    "r_5y": metrics['r_5y'], "v_5y": metrics['v_5y'],
                    "proprietary_score": final_score # <--- Aquí va la Nota Final
                }
                
                database.upsert_fund_data(fund_record)
                print(f"   ✅ {item['name']} -> Nota: {final_score}")
        
        except Exception as e:
            print(f"   ❌ Error {ticker}: {e}")
    
    print("🏁 Actualización completada.")

# ... (RESTO DEL CÓDIGO LIFESPAN Y APP IGUAL QUE ANTES) ...
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Arrancando Artemisa v3.0 (Algoritmo Eficiencia Ponderada)...")
    scheduler = AsyncIOScheduler()
    scheduler.add_job(update_market_data_job, 'interval', hours=6)
    scheduler.add_job(update_market_data_job, 'date') 
    scheduler.start()
    yield
    scheduler.shutdown()

app = FastAPI(title="Artemisa Engine", lifespan=lifespan)

@app.get("/api/funds")
async def get_funds(category: Optional[str] = None):
    funds = database.get_funds_by_category(category)
    # Ordenar por nota descendente
    funds.sort(key=lambda x: x.get('proprietary_score', 0), reverse=True)
    # Asignar ranking numérico
    for i, fund in enumerate(funds):
        fund['ranking'] = i + 1
    return funds

@app.get("/")
async def read_index():
    return FileResponse('static/index.html')

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.post("/api/catalog")
async def create_catalog_entry(payload: CatalogFundIn):
    catalog_data = payload.dict()
    # Normalizar valores
    catalog_data["name"] = catalog_data["name"].strip()
    catalog_data["isin"] = catalog_data["isin"].strip()
    catalog_data["category"] = catalog_data["category"].strip()
    input_ticker = (catalog_data.get("ticker") or "").strip()
    catalog_data["ticker"] = input_ticker or catalog_data["name"]
    if catalog_data.get("data_symbol"):
        catalog_data["data_symbol"] = catalog_data["data_symbol"].strip()

    existing_asset = database.get_asset_by_isin(catalog_data["isin"])
    if existing_asset and existing_asset.get("ticker"):
        catalog_data["ticker"] = existing_asset["ticker"]

    placeholder_created = database.seed_placeholder_metrics(catalog_data)
    if not placeholder_created:
        raise HTTPException(status_code=500, detail="No se pudo registrar el fondo en Supabase.")

    candidate_identifiers = []
    if catalog_data.get("data_symbol"):
        candidate_identifiers.append(catalog_data["data_symbol"])
    if catalog_data.get("isin"):
        candidate_identifiers.append(catalog_data["isin"])
    candidate_identifiers.append(catalog_data["ticker"])

    tried_identifiers = []
    history_rows = []
    used_identifier = None

    for candidate in candidate_identifiers:
        clean_candidate = (candidate or "").strip()
        if not clean_candidate:
            continue
        normalized_key = clean_candidate.upper()
        if normalized_key in tried_identifiers:
            continue
        tried_identifiers.append(normalized_key)

        history_rows = market_data.fetch_market_data(clean_candidate, last_date=None)
        if history_rows:
            used_identifier = clean_candidate
            break

    if not history_rows or not used_identifier:
        # Si Morningstar no devuelve datos pero ya tenemos histórico local,
        # seguimos para calcular métricas y no bloquear el alta.
        price_df = database.get_price_dataframe(catalog_data["ticker"])
        if price_df.empty:
            readable_identifiers = ", ".join(tried_identifiers) or "ninguno"
            raise HTTPException(
                status_code=502,
                detail=(
                    "El fondo se guardó, pero Morningstar no devolvió históricos para ninguno "
                    f"de los identificadores probados ({readable_identifiers})."
                ),
            )
    else:
        catalog_data["data_symbol"] = used_identifier.strip().upper()
        database.create_asset_if_missing(catalog_data)
        if not database.save_nav_history(catalog_data["ticker"], history_rows):
            raise HTTPException(status_code=500, detail="Error guardando el histórico descargado.")
        price_df = database.get_price_dataframe(catalog_data["ticker"])

    if price_df.empty:
        raise HTTPException(
            status_code=500,
            detail="No se pudo construir el histórico local para calcular métricas."
        )

    metrics = market_data.calculate_metrics_from_df(price_df)
    if not metrics:
        raise HTTPException(status_code=500, detail="No se pudieron calcular métricas con el histórico descargado.")

    s12 = metrics['r_12m'] / metrics['v_12m'] if metrics['v_12m'] > 0 else 0
    s3 = metrics['r_3y'] / metrics['v_3y'] if metrics['v_3y'] > 0 else 0
    s5 = metrics['r_5y'] / metrics['v_5y'] if metrics['v_5y'] > 0 else 0
    ter = _safe_ter(catalog_data.get("ter"))
    raw_score = 2.35 + (0.14 * s12) + (0.20 * s3) + (1.25 * s5) - (0.10 * ter)
    if metrics['v_12m'] > 25:
        raw_score = min(raw_score, 6.0)
    final_score = round(raw_score, 2)

    fund_record = {
        "isin": catalog_data["isin"],
        "name": catalog_data["name"],
        "ticker": catalog_data["ticker"],
        "category": catalog_data["category"],
        "is_available": catalog_data.get("is_available", False),
        "data_symbol": catalog_data.get("data_symbol"),
        "ter": catalog_data.get("ter"),
        "r_12m": metrics['r_12m'], "v_12m": metrics['v_12m'],
        "r_3y": metrics['r_3y'], "v_3y": metrics['v_3y'],
        "r_5y": metrics['r_5y'], "v_5y": metrics['v_5y'],
        "proprietary_score": final_score,
    }
    database.upsert_fund_data(fund_record)

    if history_rows and catalog_data.get("data_symbol"):
        message = (
            f"Fondo guardado y sincronizado. Se descargaron {len(history_rows)} precios usando "
            f"el identificador «{catalog_data['data_symbol']}». Nota calculada: {final_score}."
        )
    else:
        message = (
            "Fondo guardado. No hubo descarga nueva desde Morningstar, "
            f"pero se calcularon métricas con el histórico local. Nota: {final_score}."
        )
    return {"status": "ok", "placeholder_metrics": placeholder_created, "message": message}

@app.get("/api/catalog/categories")
async def list_catalog_categories():
    categories = database.get_asset_categories()
    if not categories:
        # Devolver fallback mínimo para no romper la UI
        fallback = [
            {"id": "rv_world", "label": "Renta Variable Mundial"},
            {"id": "rv_usa", "label": "Renta Variable USA"},
        ]
        return fallback
    return categories