import os
import re
from dotenv import load_dotenv
from supabase import create_client, Client
from typing import List, Dict, Any, Optional
import pandas as pd 

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    print("[ERROR] Faltan credenciales en .env")
    exit(1)

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
ASSET_REQUIRED_COLUMNS = {"ticker", "isin", "name", "category", "is_available"}


def _write_assets_with_schema_fallback(write_builder, payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ejecuta un write sobre assets eliminando columnas opcionales no existentes
    en el esquema remoto para evitar errores PGRST204.
    """
    safe_payload = dict(payload)
    dropped_columns = []

    while True:
        try:
            write_builder(safe_payload).execute()
            if dropped_columns:
                print(f"[WARN] assets: columnas omitidas por no existir en esquema: {', '.join(dropped_columns)}")
            return safe_payload
        except Exception as e:
            error_text = str(e)
            missing_col_match = re.search(
                r"Could not find the '([^']+)' column of 'assets' in the schema cache",
                error_text
            )
            if missing_col_match:
                missing_col = missing_col_match.group(1)
                if missing_col in safe_payload and missing_col not in ASSET_REQUIRED_COLUMNS:
                    safe_payload.pop(missing_col, None)
                    dropped_columns.append(missing_col)
                    continue
            raise


def _merge_asset_payload(source: Dict[str, Any]) -> Dict[str, Any]:
    """
    Construye el payload para la tabla assets normalizando campos opcionales.
    """
    record = {
        "ticker": source["ticker"],
        "isin": source["isin"],
        "name": source["name"],
        "category": source.get("category") or source.get("cat"),
        "is_available": source.get("is_available", source.get("my", False))
    }

    for optional_key in ("ter",):
        value = source.get(optional_key)
        if value is not None:
            record[optional_key] = value

    data_symbol = source.get("data_symbol") or source.get("morningstar_code")
    if data_symbol is not None:
        record["data_symbol"] = data_symbol
    return record

# --- FUNCIONES SERIES TEMPORALES ---

def get_last_nav_date(ticker: str):
    """Devuelve la fecha más reciente guardada."""
    try:
        response = supabase.table('nav_history') \
            .select('date') \
            .eq('asset_ticker', ticker) \
            .order('date', desc=True) \
            .limit(1) \
            .execute()
        
        if response.data:
            return response.data[0]['date']
        return None
    except Exception as e:
        print(f"[WARN] Error buscando fecha para {ticker}: {e}")
        return None

def save_nav_history(ticker: str, history_data: List[Dict]):
    try:
        records = []
        for row in history_data:
            records.append({
                "asset_ticker": ticker,
                "date": row['date'],
                "close": row['close']
            })
        
        # Insertamos en lotes de 1000 para no saturar
        batch_size = 1000
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            supabase.table('nav_history').upsert(batch, on_conflict="asset_ticker, date").execute()
            
        return True
    except Exception as e:
        print(f"[ERROR] Error guardando historial de {ticker}: {e}")
        return False

def get_price_dataframe(ticker: str):
    """
    Descarga TODO el historial usando paginación para superar el límite de 1000 filas.
    """
    try:
        all_data = []
        start = 0
        step = 1000 # Tamaño del bloque
        
        # Bucle para traer todos los datos
        while True:
            response = supabase.table('nav_history') \
                .select('date, close') \
                .eq('asset_ticker', ticker) \
                .order('date', desc=True) \
                .range(start, start + step - 1) \
                .execute()
                
            if not response.data:
                break
                
            all_data.extend(response.data)
            
            # Si trajimos menos del límite, es que ya no hay más
            if len(response.data) < step:
                break
                
            start += step
            
        if not all_data:
            return pd.DataFrame()
            
        df = pd.DataFrame(all_data)
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)
        df.sort_index(inplace=True) # Ordenar Antiguo -> Nuevo
        return df

    except Exception as e:
        print(f"[ERROR] Error creando DataFrame para {ticker}: {e}")
        return pd.DataFrame()

# --- FUNCIONES RANKING ---

def upsert_fund_data(fund_data: Dict[str, Any]):
    try:
        asset_record = _merge_asset_payload(fund_data)
        final_ticker = asset_record["ticker"]
        try:
            asset_record = _write_assets_with_schema_fallback(
                lambda p: supabase.table('assets').upsert(p, on_conflict="ticker"),
                asset_record
            )
        except Exception as asset_error:
            error_text = str(asset_error)
            if "assets_isin_key" in error_text and asset_record.get("isin"):
                try:
                    existing = (
                        supabase.table('assets')
                        .select('ticker')
                        .eq('isin', asset_record['isin'])
                        .limit(1)
                        .execute()
                    )
                    if existing.data:
                        final_ticker = existing.data[0]['ticker']
                        asset_record['ticker'] = final_ticker
                        asset_record = _write_assets_with_schema_fallback(
                            lambda p: supabase.table('assets').update(p).eq('ticker', final_ticker),
                            asset_record
                        )
                    else:
                        asset_record = _write_assets_with_schema_fallback(
                            lambda p: supabase.table('assets').update(p).eq('isin', asset_record['isin']),
                            asset_record
                        )
                except Exception as inner_asset_error:
                    print(f"[ERROR] Error ajustando activo por ISIN duplicado: {inner_asset_error}")
                    return False
            else:
                print(f"[ERROR] Error guardando en assets: {asset_error}")
                return False

        fund_data['ticker'] = final_ticker
        asset_record['ticker'] = final_ticker

        metrics_record = {
            "asset_ticker": final_ticker,
            "r_12m": fund_data["r_12m"], "v_12m": fund_data["v_12m"],
            "r_3y": fund_data["r_3y"], "v_3y": fund_data["v_3y"],
            "r_5y": fund_data["r_5y"], "v_5y": fund_data["v_5y"],
            "proprietary_score": fund_data["proprietary_score"],
            "updated_at": "now()"
        }
        supabase.table('market_metrics').upsert(metrics_record, on_conflict="asset_ticker").execute()
        return True
    except Exception as e:
        print(f"[ERROR] Error BD Ranking: {e}")
        return False


def get_assets() -> List[Dict[str, Any]]:
    """
    Devuelve todos los fondos registrados en la tabla assets.
    """
    try:
        response = supabase.table('assets').select('*').execute()
        return response.data or []
    except Exception as e:
        print(f"[ERROR] Error leyendo assets: {e}")
        return []


def get_asset_by_isin(isin: str) -> Optional[Dict[str, Any]]:
    try:
        response = supabase.table('assets').select('*').eq('isin', isin).limit(1).execute()
        if response.data:
            return response.data[0]
        return None
    except Exception as e:
        print(f"[ERROR] Error buscando asset por ISIN {isin}: {e}")
        return None


def seed_placeholder_metrics(fund_data: Dict[str, Any]) -> bool:
    """
    Crea un registro base en assets y market_metrics para que el fondo sea visible
    en la UI antes de que se calculen métricas reales.
    """
    try:
        placeholder_metrics = {
            "ticker": fund_data["ticker"],
            "isin": fund_data["isin"],
            "name": fund_data["name"],
            "category": fund_data.get("category"),
            "is_available": fund_data.get("is_available", False),
            "data_symbol": fund_data.get("data_symbol") or fund_data.get("morningstar_code"),
            "ter": fund_data.get("ter"),
            "r_12m": 0.0,
            "v_12m": 0.0,
            "r_3y": 0.0,
            "v_3y": 0.0,
            "r_5y": 0.0,
            "v_5y": 0.0,
            "proprietary_score": 0.0
        }
        return upsert_fund_data(placeholder_metrics)
    except KeyError as e:
        print(f"[WARN] Datos incompletos, falta {e} para placeholder de métricas: {fund_data}")
    except Exception as e:
        print(f"[WARN] Error creando placeholder de métricas para {fund_data.get('ticker')}: {e}")
    return False


def get_asset_categories() -> List[Dict[str, Any]]:
    """
    Devuelve la lista de categorías disponibles para fondos.
    """
    try:
        response = supabase.table('asset_categories').select('*').order('label').execute()
        return response.data or []
    except Exception as e:
        print(f"[ERROR] Error leyendo asset_categories: {e}")
        return []

def get_funds_by_category(category: str = None):
    try:
        # Join interno: evita filas huérfanas de market_metrics sin assets asociado.
        query = supabase.table('market_metrics').select('*, assets!inner(*)')
        if category:
            query = query.eq('assets.category', category)
        response = query.order('proprietary_score', desc=True).execute()
        
        flat_data = []
        for item in response.data:
            if not item.get('assets'):
                continue
            combined = {**item, **item['assets']}
            del combined['assets']
            flat_data.append(combined)
        return flat_data
    except Exception:
        return []
    
# --- Añadir esto en database.py ---

def ensure_asset_exists(item: Dict[str, Any]):
    """
    Se asegura de que el activo exista en la tabla 'assets' 
    antes de intentar guardar su historial.
    """
    try:
        asset_record = _merge_asset_payload(item)
        # Upsert: Si no existe lo crea, si existe no hace nada malo
        _write_assets_with_schema_fallback(
            lambda p: supabase.table('assets').upsert(p, on_conflict="ticker"),
            asset_record
        )
        return True
    except Exception as e:
        print(f"[ERROR] Error registrando activo {item['ticker']}: {e}")
        return False
    

# --- PEGAR AL FINAL DE database.py ---

def create_asset_if_missing(item: Dict[str, Any]):
    """
    Crea el registro en la tabla 'assets' si no existe.
    Es necesario ejecutar esto ANTES de guardar precios.
    """
    try:
        asset_record = _merge_asset_payload(item)
        # Upsert: Si ya existe no hace nada, si no existe lo crea.
        _write_assets_with_schema_fallback(
            lambda p: supabase.table('assets').upsert(p, on_conflict="ticker"),
            asset_record
        )
        return True
    except Exception as e:
        print(f"[WARN] Error registrando activo {item['ticker']}: {e}")
        return False