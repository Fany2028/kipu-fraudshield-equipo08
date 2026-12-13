import os
import sys
from pathlib import Path
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

RUTA_REPOSITORIO = Path(__file__).resolve().parents[3]
RUTA_DOMINIO = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(RUTA_REPOSITORIO))
sys.path.insert(0, str(RUTA_DOMINIO))

os.environ["DATABASE_URL"] = "postgresql://test:test@localhost:5432/test"

from app import main

API_KEY = "clave-de-prueba"

class CursorFalso:
    """Simula las respuestas de PostgreSQL sin conectarse a una base real"""

    def __init__(self, sin_datos=False):
        self.consulta = None
        self.sin_datos = sin_datos

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def execute(self, consulta, parametros=None):
        consulta = consulta.lower()

        if "percentile_cont" in consulta:
            self.consulta = "latencia"
        elif "generate_series" in consulta:
            self.consulta = "horas"
        elif "estado_llm" in consulta:
            self.consulta = "evaluaciones"
        elif "select version_modelo" in consulta:
            self.consulta = "modelo"
        else:
            raise AssertionError(f"Consulta SQL no contemplada: {consulta}")

    def fetchone(self):
        if self.consulta == "latencia":
            if self.sin_datos:
                return (0, 0, None, None, None)
            return (10, 2, 40.5, 75.2, 95.8)

        if self.consulta == "evaluaciones":
            if self.sin_datos:
                return (0, 0, 0)
            return (8, 2, 1)

        if self.consulta == "modelo":
            if self.sin_datos:
                return (None,)
            return ("modelo-prueba-v1",)

        raise AssertionError("Se solicitó fetchone para una consulta inesperada.")

    def fetchall(self):
        if self.consulta != "horas":
            raise AssertionError("Se solicitó fetchall para una consulta inesperada.")

        if self.sin_datos:
            return []

        return [
            (datetime(2026, 12, 13, 10, 0, tzinfo=timezone.utc), 4),
            (datetime(2026, 12, 13, 11, 0, tzinfo=timezone.utc), 6),
        ]

class ConexionFalsa:
    def __init__(self, sin_datos=False):
        self.sin_datos = sin_datos

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def cursor(self):
        return CursorFalso(self.sin_datos)

@pytest.fixture
def cliente(monkeypatch):
    monkeypatch.setenv("KIPU_API_KEY", API_KEY)

    monkeypatch.setattr(main, "inicializar_base_datos", lambda: None)

    monkeypatch.setattr(
        main,
        "health_detallado",
        lambda: {"estado": "ok"}
    )

    monkeypatch.setattr(
        main,
        "obtener_dashboard",
        lambda: {
            "decisiones": {
                "aprobar": 5,
                "revisar": 2,
                "bloquear": 1
            },
            "tasa_bloqueo_global": 12.5
        }
    )

    with TestClient(main.app) as test_client:
        yield test_client

def configurar_bd_falsa(monkeypatch, sin_datos=False):
    monkeypatch.setattr(
        main,
        "obtener_conexion",
        lambda: ConexionFalsa(sin_datos)
    )

def test_metricas_requiere_api_key(cliente):
    respuesta = cliente.get("/api/metricas")

    assert respuesta.status_code == 401

def test_metricas_rechaza_api_key_incorrecta(cliente):
    respuesta = cliente.get(
        "/api/metricas",
        headers={"X-API-Key": "clave-incorrecta"}
    )

    assert respuesta.status_code == 401

def test_metricas_falla_si_api_key_no_esta_configurada(cliente, monkeypatch):
    monkeypatch.delenv("KIPU_API_KEY", raising=False)

    respuesta = cliente.get(
        "/api/metricas",
        headers={"X-API-Key": API_KEY}
    )

    assert respuesta.status_code == 503

def test_metricas_responde_correctamente(cliente, monkeypatch):
    configurar_bd_falsa(monkeypatch)

    respuesta = cliente.get(
        "/api/metricas",
        headers={"X-API-Key": API_KEY}
    )

    assert respuesta.status_code == 200

    datos = respuesta.json()

    assert datos["periodo_horas"] == 24

    assert datos["uso"]["total_solicitudes"] == 10
    assert datos["uso"]["total_evaluaciones"] == 8
    assert len(datos["uso"]["predicciones_por_hora"]) == 2
    assert datos["disponibilidad"]["estado"] == "ok"
    assert datos["latencia"]["p50_ms"] == 40.5
    assert datos["latencia"]["p95_ms"] == 75.2
    assert datos["latencia"]["p99_ms"] == 95.8
    assert datos["latencia"]["cumple_objetivo"] is True
    assert datos["errores"]["total_errores"] == 2
    assert datos["errores"]["tasa_errores"] == 20.0
    assert datos["errores"]["total_degradadas"] == 2
    assert datos["errores"]["total_lista_negra"] == 1
    assert datos["modelo"]["version"] == "modelo-prueba-v1"
    assert datos["fraude"]["distribucion_decisiones"]["aprobar"] == 5
    assert datos["fraude"]["cola_revision"] == 3

def test_metricas_sin_datos(cliente, monkeypatch):
    configurar_bd_falsa(monkeypatch, sin_datos=True)

    monkeypatch.setattr(
        main,
        "obtener_dashboard",
        lambda: {
            "decisiones": {
                "aprobar": 0,
                "revisar": 0,
                "bloquear": 0
            },
            "tasa_bloqueo_global": 0
        }
    )

    respuesta = cliente.get(
        "/api/metricas",
        headers={"X-API-Key": API_KEY}
    )

    assert respuesta.status_code == 200

    datos = respuesta.json()

    assert datos["uso"]["total_solicitudes"] == 0
    assert datos["latencia"]["p50_ms"] is None
    assert datos["latencia"]["p95_ms"] is None
    assert datos["latencia"]["p99_ms"] is None
    assert datos["latencia"]["cumple_objetivo"] is None
    assert datos["errores"]["tasa_errores"] == 0
    assert datos["errores"]["tasa_modo_degradado"] == 0
    assert datos["errores"]["tasa_lista_negra"] == 0
    assert datos["modelo"]["version"] is None

def test_metricas_maneja_error_de_base_de_datos(cliente, monkeypatch):
    def provocar_error():
        raise RuntimeError("Error simulado de PostgreSQL")

    monkeypatch.setattr(main, "obtener_conexion", provocar_error)

    respuesta = cliente.get(
        "/api/metricas",
        headers={"X-API-Key": API_KEY}
    )

    assert respuesta.status_code == 500
    assert respuesta.json()["detail"] == "No fue posible obtener las metricas."