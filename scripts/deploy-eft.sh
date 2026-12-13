#!/usr/bin/env bash

set -Eeuo pipefail

PROJECT_DIR="/home/ubuntu/kipu-fraudshield-equipo08"

export KIPU_IMAGE_TAG="${1:-eft}"

cd "$PROJECT_DIR"

echo "=== Iniciando despliegue Kipu FraudShield EFT ==="
echo "Version: $KIPU_IMAGE_TAG"

COMPOSE=(
  docker compose
  -p kipu-fraudshield-equipo08
  -f docker-compose.yml
  -f docker-compose.eft.yml
)

echo "Validando configuracion..."
"${COMPOSE[@]}" config --quiet

echo "Descargando imagenes EFT..."
"${COMPOSE[@]}" pull dominio front worker_llm

echo "Actualizando servicios..."
"${COMPOSE[@]}" up -d --no-build --no-deps dominio front worker_llm

echo "Actualizando gateway..."
"${COMPOSE[@]}" restart gateway

echo "Verificando contenedores..."
"${COMPOSE[@]}" ps

echo "Verificando disponibilidad de la API..."
curl --fail --silent --show-error \
  --retry 8 \
  --retry-connrefused \
  --retry-delay 3 \
  --max-time 10 \
  http://127.0.0.1:8080/health

echo ""
echo "=== Despliegue EFT completado ==="