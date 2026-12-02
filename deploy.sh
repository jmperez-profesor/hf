#!/bin/bash
set -euo pipefail

# Uso: ./deploy.sh "Mensaje del commit"

if [ "$#" -ne 1 ]; then
  echo "Uso: $0 \"Mensaje del commit\""
  exit 1
fi

COMMIT_MSG="$1"

# Añadir cambios
git add .

# Hacer commit solo si hay cambios
if ! git diff --cached --quiet; then
  git commit -m "$COMMIT_MSG"
else
  echo "Sin cambios que commitear"
fi

# Subir a main (el CI de ci.yml despliega automáticamente a GitHub Pages)
git push origin main

echo "✅ Subido a main. El CI despliega a GitHub Pages automáticamente."
