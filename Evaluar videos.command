#!/bin/zsh
cd "${0:A:h}" || exit 1
if (( $# == 0 )); then
  echo 'Arrastra aquí uno o varios videos y pulsa Enter.'
  read -r linea
  archivos=(${(z)linea})
  set -- "${(@Q)archivos}"
fi
if (( $# > 0 )); then
  .venv312/bin/python predecir.py "$@" && echo 'Resultados en salida/pronosticos.csv'
fi
read -r '?Pulsa Enter para salir.'
