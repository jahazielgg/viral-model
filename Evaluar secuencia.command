#!/bin/zsh
cd "${0:A:h}" || exit 1
if (( $# == 0 )); then
  echo 'Arrastra uno o varios MP4 y pulsa Enter. Se leerá el contenido en tu Mac.'
  read -r linea
  archivos=(${(z)linea})
  set -- "${(@Q)archivos}"
fi
if (( $# > 0 )); then
  .venv312/bin/python predecir.py --modelo salida/temporal --guardar salida/pronosticos_temporales.csv "$@" && echo 'Resultados en salida/pronosticos_temporales.csv'
fi
read -r '?Pulsa Enter para salir.'
