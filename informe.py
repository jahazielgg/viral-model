"""Informe autocontenido. No ejecuta texto procedente de TikTok."""
import csv
import json
import sys
from pathlib import Path


def generar(dest):
    meta = json.loads((dest/'modelo.json').read_text())
    def leer(nombre):
        with (dest/nombre).open() as f:
            return list(csv.DictReader(f))
    datos = dict(meta=meta,cv=leer('backtest.csv'),
                 reserva=leer('reserva.csv') if 'reserva_videos' in meta else [])
    cobertura = dest.parent/'cobertura.csv'
    if cobertura.exists():
        with cobertura.open() as f:
            datos['exclusiones'] = [r for r in csv.DictReader(f) if r['muestra']=='excluido']
    plantilla = Path(__file__).with_name('informe.html').read_text()
    (dest/'informe.html').write_text(plantilla.replace('__DATOS__',json.dumps(datos).replace('<','\\u003c')))


if __name__ == '__main__':
    generar(Path(sys.argv[1]))
