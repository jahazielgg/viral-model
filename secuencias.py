"""Genera mediciones de cada segundo para los videos con etiquetas."""
import csv,json,subprocess
from pathlib import Path
from modelo import OUT,ROOT

def rutas():
    with (OUT/'cobertura.csv').open() as f:
        keys=[r['carpeta'] for r in csv.DictReader(f) if r['muestra']!='excluido']
    keys.extend(p.stem for p in (OUT/'ampliacion').glob('??????????.json'))
    return [ROOT/'extraer'/'.cache'/k/'video.mp4' for k in dict.fromkeys(keys)]

if __name__=='__main__':
    videos=rutas()
    for i in range(0,len(videos),15):
        subprocess.run([OUT/'serie_bin',OUT/'serie',*videos[i:i+15]],check=True)
