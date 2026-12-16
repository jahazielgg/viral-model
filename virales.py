"""Recuperación de éxitos reales si se examina solo el primer quintil de cada pliegue."""
import csv
import math
from collections import defaultdict
from modelo import OUT


def calcular(dest):
    grupos=defaultdict(list)
    with (dest/'videos.csv').open() as f:
        for r in csv.DictReader(f):
            if r['metrica']=='vistas':
                grupos[r['grupo']].append(r)
    detalles=[]
    for grupo,rows in grupos.items():
        corte=math.ceil(len(rows)/5)
        for momento in ['antes','despues']:
            orden=sorted(rows,key=lambda r:-float(r['indice_'+momento]))
            for puesto,r in enumerate(orden,1):
                r['puesto_'+momento]=puesto
        for r in rows:
            detalles.append(dict(id=r['id'],autor=r['autor'],grupo=grupo,vistas=int(r['real']),
                elegidos=corte,n_grupo=len(rows),puesto_antes=r['puesto_antes'],puesto_despues=r['puesto_despues']))
    detalles.sort(key=lambda d:-d['vistas'])
    with (dest/'deteccion.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=detalles[0].keys())
        w.writeheader()
        w.writerows(detalles)
    resumen=[]
    for umbral in [100000,1000000]:
        positivos=[r for r in detalles if r['vistas']>=umbral]
        if not positivos:continue
        resumen.append(dict(umbral=umbral,positivos=len(positivos),total=len(detalles),
            elegidos=sum(r['puesto_antes']<=r['elegidos'] for r in detalles),
            antes=sum(r['puesto_antes']<=r['elegidos'] for r in positivos),
            despues=sum(r['puesto_despues']<=r['elegidos'] for r in positivos),
            azar=round(sum(r['elegidos']/r['n_grupo'] for r in positivos),1)))
    return resumen


if __name__=='__main__':
    print(calcular(OUT/'temporal'))
