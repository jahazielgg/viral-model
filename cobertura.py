"""Audita la cobertura sin imputar objetivos ni leer valores de la reserva."""
import csv
import hashlib
import json
import re
from collections import Counter

from etiquetas import indice_local
from modelo import ROOT, OUT


def revisar():
    filas=[]
    log = OUT/'lectura.log'
    audio = set(re.findall(r'error (\w+) Video sin cuadros',log.read_text())) if log.exists() else set()
    train=set()
    test=set()
    reserva=set(json.loads((OUT/'reserva.json').read_text()))
    pulso = indice_local()
    for url in dict.fromkeys((ROOT/'urls.txt').read_text().splitlines()):
        k=hashlib.sha1(url.encode()).hexdigest()[:10]
        vid=url.split('/')[-1]
        meta=pulso.get(vid,{})
        c=ROOT/'extraer'/'.cache'/k
        fuentes={'video':c/'video.mp4','audio_imagen':OUT/'senales'/(k+'.json'),'lectura':OUT/'lecturas'/(k+'.json')}
        falta=[nombre for nombre,p in fuentes.items() if not p.exists()]
        if k in audio and 'lectura' in falta:
            falta=['sin cuadros de video']
        elif 'video' in falta:
            falta=['publicación no disponible']
        if not all(meta.get(col) is not None for col in ['creator','views','saves','likes','comments','shares']):
            falta.append('etiquetas')
        if not falta:
            x=json.loads(fuentes['audio_imagen'].read_text())
            l=json.loads(fuentes['lectura'].read_text())
            if len(x)!=59 or any(len(l[z]['cuadros'])!=4 for z in ['inicio','video']):
                falta.append('incompleto')
        autor=meta.get('creator','').lower()
        split='reserva' if autor in reserva else 'desarrollo'
        if not falta:
            (test if split=='reserva' else train).add(autor)
        filas.append([vid,k,split if not falta else 'excluido',','.join(falta),meta.get('origen','')])
    assert not train.intersection(test)
    assert len(set(r[0] for r in filas))==len(filas)
    with (OUT/'cobertura.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['video','carpeta','muestra','faltante','origen'])
        w.writerows(filas)
    print(Counter(r[2] for r in filas),'autores',len(train),len(test))
    print(Counter(r[3] for r in filas if r[3]))
    return filas


if __name__=='__main__':
    revisar()
