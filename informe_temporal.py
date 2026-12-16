"""Catálogo y validación en un HTML local sin solicitudes salientes."""
import csv,json
from pathlib import Path
from modelo import OUT, ROOT
from virales import calcular


def leer(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def generar(dest):
    rows=leer(dest/'videos.csv')
    extra={json.loads(p.read_text())['id']:p.stem for p in (OUT/'ampliacion').glob('??????????.json')}
    lookup={r['video']:r['carpeta'] for r in leer(OUT/'cobertura.csv')}
    lookup.update(extra)
    videos={}
    variables={}
    for r in rows:
        vid=r['id']
        if vid not in videos:
            key=lookup[vid]
            linea=json.loads((OUT/'lineas'/(key+'.json')).read_text())
            pasos=[[z['t'],round(z['cambio'],3),round(z['db'],1),' · '.join(z['texto'])[:360],
                    z.get('voz',''),z.get('concepto',''),z.get('objetos',[])[:3]] for z in linea]
            videos[vid]=dict(id=vid,autor=r['autor'],fecha=r['fecha'],grupo=r['grupo'],nueva=vid in extra,
                transcripcion=any(s[4] for s in pasos),pasos=pasos,m={})
        videos[vid]['m'][r['metrica']]=[int(r[k]) for k in ['real','antes','despues']]
    for r in leer(dest/'shap.csv'):
        variables.setdefault(r['metrica'],[]).append(r)
    datos=dict(deteccion=calcular(dest),comparacion=leer(dest/'comparacion.csv'),videos=list(videos.values()),shap=variables,
               voz=leer(dest/'voz/comparacion.csv') if (dest/'voz/comparacion.csv').exists() else [],
               exclusiones=[r for r in leer(OUT/'cobertura.csv') if r['muestra']=='excluido'])
    html=(ROOT/'temporal.html').read_text().replace('__DATOS__',json.dumps(datos,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    (dest/'informe.html').write_text(html)


if __name__=='__main__':
    generar(OUT/'temporal')
