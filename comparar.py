"""Backtest emparejado. Cada video tiene un pronóstico de un modelo que excluye a su autor."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from entrenar import OBJ, OUT, SEED, ajustar, aplicar, arbol, datos, pares, particiones, resumen, shap
from variables import combinar


def leer(p):
    return json.loads(p.read_text())


def universo():
    rows=datos('visual')
    lookup={r['video']:r['carpeta'] for r in csv.DictReader((OUT/'cobertura.csv').open())}
    for r in rows:
        r['key']=lookup[r['id']]
        r['nueva']=False
    for p in sorted((OUT/'ampliacion').glob('??????????.json')):
        v=leer(p)
        x=combinar(leer(OUT/'senales'/p.name),leer(OUT/'lecturas'/p.name))
        rows.append(dict(id=v['id'],autor=v['creator'].lower(),fecha=v['published_at'][:10],nueva=True,
                         key=p.stem,x=x,y=[v[k] for k in OBJ.values()]))
    rows.sort(key=lambda r:hashlib.sha256(r['id'].encode()).digest())
    assert len({r['id'] for r in rows})==len(rows)==len({r['key'] for r in rows})
    return rows


def delta(y,a,b,g,fold):
    i,j,sa=pares(y,a,g,fold)
    _,_,sb=pares(y,b,g,fold)
    d=sb-sa
    grupos,idx=np.unique(g,return_inverse=True)
    n=len(grupos)
    w=np.random.default_rng(SEED).multinomial(n,np.ones(n)/n,size=1000)
    pesos=w[:,idx[i]]*w[:,idx[j]]
    den=pesos.sum(1)
    reps=(pesos*d).sum(1)[den>0]/den[den>0]
    return [round(float(u)*100,2) for u in (d.mean(),*np.quantile(reps,[.025,.975]))]


def escribir(path,filas):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(filas[0]))
        writer.writeheader()
        writer.writerows(filas)


def fijar_audio(rows):
    from audio_segundo import obtener,asignar
    from temporal import evolucion
    from modelo import ROOT
    for r in rows:
        key=r['key']
        p=OUT/'lineas'/(key+'.json')
        linea=leer(p)
        asignar(linea,obtener(ROOT/'extraer/.cache'/key/'video.mp4'))
        p.write_text(json.dumps(linea,ensure_ascii=False))
        ritmo=evolucion(linea)
        for folder in ['contenido','contenido_voz']:
            f=OUT/folder/(key+'.json')
            if f.exists():
                x=leer(f)
                x.update({k:float(a) for k,a in ritmo.items()})
                f.write_text(json.dumps(x))


def evaluar(rows,dest,voz=False,guardar_modelo=True):
    dest.mkdir(exist_ok=True,parents=True)
    if voz:
        corte=set(leer(OUT/'voz_corte.json'))
        rows=[r for r in rows if r['key'] in corte]
    def matriz(folder):
        return [leer(OUT/folder/(r['key']+'.json')) for r in rows]
    prev=[r['x'] for r in rows]
    datos_t=matriz('contenido')
    base=[{**x,**t} for x,t in zip(prev,datos_t)] if voz else prev
    temporal=[{**x,**t} for x,t in zip(prev,matriz('contenido_voz') if voz else datos_t)]
    nombres=list(temporal[0])
    X=np.array([[v[n] for n in nombres] for v in temporal],float)
    X0=np.array([[v[n] for n in base[0]] for v in base],float)
    assert np.isfinite(X).all() and np.isfinite(X0).all()
    g=np.array([v['autor'] for v in rows])
    Y=np.log1p([v['y'] for v in rows])
    folds=np.zeros(len(g),int)
    grupos=list(particiones(g,5))
    for h,(tr,te) in enumerate(grupos):
        assert not set(g[tr])&set(g[te])
        folds[te]=h
    meta=dict(tipo='temporal_voz' if voz else 'temporal',videos=len(g),autores=len(set(g)),variables=nombres,modelos={})
    comparativa,detalle,importancias=[],[],[]
    for j,k in enumerate(OBJ):
        y=Y[:,j]
        salida=np.zeros((len(y),4))
        contrib=np.zeros_like(X)
        for tr,te in grupos:
            for lado,x in enumerate([X0,X]):
                model,coef=ajustar(x[tr],y[tr],g[tr])
                raw=model.predict(x[te],thread_count=2)
                salida[te,lado]=raw
                salida[te,lado+2]=aplicar(raw,coef)
                if lado:
                    contrib[te]=shap(model,x[te])
        p,q,ca,cb=salida.T
        a,b,ma,mb=[resumen(y,z,g,folds) for z in (p,q,ca,cb)]
        dif,lo,hi=delta(y,p,q,g,folds)
        propios=np.where(g=='jahazielguerra')[0]
        def propios_gini(pred):
            i1,i2=np.triu_indices(len(propios),1)
            i,i2=propios[i1],propios[i2]
            mask=y[i]!=y[i2]
            if not mask.any():
                return None
            return round(float(np.mean((np.sign(y[i]-y[i2])*np.sign(pred[i]-pred[i2]))[mask])*100),2)
        fila=dict(metrica=k,n=len(y),autores=len(set(g)),pares=a['pares'],gini_antes=a['gini'],gini_despues=b['gini'],
            cambio_pp=dif,ic_bajo=lo,ic_alto=hi,acierto=b['acierto'],factor_antes=ma['factor_mediano'],
            factor_despues=mb['factor_mediano'],mae_antes=ma['mae'],mae_despues=mb['mae'],
            cuenta_n=len(propios),cuenta_antes=propios_gini(p),cuenta_despues=propios_gini(q))
        comparativa.append(fila)
        print(fila,flush=True)
        for i,v in enumerate(rows):
            detalle.append(dict(id=v['id'],autor=v['autor'],fecha=v['fecha'],grupo=int(folds[i]),nueva=v['nueva'],
                metrica=k,real=v['y'][j],antes=round(float(np.expm1(ca[i]))),despues=round(float(np.expm1(cb[i]))),
                indice_antes=round(float(p[i]),8),indice_despues=round(float(q[i]),8)))
        importancia=np.abs(contrib).mean(0)
        top=[]
        for pos,z in enumerate(np.argsort(-importancia)[:15],1):
            item=dict(metrica=k,puesto=pos,variable=nombres[z],shap=round(float(importancia[z]),6),temporal=nombres[z] not in prev[0])
            top.append(item)
            importancias.append(item)
        if guardar_modelo:
            model,coef=ajustar(X,y,g)
            model.save_model(str(dest/(k+'.cbm')))
            meta['modelos'][k]=dict(columnas=list(range(X.shape[1])),coef=coef,
                limites=np.quantile(y-cb,[.1,.9]).tolist(),scores=dict(calibrado=mb,ranking=b),top=top)
    escribir(dest/'comparacion.csv',comparativa)
    escribir(dest/'videos.csv',detalle)
    escribir(dest/'shap.csv',importancias)
    escribir(dest/'variables.csv',[{'id':v['id'],**x} for v,x in zip(rows,temporal)])
    if guardar_modelo:
        (dest/'modelo.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    return comparativa


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--avance',action='store_true')
    args=ap.parse_args()
    rows=universo()
    if args.avance:
        rows=[r for r in rows if (OUT/'contenido'/(r['key']+'.json')).exists()]
        evaluar(rows,OUT/'avance_temporal',guardar_modelo=False)
    else:
        assert len(rows)==206, 'Revisar cobertura antes de publicar'
        fijar_audio(rows)
        evaluar(rows,OUT/'temporal')
        evaluar(rows,OUT/'temporal'/'voz',voz=True,guardar_modelo=True)
