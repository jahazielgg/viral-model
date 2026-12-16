"""Pronósticos de totales con selección SHAP y validación por creador."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import GroupKFold

from etiquetas import indice_local
from modelo import ROOT, OUT
from variables import combinar, extraer

OBJ = dict(vistas='views',guardados='saves',likes='likes',comentarios='comments',compartidos='shares')
SEED = 1731


def datos(senal=False):
    indice = indice_local()
    filas = []
    for url in dict.fromkeys((ROOT/'urls.txt').read_text().splitlines()):
        vid = url.split('/')[-1]
        c = ROOT/'extraer'/'.cache'/hashlib.sha1(url.encode()).hexdigest()[:10]
        if senal:
            archivo = OUT/'senales'/(c.name+'.json')
            if not archivo.exists():
                continue
            x = json.loads(archivo.read_text())
            if senal == 'visual':
                lectura = OUT/'lecturas'/(c.name+'.json')
                if not lectura.exists():
                    continue
                x = combinar(x,json.loads(lectura.read_text()))
        else:
            archivo = OUT/'escenas'/(c.name+'.json')
            if not archivo.exists() or not (c/'rasgos.json').exists():
                continue
            ficha = json.loads((c/'ficha.json').read_text())
            if ficha['fuente'] != url:
                raise ValueError('Origen inconsistente')
            x = extraer(c,json.loads(archivo.read_text()))
        if vid not in indice:
            continue
        v = indice[vid]
        if any(v.get(k) is None for k in OBJ.values()):
            continue
        filas.append(dict(id=vid,autor=v['creator'].lower(),fecha=v['published_at'][:10],
                          x=x,y=[v[k] for k in OBJ.values()]))
    # El orden de urls.txt refleja las vistas. Ni los lotes ni los árboles deben conocerlo.
    filas.sort(key=lambda v:hashlib.sha256(v['id'].encode()).digest())
    return filas


def pares(real, pred, grupos, fold):
    i,j = np.triu_indices(len(real),1)
    ok = (fold[i]==fold[j]) & (grupos[i]!=grupos[j]) & (real[i]!=real[j])
    i,j = i[ok],j[ok]
    signos = np.sign(real[i]-real[j])*np.sign(pred[i]-pred[j])
    return i,j,signos


def resumen(y, p, grupos, fold):
    i,j,s = pares(y,p,grupos,fold)
    if not len(s):
        raise ValueError('No hay pares comparables')
    # Bootstrap por creador sobre pronósticos ya obtenidos, sin reentrenar.
    _,idx = np.unique(grupos,return_inverse=True)
    n = idx.max()+1
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(n,np.ones(n)/n,size=500)
    pesos = w[:,idx[i]]*w[:,idx[j]]
    tot = pesos.sum(axis=1)
    replicas = (pesos*s).sum(axis=1)[tot>0]/tot[tot>0]
    lo,hi = np.quantile(replicas,[.025,.975])
    error = np.abs(y-p)
    return dict(pares=len(s),gini=round(100*s.mean(),2),acierto=round(50*(1+s.mean()),2),
                inferior=round(100*lo,1),superior=round(100*hi,1),
                factor_mediano=round(float(np.exp(np.median(error))),2),
                mae=round(float(np.abs(np.expm1(y)-np.expm1(p)).mean()),1))


def arbol(x,y):
    return CatBoostRegressor(iterations=85,depth=3,learning_rate=.065,l2_leaf_reg=6,
        loss_function='RMSE',random_seed=SEED,thread_count=2,verbose=False,
        allow_writing_files=False).fit(x,y)


def shap(modelo,x):
    contrib = modelo.get_feature_importance(Pool(x),type='ShapValues',thread_count=2)
    np.testing.assert_allclose(contrib.sum(axis=1),modelo.predict(x,thread_count=2),atol=1e-6)
    return contrib[:,:-1]


def particiones(g,k):
    return GroupKFold(n_splits=min(k,len(set(g)))).split(g,groups=g)


def calibrar(raw,y,folds=None):
    # Ajuste conservador en escala log usando exclusivamente predicciones fuera de muestra.
    # Quita los desplazamientos entre ajustes sin consultar el grupo externo.
    folds = np.zeros(len(y)) if folds is None else folds
    a,b = raw.astype(float).copy(),y.astype(float).copy()
    for f in np.unique(folds):
        idx = folds==f
        a[idx] -= a[idx].mean()
        b[idx] -= b[idx].mean()
    pendiente = np.clip(a@b/(a@a+1e-8),0.,2.)
    return float(pendiente),float(np.median(y-pendiente*raw))


def aplicar(p,coef):
    return np.maximum(0,coef[0]*p+coef[1])


def ajustar(x,y,g):
    oof = np.zeros(len(y))
    folds = np.zeros(len(y),int)
    for h,(tr,te) in enumerate(particiones(g,4)):
        folds[te] = h
        oof[te] = arbol(x[tr],y[tr]).predict(x[te],thread_count=2)
    coef = calibrar(oof,y,folds)
    return arbol(x,y),coef


def evaluar(x,y,g,nombres):
    pred = {k:np.zeros(len(y)) for k in ['referencia','duracion','sin_panel','todas','top15','calibrado']}
    folds = np.zeros(len(y),int)
    contrib = np.zeros_like(x)
    seleccion = np.zeros(x.shape[1])
    sin = [i for i,k in enumerate(nombres) if not k.startswith(('panel_','dispersion_'))]
    for h,(tr,te) in enumerate(particiones(g,5)):
        folds[te] = h
        full,coef = ajustar(x[tr],y[tr],g[tr])
        top = np.argsort(-np.abs(shap(full,x[tr])).mean(axis=0),kind='stable')[:15]
        red = arbol(x[tr][:,top],y[tr])
        pred['referencia'][te] = np.median(y[tr])
        for k,idx in [('duracion',[nombres.index('duracion_s')]),('sin_panel',sin)]:
            if k=='sin_panel' and len(sin)==len(nombres):
                pred[k][te]=full.predict(x[te],thread_count=2)
                continue
            pred[k][te] = arbol(x[tr][:,idx],y[tr]).predict(x[te][:,idx],thread_count=2)
        pred['todas'][te] = full.predict(x[te],thread_count=2)
        pred['top15'][te] = red.predict(x[te][:,top],thread_count=2)
        p = pred['todas'][te]
        pred['calibrado'][te] = aplicar(p,coef)
        contrib[te] = shap(full,x[te])
        seleccion[top] += 1
    if len(sin)==len(nombres):
        del pred['sin_panel']
    scores = {k:resumen(y,p,g,folds) for k,p in pred.items()}
    return scores,pred,folds,contrib,seleccion


def entrenar(filas,dest):
    dest.mkdir(parents=True,exist_ok=True)
    nombres = list(filas[0]['x'])
    assert nombres[0]=='duracion_s'
    x = np.array([[v['x'][k] for k in nombres] for v in filas])
    g = np.array([v['autor'] for v in filas])
    y = np.log1p([v['y'] for v in filas])
    assert np.isfinite(x).all() and len(set(v['id'] for v in filas))==len(filas)
    meta = dict(tipo='visual' if 'texto_cuerpo' in nombres else 'senal' if 'inicio_color' in nombres else 'panel',variables=nombres,videos=len(x),autores=len(set(g)),modelos={})
    tabla,ranking,pronosticos = [],[],[]
    for j,k in enumerate(OBJ):
        scores,pred,fold,contrib,freq = evaluar(x,y[:,j],g,nombres)
        model,coef = ajustar(x,y[:,j],g)
        cols = np.arange(x.shape[1])
        model.save_model(str(dest/(k+'.cbm')))
        err = y[:,j]-pred['calibrado']
        limites = np.quantile(err,[.1,.9]).tolist()
        importancia = np.abs(contrib).mean(axis=0)
        orden = np.argsort(-importancia)[:15]
        meta['modelos'][k] = dict(columnas=cols.tolist(),coef=coef,limites=limites,referencia=float(np.median(y[:,j])),
             version='todas',scores=scores,
             top=[dict(variable=nombres[i],shap=round(float(importancia[i]),5),pliegues=int(freq[i])) for i in orden])
        for pos,i in enumerate(orden,1):
            ranking.append([k,pos,nombres[i],round(importancia[i],6),int(freq[i])])
        for tipo,metricas in scores.items():
            tabla.append([k,tipo,*metricas.values()])
        for i,v in enumerate(filas):
            pronosticos.append([v['id'],v['autor'],v['fecha'],fold[i],k,v['y'][j],
                                *[round(np.expm1(p[i])) for p in pred.values()]])
        print(k,scores['calibrado'],flush=True)
    def csv_local(nombre,headers,rows):
        with (dest/nombre).open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(headers)
            w.writerows(rows)
    csv_local('comparativa.csv',['objetivo','modelo',*scores['calibrado']],tabla)
    csv_local('shap.csv',['objetivo','puesto','variable','shap_abs_log','selecciones_de_5'],ranking)
    csv_local('backtest.csv',['id','autor','fecha','fold','objetivo','real',*pred],pronosticos)
    csv_local('variables.csv',['id',*nombres],([v['id'],*row] for v,row in zip(filas,x)))
    (dest/'modelo.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    return meta


def inferir(meta,dest,x):
    resultados = {}
    for k,m in meta['modelos'].items():
        model = CatBoostRegressor()
        model.load_model(str(dest/(k+'.cbm')))
        cols = [meta['variables'][i] for i in m['columnas']]
        z = np.array([[x[col] for col in cols]])
        bruto = model.predict(z,thread_count=2)[0]
        log = aplicar(bruto,m['coef'])
        efecto = shap(model,z)[0]*m['coef'][0]
        resultados[k] = dict(total=round(np.expm1(log)),log=float(log),ranking=float(bruto),
            rango=[round(np.expm1(max(log+t,0))) for t in m['limites']],
            factores=[(cols[i],round(float(efecto[i]),4)) for i in np.argsort(-np.abs(efecto))[:5] if abs(efecto[i])>.00005],
            constante=m['coef'][0]==0)
    return resultados


def reserva(meta,dest,prueba):
    if len(set(r['autor'] for r in prueba))<4:
        return
    estimados = [inferir(meta,dest,v['x']) for v in prueba]
    grupos = np.array([v['autor'] for v in prueba])
    tabla = []
    for j,k in enumerate(OBJ):
        real = np.log1p([r['y'][j] for r in prueba])
        p = np.array([r[k]['log'] for r in estimados])
        m = resumen(real,p,grupos,np.zeros(len(real)))
        score = np.array([r[k]['ranking'] for r in estimados])
        meta['modelos'][k]['ranking_reserva'] = resumen(real,score,grupos,np.zeros(len(real)))
        m['cobertura'] = round(100*float(np.mean([r[k]['rango'][0]<=v['y'][j]<=r[k]['rango'][1] for r,v in zip(estimados,prueba)])),1)
        base = np.full_like(p,meta['modelos'][k]['referencia'])
        m['mediana_real'] = round(float(np.median(np.expm1(real))))
        m['mediana_pronostico'] = round(float(np.median(np.expm1(p))))
        m['error_base'] = resumen(real,base,grupos,np.zeros(len(real)))['factor_mediano']
        m['sesgo_mediano_log'] = round(float(np.median(p-real)),3)
        meta['modelos'][k]['reserva'] = m
        tabla.extend([[v['id'],v['autor'],k,v['y'][j],r[k]['total'],*r[k]['rango'],r[k]['ranking']] for v,r in zip(prueba,estimados)])
    meta.update(reserva_videos=len(prueba),reserva_autores=len(set(grupos)))
    with (dest/'reserva.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['id','autor','objetivo','real','estimado','bajo','alto','ranking'])
        w.writerows(tabla)
    (dest/'modelo.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))


def ejecutar(dest,senal=False,validar=False):
    filas = datos(senal)
    apartados = set(json.loads((OUT/'reserva.json').read_text()))
    train = [v for v in filas if v['autor'] not in apartados]
    prueba = [v for v in filas if v['autor'] in apartados]
    assert not {v['autor'] for v in prueba}.intersection(v['autor'] for v in train)
    print(len(train),'desarrollo,',len(prueba),'reserva',flush=True)
    meta = entrenar(train,dest)
    if validar:
        reserva(meta,dest,prueba)
    return meta


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--salida',type=Path,default=OUT/'experimental')
    ap.add_argument('--senal',action='store_true')
    ap.add_argument('--visual',action='store_true')
    ap.add_argument('--validar-reserva',action='store_true')
    a = ap.parse_args()
    ejecutar(a.salida,'visual' if a.visual else a.senal,a.validar_reserva)
