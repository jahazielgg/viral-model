"""Backtest de un panel ciego. La cuenta solo define las particiones de evaluación."""
import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path
from itertools import combinations_with_replacement

import numpy as np

from panel import EVENTOS, simular, tokens

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'salida'
CAMPOS = ['duracion_s','planos','cortes_3s','voz','palabras_por_min','movimiento_3s',
          'cara_3s','densidad_texto_3s','brillo_3s','audio_silencio_pct',
          'volumen_2s_db','variacion_volumen_db','tempo_bpm']
ACCIONES = ['saves','comments','shares','likes']
METRICAS = ['views',*ACCIONES]+[k+'_1000' for k in ACCIONES]
# Vistas se aproxima por atención. Los totales usan la propensión de cada acción.
MAPA = [0,2,3,4,5,2,3,4,5]


def contenido(c, escenas):
    r = json.loads((c/'rasgos.json').read_text())
    f = json.loads((c/'ficha.json').read_text())
    if 'densidad_texto_3s' not in r and isinstance(r.get('texto_pantalla_3s'),(float,int)):
        r['densidad_texto_3s'] = r['texto_pantalla_3s']
    v = {k:r.get(k) for k in CAMPOS+['primera_palabra_s']}
    v['gancho'] = ' '.join([f['texto_3s'],*escenas['inicio']['texto']])
    v['texto'] = ' '.join([s['texto'] for s in f['transcripcion']['segmentos']]+escenas['video']['texto'])
    v['inicio_frames'] = escenas['inicio']['cuadros']
    v['cuadros'] = escenas['video']['cuadros']
    palabras = tokens(v['gancho']+' '+v['texto'])
    es = len(palabras.intersection('el la para que como en una con de tu los por'.split()))
    en = len(palabras.intersection('the a to is for your how with of you this and'.split()))
    v['idioma'] = r['idioma'] if r['voz'] else ('es' if es>en else 'en' if en>es else None)
    return v


def rasgos(v):
    huella = hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
    pases = [simular(v,huella+str(i)) for i in (1,2)]
    a,b = [np.array(p[0]) for p in pases]
    media = (a+b)/2
    base = [v[k] for k in CAMPOS]
    base[0] = np.log1p(base[0])
    xs = {'duracion':base[:1], 'video':base, 'panel_1':a[MAPA], 'panel_2':b[MAPA],
          'panel':media[MAPA], 'calibrado':base+list(media)}
    return xs,dict(eventos=EVENTOS,pases=pases)


def cargar(piloto):
    with (OUT/'pulso.jsonl').open() as f:
        indice = {x['id']:x for x in map(json.loads,f)}
    if piloto:
        with zipfile.ZipFile(OUT/'piloto.zip') as z:
            ids = {n.split('/')[0] for n in z.namelist() if n.endswith('/hook.jpg') and n.replace('hook','hoja') in z.namelist()}
    filas = []
    for url in dict.fromkeys((ROOT/'urls.txt').read_text().splitlines()):
        vid = url.split('/')[-1]
        c = ROOT/'extraer'/'.cache'/hashlib.sha1(url.encode()).hexdigest()[:10]
        if piloto and c.name not in ids:
            continue
        escenas = OUT/'escenas'/(c.name+'.json')
        if not escenas.exists() or not (c/'rasgos.json').exists() or vid not in indice:
            continue
        x,panel = rasgos(contenido(c,json.loads(escenas.read_text())))
        v = indice[vid]
        if not v['views'] or any(v.get(k) is None for k in ACCIONES):
            continue
        filas.append(dict(id=vid,creator=v['creator'],x=x,panel=panel,y=objetivos(v)))
    if piloto and len(filas)!=len(ids):
        raise ValueError(f'Piloto incompleto, hay {len(filas)} de {len(ids)}')
    return filas


def objetivos(v):
    return [v['views']] + [v[k] for k in ACCIONES] + [1000*v[k]/v['views'] for k in ACCIONES]


def ajustar(x, y, prueba):
    # Medias, escalas e imputación se estiman únicamente con entrenamiento.
    media = np.nansum(x, axis=0) / np.maximum(np.isfinite(x).sum(axis=0), 1)
    x = np.nan_to_num(x-media)
    escala = x.std(axis=0)
    escala[escala < 1e-8] = 1
    x /= escala
    beta = np.linalg.solve(x.T@x + len(x)*np.eye(x.shape[1]), x.T@(y-y.mean(axis=0)))
    return (np.nan_to_num(prueba-media)/escala)@beta + y.mean(axis=0)


def evaluar(filas, modo):
    autores = np.array([v['creator'].lower() for v in filas])
    grupos = {a:np.where(autores == a)[0] for a in sorted(set(autores))}
    if len(grupos) < 4:
        raise ValueError('Faltan creadores para validar')
    y = np.array([v['y'] for v in filas])
    logy = np.log1p(y)
    datos = [v['x'] for v in filas]
    xs = {k:np.array([r[k] for r in datos], float) for k in datos[0]}
    acumulado = {}
    pred = np.zeros_like(logy)
    for a,b in combinations_with_replacement(grupos, 2):
        ia, ib = grupos[a], grupos[b]
        mismo = a == b
        if mismo:
            i,j = np.triu_indices(len(ia), 1)
            i,j = ia[i], ia[j]
        else:
            i,j = np.repeat(ia,len(ib)), np.tile(ib,len(ia))
        train = (autores != a) & (autores != b)
        test = np.flatnonzero(~train)
        delta = np.sign(y[i]-y[j])
        dur = np.expm1(xs.get('duracion',xs['calibrado'])[:,0])
        similares = np.maximum(dur[i],dur[j]) <= 1.25*np.minimum(dur[i],dur[j])
        for nombre,x in xs.items():
            if nombre.startswith('panel'):
                p = x[test]
            else:
                p = ajustar(x[train], logy[train], x[test])
            if mismo and nombre == 'calibrado':
                pred[test] = p
            if not len(i):
                continue
            orden = np.sign(p[np.searchsorted(test,i)]-p[np.searchsorted(test,j)])
            puntos = (1+orden*delta)/2
            if not mismo and similares.any():
                validos = (delta!=0) & similares[:,None]
                acumulado.setdefault(('duracion_similar',nombre), []).append(((puntos*validos).sum(0),validos.sum(0)))
            clave = ('mismo' if mismo else 'distintos', nombre)
            acumulado.setdefault(clave, []).append(((puntos*(delta!=0)).sum(0), (delta!=0).sum(0)))
    resumen = []
    for (grupo,nombre), bloques in acumulado.items():
        aciertos, pares = np.sum(bloques,axis=0)
        if grupo == 'mismo':
            hits, npares = np.array(bloques).transpose(1,0,2)
            tasas = np.divide(hits,npares,where=npares>0,out=np.zeros_like(hits))
            for k,t,n in zip(METRICAS,tasas.T,npares.T):
                if np.any(n):
                    media = t[n>0].mean()
                    resumen.append([modo,len(filas),int((n>0).sum()),'promedio_por_autor',nombre,k,int(n.sum()),round(100*media,2),round(200*media-100,2)])
        for k,n,h in zip(METRICAS,pares,aciertos):
            if n:
                resumen.append([modo,len(filas),len(grupos),grupo,nombre,k,int(n),round(100*h/n,2),round(200*h/n-100,2)])
    return resumen, pred


def guardar(nombre, cabecera, filas):
    with (OUT/nombre).open('w',newline='',encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(cabecera)
        w.writerows(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lote',action='store_true',help='Usar todos los videos completos en caché')
    ap.add_argument('--candidato',type=Path,help='MP4 inédito o carpeta de rasgos')
    args = ap.parse_args()
    modo = 'lote' if args.lote else 'piloto'
    filas = cargar(not args.lote)
    if args.candidato:
        c = args.candidato
        if c.is_file():
            from extraer.lote import procesar
            from extraer.escenas import leer
            c,_ = procesar(str(c.resolve()), 'small')
            escenas = {'inicio':leer(c/'hook.jpg',3,2),'video':leer(c/'hoja.jpg',6,5)}
        else:
            path = c/'escenas.json'
            if not path.exists():
                path = OUT/'escenas'/(c.name+'.json')
            escenas = json.loads(path.read_text())
        x,panel = rasgos(contenido(c,escenas))
        train = np.array([r['x']['calibrado'] for r in filas],float)
        y = np.log1p([r['y'] for r in filas])
        p = ajustar(train,y,np.array([x['calibrado']],float))[0]
        print(json.dumps({'ranking':dict(zip(METRICAS,p.round(5))),'panel':panel}))
        return
    resumen,pred = evaluar(filas,modo)
    guardar('validacion_'+modo+'.csv',
            ['modo','videos','autores','autores_del_par','modelo','metrica','pares','acierto_pct','gini_pct'],resumen)
    guardar('predicciones_'+modo+'.csv',
            ['id','autor',*['score_'+k for k in METRICAS],*METRICAS],
            ([v['id'],v['creator'],*p.round(5),*v['y']] for v,p in zip(filas,pred)))
    with (OUT/('panel_'+modo+'.jsonl')).open('w') as f:
        for v in filas:
            print(json.dumps({'id':v['id'],**v['panel']}),file=f)
    a,b = np.array([[p[0] for p in v['panel']['pases']] for v in filas]).transpose(1,0,2)
    guardar('ruido_'+modo+'.csv',['evento','correlacion_rangos','diferencia_media_indice'],
            ([k,np.corrcoef(i.argsort().argsort(),j.argsort().argsort())[0,1],np.abs(i-j).mean()]
             for k,i,j in zip(EVENTOS,a.T,b.T)))
    print(len(filas),'videos de',resumen[0][2],'creadores')


if __name__ == '__main__':
    main()
