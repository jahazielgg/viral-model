"""Variables observables antes de publicar, independientes del nombre del archivo y la cuenta."""
import json
import re

import numpy as np
from PIL import Image

from modelo import CAMPOS, contenido, rasgos
from panel import EVENTOS, TEMAS, temas, tokens


def visual(path, cols, rows):
    im = np.asarray(Image.open(path).convert('RGB').resize((cols*36,rows*64)),float)/255
    frames = im.reshape(rows,64,cols,36,3).transpose(0,2,1,3,4).reshape(-1,64,36,3)
    frames = frames[frames.max(axis=(1,2,3)) > .03]
    if not len(frames):
        raise ValueError(f'Hoja vacía {path}')
    gris = frames.mean(axis=3)
    cambios = np.abs(np.diff(gris,axis=0)).mean(axis=(1,2)) if len(gris)>1 else np.zeros(1)
    return dict(contraste=gris.std(axis=(1,2)).mean(),
                color=np.ptp(frames,axis=3).mean(),
                detalle=np.abs(np.diff(gris,axis=2)).mean(),
                variacion_luz=gris.mean(axis=(1,2)).std(),
                cambio_medio=cambios.mean(), cambio_max=cambios.max(),
                similitud_extremos=1-np.abs(gris[-1]-gris[0]).mean())


def extraer(c, escenas):
    v = contenido(c,escenas)
    r = json.loads((c/'rasgos.json').read_text())
    f = json.loads((c/'ficha.json').read_text())
    d = v['duracion_s']
    x = {k:v[k] for k in CAMPOS}
    x.update({k:r.get(k) for k in ['movimiento_medio','seg_por_plano','planitud_espectral']})
    x.update(cortes_min=60*len(f['cortes_s'])/d,
             primer_corte=min(r.get('primer_corte_s') or d,d),
             inicio_voz=v['primera_palabra_s'] if v['voz'] else d,
             fraccion_hablada=1-f['silencio_pct']/100,
             aceleracion_visual=v['movimiento_3s']-r['movimiento_medio'],
             palabras_voz_inicio=len(f['texto_3s'].split()),
             palabras_pantalla=len(tokens(' '.join(escenas['video']['texto']))),
             palabras_gancho=len(tokens(v['gancho'])),
             idioma_es=v['idioma']=='es', idioma_en=v['idioma']=='en')
    for prefijo,hoja,cols,rows in [('gancho','hook.jpg',3,2),('video','hoja.jpg',6,5)]:
        x.update({prefijo+'_'+k:a for k,a in visual(c/hoja,cols,rows).items()})
    txt = v['gancho']+' '+v['texto']
    palabras = tokens(txt)
    x.update({'tema_'+k:a for k,a in zip(TEMAS,temas(palabras))})
    x.update(pregunta='?' in txt or '¿' in txt, cifras=len(set(re.findall(r'\b\d+\b',txt))),
             vocabulario=len(palabras), densidad_verbal=len(palabras)/d)
    for k,lista in dict(utilidad='como how tutorial tips paso step plantilla template aprende learn',
                        dinero='gratis free ahorro ahorrar money save price precio',
                        invitacion='comenta comment guarda comparte share send etiqueta link',
                        novedad='nuevo new secreto secret nunca never hidden nadie').items():
        x[k] = len(palabras.intersection(lista.split()))
    for k,ls in [('personas','adult people person face'),('pantallas','screen computer screenshot consumer_electronics document')]:
        x[k] = np.mean([bool(set(a).intersection(ls.split())) for a in v['cuadros']]) if v['cuadros'] else 0
    _,p = rasgos(v)
    for i,k in enumerate(EVENTOS):
        x['panel_'+k] = np.mean([a[i] for a,_ in p['pases']])
        x['dispersion_'+k] = np.mean([np.std([persona['indices'][i] for persona in personas]) for _,personas in p['pases']])
    return {k:float(a) if a is not None else -1. for k,a in x.items()}


def combinar(senales, lectura):
    """Perfil de ocho cuadros y audio. Sin imputar una transcripción inexistente."""
    x = dict(senales)
    gancho = ' '.join(lectura['inicio']['texto'])
    resto = ' '.join(lectura['video']['texto'])
    palabras = tokens(gancho+' '+resto)
    es = len(palabras.intersection('el la para que como en una con de tu los por'.split()))
    en = len(palabras.intersection('the a to is for your how with of you this and'.split()))
    v = dict(gancho=gancho,texto=resto,idioma='es' if es>en else 'en' if en>es else None,
             cuadros=lectura['video']['cuadros'],inicio_frames=lectura['inicio']['cuadros'],
             voz=False,volumen_2s_db=x['gancho_volumen'],movimiento_3s=x['inicio_movimiento']*255,
             duracion_s=x['duracion_s'])
    x.update(texto_inicio=len(tokens(gancho)),texto_cuerpo=len(tokens(resto)),
             vocabulario=len(palabras),idioma_es=int(es>en),idioma_en=int(en>es),
             pregunta=int('?' in gancho+resto),cifras=len(set(re.findall(r'\b\d+\b',gancho+' '+resto))))
    x.update({'tema_'+k:a for k,a in zip(TEMAS,temas(palabras))})
    for zona in ('inicio','video'):
        cuadros = lectura[zona]['cuadros']
        x[zona+'_personas'] = np.mean([bool(set(c)&{'adult','people','person','face'}) for c in cuadros])
        x[zona+'_pantallas'] = np.mean([bool(set(c)&{'screen','computer','document','consumer_electronics','screenshot'}) for c in cuadros])
        x[zona+'_objetos'] = len(set(o for c in cuadros for o in c))
    # El simulador usa estos datos al construir la base auxiliar. No se incorporan a x.
    for k in CAMPOS:
        v.setdefault(k,None)
    _,p = rasgos(v)
    for i,k in enumerate(EVENTOS):
        x['panel_'+k] = np.mean([a[i] for a,_ in p['pases']])
        x['dispersion_'+k] = np.mean([np.std([persona['indices'][i] for persona in personas]) for _,personas in p['pases']])
    return {k:float(a) for k,a in x.items()}
