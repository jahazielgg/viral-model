"""Simulación conductual exploratoria. Los coeficientes son hipótesis, no datos de TikTok."""
import math
import random
import re
import unicodedata

TEMAS = {
    'tecnologia': 'ai ia inteligencia artificial automatizacion automation claude chatgpt openai gemini coding code python developer software tech prompt prompts vibecoding cursor github',
    'productividad': 'productividad productivity study estudiar estudio notion planning planner notes apuntes habitos habits organizacion organize rutina workflow excel calendar',
    'finanzas': 'finance finances finanzas dinero money budget budgeting ahorro ahorrar gastos expenses debt deuda investing inversion inversiones sueldo salary expense bank',
    'negocios': 'business negocio negocios emprendimiento emprendedor entrepreneur startup ventas sales marketing clientes clients customer ecommerce ads founders founder',
    'iphone': 'iphone apple ios ipad shortcuts atajos iphonetricks iphonetips icloud imessage',
    'general': 'funny humor meme memes pov story storytime pareja familia friends comedy relatable',
}
# Cada perfil tiene idiomas, dispositivo, paciencia, interés práctico y sociabilidad.
PERFILES = [
    ('PE',21,('es',),'android',-.3,.5,.2),
    ('MX',29,('es','en'),'iphone',.4,.6,-.2),
    ('US',24,('en',),'iphone',-.4,-.2,.6),
    ('GB',36,('en',),'android',.3,.1,-.3),
]
EVENTOS = ['detener','terminar','guardar','comentar','compartir','like']


def tokens(texto):
    s = unicodedata.normalize('NFKD',texto.lower()).encode('ascii','ignore').decode()
    return set(re.findall('[a-z]+',re.sub(r'@[\w.]+','',s)))


def temas(palabras):
    return [min(1,len(palabras.intersection(t.split()))/3) for t in TEMAS.values()]


def sig(x):
    return 1/(1+math.exp(-x))


def simular(v, semilla):
    rng = random.Random(semilla)
    inicio = tokens(v['gancho'])
    total = inicio | tokens(v['texto'])
    gancho = temas(inicio)
    afin = temas(total)
    afin[-1] = max(afin[-1],.35 if max(afin) else .75)
    pesos = [math.exp(2*a) for a in afin]
    pesos = [x/sum(pesos) for x in pesos]
    def marca(lista):
        return min(1,len(total.intersection(lista.split()))/2)
    utilidad = marca('tutorial how como paso steps step guia guide tips shortcut aprende learn use usar free gratis hack template plantilla')
    debate = marca('opinion think agree disagree unpopular wrong peor mejor best worst why porque verdad error comment comenta')
    social = marca('amigo friend send share envia comparte team pareja partner family necesita need everyone')
    sorpresa = bool(inicio.intersection('secret secreto never nunca stop descubre mira watch finally hidden nadie'.split()))
    objetos = set(o for frame in v['cuadros'] for o in frame)
    demo = bool(objetos.intersection({'document','screenshot','computer','consumer_electronics','screen'}))
    inicio_frames = v['inicio_frames']
    cambios = sum(a!=b for a,b in zip(inicio_frames,inicio_frames[1:]))/max(1,len(inicio_frames)-1)
    ritmo = min(1,v['movimiento_3s']/25) + .5*cambios
    voz = v['voz'] and (v.get('primera_palabra_s') or 0)<2
    sonido = v['volumen_2s_db'] > -25
    esfuerzo = math.log1p(v['duracion_s']/20)
    reacciones = []
    agregado = [0.]*6
    for j,nombre in enumerate(TEMAS):
        for i,(pais,edad,idiomas,movil,paciencia,practico,sociable) in enumerate(PERFILES):
            idioma = 0 if v['idioma'] in idiomas or not v['idioma'] else -.95
            ruido = rng.gauss(0,.55)
            interes = 1.7*afin[j]+idioma+ruido
            if 'iphone' in total and movil == 'android':
                interes -= .65
            # Una perturbación por espectador y pase modela variación de atención.
            inicial = 1.7*gancho[j]+idioma+ruido
            hook = -.85+inicial+.45*ritmo+.4*voz+.25*sonido+.35*sorpresa+.25*bool(inicio)
            fin = .8+interes*.65+paciencia-1.25*esfuerzo
            valor = utilidad+.35*demo+practico
            logits = [hook,fin,-3+interes+.95*valor+.35*esfuerzo,
                      -4+interes*.6+1.6*debate+sociable,
                      -3.5+interes*.8+social+valor*.6+sociable,
                      -1.9+interes+.4*sorpresa+sociable]
            probs = [sig(x) for x in logits]
            decisiones = [rng.random()<p for p in probs]
            if not decisiones[0]:
                decisiones = [False]*6
            probs[1:] = [probs[0]*p for p in probs[1:]]
            for k,p in enumerate(probs):
                agregado[k] += p*pesos[j]/len(PERFILES)
            reacciones.append(dict(publico=nombre,perfil=i,pais=pais,edad=edad,movil=movil,
                                   peso=pesos[j]/4,indices=probs,acciones=decisiones))
    return agregado,reacciones
