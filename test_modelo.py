import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from modelo import contenido, rasgos, evaluar, objetivos


class Prueba(unittest.TestCase):
    def test_ciego(self):
        with TemporaryDirectory() as d:
            c = Path(d)
            escenas = {k:dict(texto=['tutorial de iphone'],cuadros=[['adult']]) for k in ('inicio','video')}
            r = dict(voz=False,duracion_s=21,movimiento_3s=4,volumen_2s_db=-15)
            (c/'rasgos.json').write_text(json.dumps(r))
            resultados = []
            for autor,vistas in [('a',1),('b',1000000)]:
                f = dict(meta=dict(uploader=autor,view_count=vistas,channel_follower_count=vistas),
                         texto_3s='',transcripcion=dict(segmentos=[]))
                (c/'ficha.json').write_text(json.dumps(f))
                resultados.append(rasgos(contenido(c,escenas))[1])
            self.assertEqual(*resultados)
            a,b = resultados[0]['pases']
            self.assertNotEqual(a,b)
            for _,personas in (a,b):
                self.assertEqual(len(personas),24)
                self.assertAlmostEqual(sum(p['peso'] for p in personas),1)
                for p in personas:
                    if not p['acciones'][0]:
                        self.assertFalse(any(p['acciones']))

    def test_exclusion(self):
        filas = [dict(creator=str(i//2),x={'calibrado':[i]},y=[i]*9) for i in range(10)]
        _,antes = evaluar(filas,'test')
        filas[1]['y'] = [900]*9
        _,despues = evaluar(filas,'test')
        np.testing.assert_allclose(antes[:2],despues[:2])

    def test_tasas(self):
        self.assertEqual(objetivos(dict(views=2000,saves=6,comments=4,shares=2,likes=10))[5:],[3,2,1,5])


if __name__ == '__main__':
    unittest.main()
