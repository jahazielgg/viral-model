import unittest
import numpy as np
from temporal import alinear,evolucion,limpiar
from comparar import delta


def frame(t):
    return dict(t=t,cambio=0.,luz=.5,db=-20.,objetos=[],texto=[])


class Pruebas(unittest.TestCase):
    def test_tiempos(self):
        rows=[frame(i) for i in range(4)]
        alinear(rows,{'transcripcion':{'segmentos':[{'palabras':[[.97,1.12,'hola'],[3.0,3.1,'fin']]}]}})
        self.assertEqual(rows[0]['voz'],'hola')
        self.assertEqual(rows[3]['voz'],'fin')
        self.assertNotIn('voz',rows[1])

    def test_cambio(self):
        rows=[frame(i) for i in range(5)]
        rows[2]['cambio']=.4
        rows[2]['db']=-50
        x=evolucion(rows)
        self.assertAlmostEqual(x['espera_cambio'],.4)
        self.assertAlmostEqual(x['sincronizacion_av'],.2)
        self.assertEqual(x['espera_texto'],1)
        self.assertEqual(limpiar('@autor hola https://test.com'),'hola')

    def test_delta(self):
        y=np.arange(12)
        self.assertEqual(delta(y,-y,y,y,np.zeros(12))[0],200)
        self.assertEqual(delta(y,y,y,y,np.zeros(12)),[0,0,0])

    def test_orden(self):
        with self.assertRaises(ValueError):
            evolucion([frame(2),frame(1)])


if __name__=='__main__':
    unittest.main()
