import unittest

import numpy as np

from entrenar import aplicar, arbol, calibrar, pares, particiones, shap


class Totales(unittest.TestCase):
    def test_gini_y_empates(self):
        real = np.array([1,2,3,3])
        g = np.arange(4)
        f = np.zeros(4)
        for p,valor in [(real,1),(-real,-1),(f,0)]:
            _,_,s = pares(real,p,g,f)
            self.assertEqual(len(s),5)
            self.assertEqual(s.mean(),valor)

    def test_no_mezcla_autores(self):
        g = np.repeat(np.arange(15),3)
        for tr,te in particiones(g,5):
            self.assertFalse(set(g[tr]) & set(g[te]))
            for a,b in particiones(g[tr],4):
                self.assertFalse(set(g[tr][a]) & set(g[tr][b]))

    def test_calibrar(self):
        y = np.arange(10.)
        self.assertEqual(calibrar(-y,y)[0],0)
        np.testing.assert_allclose(aplicar(y,calibrar(y,1.5*y+2)),1.5*y+2)

    def test_desplazamiento_entre_grupos(self):
        p = np.array([0.,1.,10.,11.])
        y = np.array([10.,11.,0.,1.])
        self.assertEqual(calibrar(p,y)[0],0)
        self.assertAlmostEqual(calibrar(p,y,np.array([0,0,1,1]))[0],1)

    def test_shap(self):
        x = np.random.default_rng(12).normal(size=(40,22))
        m = arbol(x[:35],x[:35,0])
        self.assertEqual(shap(m,x[35:]).shape,(5,22))


if __name__ == '__main__':
    unittest.main()
