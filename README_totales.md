# Estimación de resultados desde un MP4

El objetivo es estimar **vistas, guardados, likes, comentarios y compartidos totales**. Se ajusta un modelo por objetivo. Las tasas por mil vistas solo aparecen en el piloto anterior. La fecha de consulta del índice de Pulso es el 16 de diciembre de 2026. Para enlaces ausentes del índice se usaron los metadatos públicos del archivo descargado, solo si estaban presentes los cinco conteos. La fuente de cada fila aparece en `salida/cobertura.csv`. Las etiquetas son conteos acumulados a edades distintas, sin horizonte fijo ni información de alcance único.

## Corte y límites

De los 199 enlaces, 190 tenían cuadros, audio, señales y cinco etiquetas. Seis publicaciones no estaban disponibles y tres archivos solo contenían audio. Se usaron 188 filas de Pulso y dos públicas de TikTok. El entrenamiento final cubre 165 videos de 85 creadores. Entraron a la reserva 25 videos de 23 creadores. El conjunto original estaba ordenado por vistas y la reserva se eligió entre autores ausentes del piloto. Esto desplaza la reserva hacia cifras más bajas. No debe extrapolarse su Gini a toda la plataforma.

El primer ajuste quedó congelado en `salida/prueba_original/`. Al revisar los resultados se detectó que los promedios entre particiones distorsionaban la pendiente del calibrador. La revisión centra las predicciones y los resultados dentro de cada partición interna. Conserva el ranking de los árboles, pero **la segunda calibración es exploratoria** porque ya se conocía el resultado de la reserva. Para compartidos se mantiene una pendiente cero. La cifra de compartidos es una referencia constante y su índice solo sirve como hipótesis.

## Uso en este Mac

Abre `Evaluar videos.command`, arrastra uno o varios MP4 al terminal y pulsa Enter. El índice de ranking permite comparar archivos dentro de cada objetivo. Un valor más alto indica mayor pronóstico relativo. No representa una probabilidad. El archivo `salida/pronosticos.csv` contiene la estimación, el rango de error histórico y los factores locales de cada modelo. El comando equivalente es

```bash
.venv312/bin/python predecir.py "primer corte.mp4" "segunda versión.mp4"
```

El predictor no consulta la red. El modo visual necesita Apple Vision disponible para leer el texto de los fotogramas. Dos ediciones muy similares pueden recibir el mismo pronóstico. Si el ajuste no encuentra una relación positiva entre el ranking interno y los resultados, la pendiente se fija en cero y se indica que el modelo no diferencia videos. Las cifras centrales representan el resultado típico en escala logarítmica.

## Archivos de salida

En `salida/totales/` se encuentran el informe HTML autónomo, los cinco modelos CatBoost, la configuración y los CSV siguientes.

| Archivo | Uso |
|---|---|
| variables.csv | Variables previas a publicar, por video de desarrollo |
| comparativa.csv | Aciertos, Gini, intervalo aproximado y errores por candidato |
| shap.csv | Importancia del modelo completo, calculada en los pliegues de prueba |
| backtest.csv | Totales reales y pronósticos de desarrollo fuera de muestra |
| reserva.csv | Resultados de los creadores apartados del desarrollo |
| modelo.json | Variables utilizadas, transformaciones, métricas y límites históricos |

Trata los identificadores de TikTok como texto al importar a Excel. Los archivos de datos y los modelos locales quedan fuera de Git.

## Protocolo

1. Se une cada MP4 con el índice local de Pulso por ID. Se excluyen etiquetas ausentes sin convertirlas a cero. El orden del archivo original revela las vistas, por eso se reordena por hash antes de ajustar. Ni el orden, ni el nombre, ni los seguidores, ni el autor, ni la fecha, ni los conteos entran como predictores.
2. Se apartaron 24 creadores de forma determinista entre los que no aparecieron en el ensayo de 65 videos. La lista congelada se encuentra en `salida/reserva.json`. Se usa únicamente la parte disponible de esa reserva. Es una prueba retrospectiva de creadores nuevos en el mismo radar. No simula publicaciones futuras en una cuenta concreta.
3. Cada video aporta 59 señales de audio e imagen. La versión visual añade 31 rasgos derivados de ocho cuadros muestreados, cuatro al comienzo y cuatro a lo largo del video. Apple Vision clasifica objetos y reconoce texto. La simulación aproxima reacciones con 24 perfiles y dos pases. En esta versión se omite el bonus de voz del panel porque no se usa transcripción. Los datos de audio sí se extraen del MP4. El material puede mostrar marcas y nombres dentro de la propia imagen.
4. Se ajusta CatBoost sobre log(1 + total). La validación exterior agrupa autores en cinco partes. En cada entrenamiento, cuatro particiones internas generan predicciones para calibrar el modelo completo. La versión completa se fijó después de un ensayo en desarrollo y antes de abrir la reserva. Se compara con duración y las 15 primeras por SHAP. Cada clasificación de variables se vuelve a calcular sin los casos que evalúa. El modelo sin panel se incluye como comparación. La referencia constante es la mediana global de la muestra de entrenamiento.
5. El calibrador estima una pendiente de 0 a 2 y una corrección de mediana en logaritmos a partir de pronósticos internos fuera de muestra, centrando las series dentro de cada partición para estimar la pendiente. El Gini del ranking usa la salida continua previa al ajuste. La calibración puede reducir la precisión aparente del ranking al empatar puntajes. Los percentiles 10 y 90 del error externo en desarrollo producen rangos orientativos. La cobertura se comprueba en reserva.
6. Cada par evaluado comparte modelo y tiene dos autores diferentes. El Gini de ordenación es dos veces la proporción de aciertos menos uno, incluyendo medio acierto por empate predicho y excluyendo empates observados. Los intervalos usan 500 remuestreos por creador de las predicciones fijas. No recogen toda la incertidumbre del entrenamiento. El factor típico de error es la mediana del cociente entre el mayor y el menor de ambos conteos sumando uno.
7. La importancia global es la media absoluta de TreeSHAP del modelo completo en videos fuera del entrenamiento. La frecuencia indica en cuántos de cinco ajustes la variable fue seleccionada. Los factores de la predicción local explican el modelo realmente desplegado, y pueden diferir del listado global. Ninguno prueba causalidad.

## Reproducir con los insumos locales

```bash
.venv312/bin/python rapido.py
.venv312/bin/python lectura.py
.venv312/bin/python entrenar.py --visual --validar-reserva --salida salida/totales
.venv312/bin/python informe.py salida/totales
.venv312/bin/python -m unittest
```

El primer comando puede descargar enlaces públicos faltantes. El segundo usa Vision y espera nuevas incorporaciones durante siete minutos. Para evitar consumir la prueba final durante el desarrollo, omite `--validar-reserva` y elige otra carpeta de salida. Si se ajustan decisiones tras leer la reserva, hace falta otra muestra independiente.

El modo alternativo sin `--visual` ensaya 68 rasgos con transcripción de Whisper y hojas completas. El modo `--senal` usa 59 señales. Evita comparar directamente métricas de ejecuciones con distintos videos. Para validar en una cuenta real, guarda cada predicción antes de publicar y mide las cinco cifras a una edad constante, por ejemplo siete días. No reutilices esos videos para entrenar antes de evaluar la tanda.
