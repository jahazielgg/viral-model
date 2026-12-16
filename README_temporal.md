# Modelo por secuencias

El catálogo incluye las 190 publicaciones válidas del primer estudio y 16 referencias adicionales. Los 206 videos aparecen en la tabla. Cada predicción de la tabla se calculó con un modelo que excluyó todas las publicaciones de su autor. Para videos inéditos se guardan cinco modelos finales reentrenados en la muestra completa.

## Uso local

Abre `Evaluar secuencia.command`, arrastra los MP4 y pulsa Enter. Los resultados aparecen en `salida/pronosticos_temporales.csv`. Compara el índice de ranking entre videos para una misma métrica. Una pendiente de calibración nula significa que la estimación de cantidades no distingue los borradores. Los rangos usan los percentiles 10 y 90 del error de validación. Su cobertura futura no está garantizada.

El informe autocontenido se llama `salida/temporal/informe.html`. También incluye los 14 videos de la cuenta de Jahaziel en una comparación separada. El selector de métricas cambia el orden de la tabla. Cada fila permite revisar la secuencia de fotogramas a través de sus mediciones de brillo, movimiento, texto, objetos y volumen. No se incluye el MP4 en el informe. Las líneas transcritas pueden tener errores.

## Qué se está midiendo

- Apple AVFoundation toma el primer fotograma disponible de cada segundo. FFmpeg decodifica audio mono a 8 kHz y se calcula energía en bloques fijos de 8.000 muestras. El cambio visual compara 576 puntos de luminosidad con el fotograma anterior. Apple Vision lee el texto por segundo en bloques de hasta 12 imágenes. Clasifica objetos durante los cuatro primeros segundos y cada cuatro segundos después. Los intervalos intermedios conservan la última etiqueta.
- A las 90 variables de la referencia se suman 29 medidas de secuencia y 19 de contenido semántico. Se prueba si el texto se renueva, cuánto tarda la primera demostración en pantalla, si los cambios de imagen coinciden con el sonido y si el cierre difiere del inicio. Son aproximaciones. Por ejemplo, detectar una pantalla no demuestra que una persona haya aprendido a usar una aplicación.
- [MiniLM multilingüe](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) convierte el texto de cada ventana de tres segundos en vectores normalizados. Se calcula similitud coseno frente a ejemplos bilingües de problema, promesa, instrucción, resultado, recurso, sorpresa, debate, historia y llamada a la acción. El umbral descriptivo de 0,30 en la línea de tiempo no representa una probabilidad. El panel de 24 perfiles forma parte de la referencia anterior.
- Para evitar que la cobertura de Whisper, relacionada con el orden de descarga, delate el número de vistas, la prueba principal usa las mismas fuentes para todos. Una comparación adicional toma las 98 fichas procesadas al inicio de la prueba, alinea las palabras por tiempo y evalúa la semántica con y sin discurso. Las fichas sin voz utilizable conservan el texto visual. El predictor principal no necesita Whisper. Para ensayar la variante con discurso usa `.venv312/bin/python predecir.py --modelo salida/temporal/voz --guardar salida/voz_borrador.csv archivo.mp4`. Los 98 videos de esa prueba están sesgados hacia publicaciones populares y 73 tenían voz aprovechable. Las cifras de ambos modelos no son intercambiables.
- Se excluyen datos de la cuenta, seguidores, caption, fecha de publicación y conteos del modelo. El contenido visible puede incluir nombres o marcas. La edad del video, el momento de publicación y la distribución real de TikTok no se controlan. Se miden conteos acumulados, no retención ni resultados a siete días.

## Comparación reproducible

Los cinco objetivos usan las mismas cinco particiones por creador y los mismos parámetros de CatBoost. El modelo anterior se vuelve a entrenar en los mismos datos que el temporal. Cada par comparable reúne videos con distinto resultado y distinto autor dentro del mismo pliegue externo. Acierto = (1 + Gini) / 2 con Gini en escala de −1 a 1. El intervalo del cambio se calcula con 1.000 remuestreos emparejados de autores sobre pronósticos fijos. Los pares no son independientes. No hay corrección por comparaciones múltiples. Esta prueba exploratoria no es una evaluación prospectiva.

La calibración se estima solo con pronósticos de cuatro particiones internas. El factor de error es la mediana del cociente entre el mayor y el menor de los dos conteos, después de sumar uno. Las variables SHAP se calculan en las filas de prueba, en escala logarítmica. Los índices de la tabla se guardan antes de la calibración.

Para reproducir en este Mac con las cachés locales y Python 3.12, ejecutar desde la raíz:

```bash
source .venv312/bin/activate
python descargar_minilm.py
swiftc -O extraer/segundos.swift -o salida/serie_bin
python secuencias.py
python audio_segundo.py
python temporal.py
python comparar.py
python informe_temporal.py
python -m unittest
```

Los archivos privados de `salida/` y `extraer/.cache/` se conservan localmente. Se necesitan el índice de Pulso, las fichas, los MP4, el listado de la ampliación y el corte de voz de esta prueba. El código de extracción secuencial requiere macOS y Apple Vision. Para otra muestra hay que actualizar el manifiesto y el control de cobertura antes de comparar.

En `salida/temporal/` se encuentran `comparacion.csv`, `videos.csv`, `deteccion.csv`, `variables.csv`, `shap.csv`, la comparación de voz y los cinco archivos de CatBoost. El ranking de detección revisa el primer quintil de cada grupo de prueba redondeado hacia arriba. La referencia de azar conserva el mismo número de selecciones por grupo.
