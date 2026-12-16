# viral-model

**[Modelo temporal y catálogo de 206 videos](README_temporal.md)** · El informe actualizado está en `salida/temporal/informe.html`. Para un borrador nuevo abre `Evaluar secuencia.command`.

**[Pronóstico de los cinco totales, SHAP y backtesting](README_totales.md)** · Para puntuar un MP4 nuevo abre `Evaluar videos.command`. El resto de esta página documenta el piloto inicial.

Modelo para estimar qué videos cortos tienen más chance de rendir, a partir del contenido del
video (imagen, audio y lo hablado) y no solo del caption o los seguidores.

## Por qué

Una primera prueba a ciegas con 130 videos de TikTok mostró que con el caption, la duración y los
seguidores ningún método supera a «contar seguidores» (correlación de rangos ≈ 0,26–0,31). El
insumo era el problema: un caption no es el video. Este repo extrae el video en sí para repetir
la prueba con contenido real.

## Paso 1: extraer los videos (en tu Mac)

```bash
git clone https://github.com/jahazielgg/viral-model && cd viral-model
brew install ffmpeg                       # si no lo tienes
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python extraer/lote.py urls.txt
```

`urls.txt` trae 199 videos de TikTok del radar de Pulso. Se puede cortar con Ctrl+C y volver a
correr: salta los que ya están. La primera vez descarga Whisper `small` (unos 500 MB). Calcula de
1 a 2 horas. No usa Gemini ni Apify; no cuesta saldo.

Al terminar sube `salida/lote.zip` (fichas, rasgos y hojas de fotogramas, sin los .mp4).

## Qué saca de cada video

En `extraer/.cache/<id>/`: `video.mp4`, `hook.jpg` (6 cuadros de los primeros 3 s), `hoja.jpg`
(todo el video), `portada.jpg`, `ficha.json` (metadatos, cortes y transcripción con tiempos por
palabra) y `rasgos.json`:

| Campo | Qué es |
|---|---|
| `planos`, `cortes_3s`, `primer_corte_s`, `seg_por_plano` | Ritmo de edición |
| `voz`, `palabras_por_min`, `primera_palabra_s`, `idioma` | Lo hablado |
| `movimiento_medio`, `movimiento_3s` | Cuánto cambia la imagen |
| `cara_3s`, `densidad_texto_3s`, `brillo_3s` | Qué se ve en el gancho |
| `texto_pantalla_3s`, `palabras_pantalla_3s`, `palabras_pantalla_total`, `cambios_texto_pantalla` | El texto escrito en pantalla (OCR de Apple Vision; detalle con tiempos en `ocr.json`) |
| `musica`, `artista_musica` | El sonido del video según TikTok |
| `primer_sonido_s`, `audio_silencio_pct`, `volumen_2s_db`, `variacion_volumen_db`, `tempo_bpm`, `planitud_espectral` | El audio como datos |

Si un video no se puede descargar queda en `salida/fallos.json` y el lote sigue. No se evaden
logins ni protecciones.

## Paso 2. Simulación ciega y validación

El piloto usa las 44 carpetas con ambas hojas de salida/piloto.zip. Los archivos privados
de salida/ y extraer/.cache/ permanecen locales. El índice salida/pulso.jsonl es una captura
de Pulso consultada el 16 de diciembre de 2026. Cada línea necesita id de TikTok en texto,
creator, views, saves, comments, shares y likes. Los contadores son acumulados, de edades
distintas. La fecha de consulta no garantiza que todas las publicaciones se hayan actualizado ese día.

En macOS, con el entorno de Python 3.12 activado y las dependencias instaladas, ejecutar

```bash
python extraer/escenas.py
python modelo.py
python modelo.py --lote
python -m unittest
python modelo.py --candidato /ruta/a/borrador.mp4
```

escenas.py usa Apple Vision en las dos hojas, clasifica los cuadros en orden y lee el texto.
Se puede volver a correr al crecer el lote. El OCR más denso de extraer/ocr_local.py es
opcional y no interviene en la prueba, para dar a todos los videos la misma cobertura.
El modo candidato acepta también una carpeta procesada. Usar una ruta nueva por borrador
porque el extractor identifica los archivos por su ruta. El resultado ranking sirve para
ordenar borradores de la misma ejecución del modelo dentro de cada métrica. No son conteos
ni porcentajes previstos. Los índices del panel tampoco son probabilidades calibradas.

### Qué recibe el panel

Solo se pasan los rasgos permitidos de imagen, edición y audio, la transcripción,
el texto reconocido y las etiquetas visuales. Sin caption, identidad de cuenta, métricas ni
historial. El propio contenido puede incluir nombres o marcas. El gancho usa la hoja de 3 s,
no una medición exacta de los primeros 2 s. No se dispone de alcance único ni de retención real.

panel.py define seis grupos con cuatro perfiles cada uno. Los idiomas, dispositivo,
paciencia, orientación práctica y sociabilidad cambian las reacciones. Edad y país son
descriptivos. La afinidad por vocabulario determina una mezcla hipotética de públicos.
Los dos pases cambian la atención y las decisiones con semillas reproducibles por contenido.
El ranking usa los índices ponderados previos al sorteo de las acciones binarias. No son
personas observadas, ni dos jueces independientes, ni una réplica validada de TikTok.

### Cómo leer salida/

- panel_piloto.jsonl contiene pesos, índices y decisiones de cada perfil en ambos pases.
- ruido_piloto.csv mide la concordancia de rankings entre pases y la diferencia media absoluta.
- validacion_piloto.csv compara duración, rasgos audiovisuales, panel crudo y regresión ridge
  calibrada con rasgos e índices del panel. Cada ajuste excluye a ambos creadores del par,
  estandariza dentro del entrenamiento y aprende sobre log(1 + resultado). Los empates
  observados se excluyen y los predichos suman medio punto. Gini de ordenación = 2 × acierto − 1.
  Las filas distintos comparan creadores distintos. duracion_similar exige además que el video
  largo dure como máximo 1,25 veces lo que dura el corto. mismo y promedio_por_autor separan
  comparaciones dentro de una cuenta y el promedio que da igual peso a cada cuenta.
- predicciones_piloto.csv excluye al creador de cada video individual. Por eso estos puntajes
  no reconstruyen las comparaciones que excluyen simultáneamente a dos creadores.
- El sufijo _1000 indica acciones por mil vistas. El panel sin calibrar usa atención como
  aproximación exploratoria de vistas y el mismo índice por acción para tasas y totales.
  El modelo calibrado aprende cada objetivo por separado. Los pares comparten videos y no
  equivalen a observaciones independientes. El sufijo lote incluye el piloto y no constituye
  una prueba externa. Para probar generalización, congelar el modelo antes de nuevas publicaciones
  y registrar los resultados a una edad común, por ejemplo a los siete días.
