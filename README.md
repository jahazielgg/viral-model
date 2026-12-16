# viral-model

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
| `cara_3s`, `texto_pantalla_3s`, `brillo_3s` | Qué se ve en el gancho |
| `texto_pantalla_3s`, `palabras_pantalla_3s`, `palabras_pantalla_total`, `cambios_texto_pantalla` | El texto escrito en pantalla (OCR de Apple Vision; detalle con tiempos en `ocr.json`) |
| `musica`, `artista_musica` | El sonido del video según TikTok |
| `primer_sonido_s`, `audio_silencio_pct`, `volumen_2s_db`, `variacion_volumen_db`, `tempo_bpm`, `planitud_espectral` | El audio como datos |

Si un video no se puede descargar queda en `salida/fallos.json` y el lote sigue. No se evaden
logins ni protecciones.

## Paso 2: la prueba (pendiente)

Con `lote.zip`, el modelo se prueba igual que la línea base: validación dejando fuera a cada
creador, jueces a ciegas que ven las hojas y la transcripción pero no las vistas, y la vara es
superar a «solo seguidores» con un margen que no sea casualidad.
