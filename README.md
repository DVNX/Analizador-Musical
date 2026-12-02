# 🎧 Audio Analyzer (`analizar`)

Utilidad de terminal para **macOS** pensada para productores y músicos. Permite analizar rápidamente maquetas, mezclas o masters (`.mp3`, `.wav`, `.m4a`, `.aiff`, etc.) desde la línea de comandos y obtener métricas técnicas y musicales en segundos.

---

## ✨ Qué analiza

- **Datos generales y dinámica:** duración exacta, frecuencia de muestreo, canales (mono/estéreo), pico por muestra (dBFS), *True Peak* aproximado (dBTP), nivel RMS y **factor de cresta** (avisa si la mezcla está muy aplastada o muy cruda).
- **DC Offset:** detecta desvío de corriente continua que consume *headroom* sin aportar sonido útil.
- **Sobremodulación / Clipping:** cuenta los eventos donde la señal alcanza o supera `-0.1 dBFS` e indica los minutos/segundos exactos donde ocurre.
- **Silencios:** mide el silencio muerto al inicio, la cola final y lista cualquier hueco interno `>= 0.4s` por debajo de `-48 dBFS`.
- **Compatibilidad Mono y Fase:** correlación de fase global y **correlación específica en graves (`< 150 Hz`)**, además de diferencia de balance entre canal L y R.
- **Balance espectral:** reparto porcentual aproximado de energía por bandas (Sub `20–60 Hz`, Graves `60–200 Hz`, Medios `200–2 kHz`, Agudos `2–10 kHz`, Aire `> 10 kHz`) y alerta si hay exceso de energía infrasónica (`< 30 Hz`).
- **Análisis musical (separando parte armónica y percusiva):**
  - **BPM estimado** (junto con referencia de *half-time* y *double-time*).
  - **Afinación base en Hz** (detecta si está en estándar `440 Hz`, `432 Hz`, etc., en *cents* y Hz).
  - **Tonalidad estimada** (top 3 candidatas por correlación Krumhansl-Kessler + las 5 notas más presentes).
  - **Cambios de centro tonal** por tramos de 15 segundos (posibles modulaciones o partes desafinadas).

---

## 📋 Requisitos

- **Sistema:** macOS (usa `afconvert` nativo de Apple para descodificar `.mp3`, `.wav`, `.m4a` y `.aiff`).
- **Python 3:** incluido con las Command Line Tools de Xcode (si el Mac no las tiene, el propio instalador te guiará).
- **Opcional:** [`ffmpeg`](https://formulae.brew.sh/formula/ffmpeg) solo si necesitas analizar formatos no nativos de Apple como `.ogg` o `.opus`:
