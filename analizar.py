#!/usr/bin/env python3
import sys
import os
import tempfile
import subprocess
import numpy as np
from scipy.io import wavfile
from scipy import signal
import librosa

NOTAS = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# Perfiles Krumhansl-Kessler para estimar tonalidad mayor/menor
PERFIL_MAYOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
PERFIL_MENOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

def fmt_tiempo(seg):
    m = int(seg // 60)
    s = seg % 60
    return f"{m:02d}:{s:05.2f}"

def db(val):
    return 20.0 * np.log10(max(abs(val), 1e-12))

def convertir_a_wav_float(ruta_entrada, ruta_salida):
    """Usa el motor nativo de macOS (afconvert) y hace fallback a ffmpeg si hace falta."""
    cmd = ["afconvert", "-f", "WAVE", "-d", "LEF32", ruta_entrada, ruta_salida]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode == 0 and os.path.exists(ruta_salida):
        return True
    # Fallback a ffmpeg si existe (para .ogg, etc.)
    cmd_ff = ["ffmpeg", "-y", "-i", ruta_entrada, "-acodec", "pcm_f32le", ruta_salida]
    res_ff = subprocess.run(cmd_ff, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return res_ff.returncode == 0 and os.path.exists(ruta_salida)

def estimar_tonalidad(chroma_vec):
    if np.std(chroma_vec) < 1e-9:
        return []
    candidatos = []
    for i, nota in enumerate(NOTAS):
        rot_may = np.roll(PERFIL_MAYOR, i)
        rot_men = np.roll(PERFIL_MENOR, i)
        c_may = np.corrcoef(chroma_vec, rot_may)[0, 1]
        c_men = np.corrcoef(chroma_vec, rot_men)[0, 1]
        candidatos.append((float(c_may), f"{nota} Mayor"))
        candidatos.append((float(c_men), f"{nota} menor"))
    candidatos.sort(reverse=True, key=lambda x: x[0])
    return candidatos

def analizar_audio(ruta):
    if not os.path.isfile(ruta):
        print(f"Error: no encuentro el archivo '{ruta}'")
        sys.exit(1)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = tmp.name

    try:
        print(f"\n🎧 Analizando: {os.path.basename(ruta)}")
        print("=" * 60)

        if not convertir_a_wav_float(ruta, tmp_wav):
            print("Error: macOS no pudo abrir este formato. Si es .ogg/.opus instala ffmpeg.")
            sys.exit(1)

        sr, data = wavfile.read(tmp_wav)
        if data.dtype != np.float32 and data.dtype != np.float64:
            max_int = np.iinfo(data.dtype).max
            data = data.astype(np.float32) / max_int
        else:
            data = data.astype(np.float32)

        if data.ndim == 1:
            canales = 1
            y_mono = data
            y_stereo = None
        else:
            canales = data.shape[1]
            y_mono = np.mean(data[:, :2], axis=1)
            y_stereo = data[:, :2] if canales >= 2 else None

        duracion = len(y_mono) / sr
        if duracion < 0.5:
            print("El archivo dura menos de 0.5s, poco que analizar.")
            return

        # 1. DATOS GENERALES Y DINÁMICA
        pico_sample = float(np.max(np.abs(data)))
        rms_global = float(np.sqrt(np.mean(y_mono ** 2)))
        crest = db(pico_sample) - db(rms_global)

        # True peak aproximado (4x oversampling sobre el pico máximo en bloques)
        try:
            y_over = signal.resample_poly(y_mono, 4, 1)
            true_peak = float(np.max(np.abs(y_over)))
        except Exception:
            true_peak = pico_sample

        # DC Offset
        dc_offset = float(np.mean(y_mono))

        print(f"⏱️  Duración:       {fmt_tiempo(duracion)} ({duracion:.2f} s)")
        print(f"🎚️  Formato:        {sr} Hz | {'Estéreo' if canales >= 2 else 'Mono'} ({canales} ch)")
        print(f"📈 Pico muestra:   {db(pico_sample):+.2f} dBFS | True Peak aprox: {db(true_peak):+.2f} dBTP")
        print(f"🔊 Nivel RMS:      {db(rms_global):+.2f} dBFS | Factor cresta: {crest:.1f} dB")
        if crest < 6.0:
            print("   ⚠️  Muy aplastado (poca dinámica; cuidado si aún falta máster).")
        elif crest > 15.0:
            print("   ℹ️  Mucha dinámica (típico de maqueta cruda sin compresión de bus).")
        if abs(dc_offset) > 0.005:
            print(f"   ⚠️  DC Offset detectado ({dc_offset:+.4f}). Pasa un filtro paso-alto (20-30 Hz).")

        # 2. SOBREMODULACIÓN / CLIPPING
        umbral_clip = 0.99  # >= -0.09 dBFS
        clips = np.abs(data) >= umbral_clip
        if clips.ndim > 1:
            clips = np.any(clips, axis=1)
        total_muestras_clip = int(np.sum(clips))
        eventos_clip = []
        if total_muestras_clip > 0:
            idx = np.where(clips)[0]
            inicio_ev = idx[0]
            prev = idx[0]
            for i in idx[1:]:
                if (i - prev) / sr > 0.15:  # agrupa clips cercanos (<150ms)
                    eventos_clip.append((inicio_ev / sr, prev / sr))
                    inicio_ev = i
                prev = i
            eventos_clip.append((inicio_ev / sr, prev / sr))

        print(f"🚨 Sobremodulación: {len(eventos_clip)} eventos de clipping ({total_muestras_clip} muestras >= -0.1 dBFS)")
        if eventos_clip:
            muestras_str = ", ".join([fmt_tiempo(a) for a, _ in eventos_clip[:8]])
            extra = f" ... (+{len(eventos_clip)-8} más)" if len(eventos_clip) > 8 else ""
            print(f"   Momentos: {muestras_str}{extra}")

        # 3. HUECOS SIN SONIDO (SILENCIOS)
        hop_len = int(sr * 0.025)
        win_len = int(sr * 0.050)
        rms_frames = librosa.feature.rms(y=y_mono, frame_length=win_len, hop_length=hop_len)[0]
        rms_db = librosa.amplitude_to_db(rms_frames, ref=1.0)
        silencio_mask = rms_db < -48.0  # umbral de silencio

        huecos = []
        en_sil = False
        ini_sil = 0
        for idx_f, s in enumerate(silencio_mask):
            if s and not en_sil:
                en_sil = True
                ini_sil = idx_f
            elif not s and en_sil:
                en_sil = False
                t0 = ini_sil * hop_len / sr
                t1 = idx_f * hop_len / sr
                if (t1 - t0) >= 0.4:
                    huecos.append((t0, t1))
        if en_sil:
            t0 = ini_sil * hop_len / sr
            t1 = duracion
            if (t1 - t0) >= 0.4:
                huecos.append((t0, t1))

        sil_inicio = huecos[0][1] if (huecos and huecos[0][0] < 0.05) else 0.0
        sil_final = (duracion - huecos[-1][0]) if (huecos and abs(huecos[-1][1] - duracion) < 0.1) else 0.0
        huecos_internos = [h for h in huecos if h[0] >= 0.05 and abs(h[1] - duracion) >= 0.1]

        print(f"🔇 Silencios:      Inicio: {sil_inicio:.2f}s | Cola final: {sil_final:.2f}s | Huecos internos (>=0.4s): {len(huecos_internos)}")
        for a, b in huecos_internos[:8]:
            print(f"   - {fmt_tiempo(a)} -> {fmt_tiempo(b)} ({b-a:.2f}s)")

        # 4. COMPATIBILIDAD MONO / FASE Y BALANCE L-R
        if y_stereo is not None:
            L, R = y_stereo[:, 0], y_stereo[:, 1]
            denom = np.sqrt(np.sum(L ** 2) * np.sum(R ** 2))
            corr_global = float(np.sum(L * R) / denom) if denom > 1e-12 else 1.0
            rms_L = db(np.sqrt(np.mean(L ** 2)))
            rms_R = db(np.sqrt(np.mean(R ** 2)))

            # Correlación en graves (<150 Hz) para detectar cancelación de subgraves en mono
            sos = signal.butter(4, 150.0, btype='low', fs=sr, output='sos')
            L_low = signal.sosfilt(sos, L)
            R_low = signal.sosfilt(sos, R)
            denom_low = np.sqrt(np.sum(L_low ** 2) * np.sum(R_low ** 2))
            corr_low = float(np.sum(L_low * R_low) / denom_low) if denom_low > 1e-12 else 1.0

            print(f"🔀 Fase / Mono:    Correlación global: {corr_global:+.2f} | Graves (<150Hz): {corr_low:+.2f}")
            print(f"⚖️  Balance L/R:    L {rms_L:+.1f} dB / R {rms_R:+.1f} dB (dif: {rms_L - rms_R:+.1f} dB)")
            if corr_global < 0.2:
                print("   ⚠️  Ojo: posible cancelación de fase al escuchar en mono.")
            if corr_low < 0.5:
                print("   ⚠️  Ojo: los graves están muy abiertos/desfasados; en directo o móvil pueden desaparecer.")

        # 5. BALANCE ESPECTRAL BÁSICO
        # Remuestreo ligero si hace falta, FFT global
        n_fft = min(len(y_mono), 131072)
        if n_fft > 1024:
            # Promedio de espectros con Welch para ser rápido y preciso
            freqs, psd = signal.welch(y_mono, fs=sr, nperseg=8192)
            def banda_pct(f1, f2):
                mask = (freqs >= f1) & (freqs < f2)
                return float(np.sum(psd[mask]))
            tot_e = max(float(np.sum(psd)), 1e-15)
            sub = banda_pct(20, 60) / tot_e * 100
            graves = banda_pct(60, 200) / tot_e * 100
            medios = banda_pct(200, 2000) / tot_e * 100
            agudos = banda_pct(2000, 10000) / tot_e * 100
            aire = banda_pct(10000, sr / 2) / tot_e * 100
            sub_infra = banda_pct(0, 30) / tot_e * 100
            print(f"📊 Espectro (%):   Sub(20-60): {sub:.0f}% | Graves(60-200): {graves:.0f}% | Medios(200-2k): {medios:.0f}% | Agudos(2k-10k): {agudos:.0f}% | Aire(>10k): {aire:.0f}%")
            if sub_infra > 8.0:
                print(f"   ⚠️  Energía infra (<30 Hz): {sub_infra:.1f}% — limpia subgraves para ganar headroom.")

        # 6. ANÁLISIS MUSICAL (BPM, AFINACIÓN EN HZ, TONALIDAD/ESCALA, MODULACIONES)
        # Separamos armónico y percusivo para mejorar precisión en metal distorsionado
        # Remuestreamos a 22050 Hz para velocidad en librosa
        sr_an = 22050
        y_an = librosa.resample(y_mono, orig_sr=sr, target_sr=sr_an) if sr != sr_an else y_mono
        y_harm, y_perc = librosa.effects.hpss(y_an)

        # BPM
        tempo, _ = librosa.beat.beat_track(y=y_perc, sr=sr_an)
        bpm = float(np.atleast_1d(tempo)[0])
        print(f"🥁 BPM estimado:   {bpm:.1f} BPM (o {bpm/2:.1f} / {bpm*2:.1f} si está en half/double-time)")

        # Afinación de referencia (ej. 432 Hz vs 440 Hz)
        tuning_bins = float(librosa.estimate_tuning(y=y_harm, sr=sr_an))
        ref_hz = 440.0 * (2.0 ** (tuning_bins / 12.0))
        cents = tuning_bins * 100.0
        nota_ref = f" (muy cerca de 432 Hz)" if 429.5 <= ref_hz <= 434.5 else (" (estándar 440 Hz)" if 438.0 <= ref_hz <= 442.0 else "")
        print(f"🎸 Afinación base: A ≈ {ref_hz:.1f} Hz ({cents:+.0f} cents vs 440 Hz){nota_ref}")

        # Tonalidad y notas dominantes
        chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr_an, tuning=tuning_bins)
        chroma_medio = np.mean(chroma, axis=1)
        cands = estimar_tonalidad(chroma_medio)
        if cands:
            top3 = " | ".join([f"{nom} ({val:.2f})" for val, nom in cands[:3]])
            print(f"🎼 Tonalidad est.: {top3}")
            # Notas más presentes (útil si el riff es modal/powerchords)
            top_notas = np.argsort(chroma_medio)[::-1][:5]
            notas_str = " - ".join([NOTAS[i] for i in top_notas])
            print(f"   Notas más fuertes: {notas_str}")

        # Detección de posibles modulaciones tonales por bloques de 15s
        seg_len = 15.0
        frames_por_seg = sr_an / 512.0  # hop_length por defecto de chroma_cqt es 512
        paso = int(seg_len * frames_por_seg)
        if chroma.shape[1] > paso * 2:
            centros = []
            for start in range(0, chroma.shape[1] - paso // 2, paso):
                bloque = chroma[:, start:start + paso]
                c_bloq = estimar_tonalidad(np.mean(bloque, axis=1))
                if c_bloq and c_bloq[0][0] > 0.35:
                    centros.append((start / frames_por_seg, c_bloq[0][1]))
            cambios = []
            for k in range(1, len(centros)):
                if centros[k][1] != centros[k-1][1]:
                    cambios.append((centros[k][0], centros[k-1][1], centros[k][1]))
            if cambios:
                print(f"🔄 Posibles cambios de centro tonal (por tramos de 15s): {len(cambios)}")
                for t_c, de_k, a_k in cambios[:6]:
                    print(f"   - ~{fmt_tiempo(t_c)}: {de_k} -> {a_k}")
            else:
                print("🔄 Centro tonal estable en todo el tema (sin modulaciones claras).")

        print("=" * 60 + "\n")

    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python3 analizar.py archivo.mp3 [otro_archivo.wav ...]")
        sys.exit(1)
    for archivo in sys.argv[1:]:
        analizar_audio(archivo)
