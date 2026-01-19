import os
import json
import asyncio
import ollama
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
import edge_tts
import sys

# --- NUEVA LÓGICA DE VOZ ---
class Agent:
    def __init__(self):
        self.history = self.cargar_memoria()
        # Mantenemos tiny para velocidad, pero con mayor calidad de transcripción
        self.stt = WhisperModel("tiny", device="cpu", compute_type="int8")
        self.fs = 16000
        self.umbral_silencio = 0.5 # Sensibilidad (ajusta si responde muy rápido)

    def cargar_memoria(self):
        if os.path.exists("memoria.json"):
            with open("memoria.json", "r", encoding="utf-8") as f:
                return json.load(f)
        return [{"role": "system", "content": "Eres un asistente breve. Habla en español."}]

    def escuchar_hasta_silencio(self):
        """Graba hasta que detecta que dejas de hablar."""
        print("\n🎤 Te escucho...", end=" ", flush=True)
        audio_acumulado = []
        silencio_count = 0
        
        # Grabamos en bloques pequeños para detectar el final de la frase
        def callback(indata, frames, time, status):
            nonlocal silencio_count, audio_acumulado
            volumen = np.linalg.norm(indata) * 10
            audio_acumulado.extend(indata.copy())
            if volumen < self.umbral_silencio:
                silencio_count += 1
            else:
                silencio_count = 0

        with sd.InputStream(samplerate=self.fs, channels=1, callback=callback):
            while silencio_count < 30: # Aproximadamente 1.5 - 2 segundos de silencio
                sd.sleep(100)
        
        return np.array(audio_acumulado).flatten()

    async def loop(self):
        print("--- AGENTE ACTIVO (Dí 'salir' para cerrar) ---")
        try:
            while True:
                audio = self.escuchar_hasta_silencio()
                segments, _ = self.stt.transcribe(audio)
                user_text = "".join([s.text for s in segments]).strip()

                if user_text:
                    print(f"\n👤 Tú: {user_text}")
                    
                    if "salir" in user_text.lower() or "detener" in user_text.lower():
                        print("Cerrando sistema...")
                        break

                    self.history.append({"role": "user", "content": user_text})
                    res = ollama.chat(model="llama3", messages=self.history)
                    bot_text = res['message']['content']
                    self.history.append({"role": "assistant", "content": bot_text})
                    
                    # Guardar memoria
                    with open("memoria.json", "w", encoding="utf-8") as f:
                        json.dump(self.history, f, indent=4, ensure_ascii=False)
                    
                    # Respuesta (solo texto por ahora para no romper el loop)
                    print(f"🤖 Agente: {bot_text}")

        except Exception as e:
            print(f"Error: {e}")
        finally:
            sys.exit(0)

if __name__ == "__main__":
    # De acuerdo, lo recordaré. Siempre puedes pedirme que olvide cosas o gestionar la información que haya guardado en tus ajustes (https://gemini.google.com/saved-info).
    agente = Agent()
    asyncio.run(agente.loop())