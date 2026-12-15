import soundcard as sc
import speech_recognition as sr
import numpy as np
import threading
import queue
import sys
import time
from pygame import mixer
import google.generativeai as genai

mixer.init()
mixer.music.load("musica.mp3")

genai.configure(api_key="AIzaSyAhifD6gwTUy_t6vd0wjaZnBhoNyVkZIMA")

with open("instructions.txt", "r") as file:
    instruction = file.read()  

model = genai.GenerativeModel('gemini-2.5-flash',
    system_instruction=instruction,
)

# --- Configurações ---
SAMPLE_RATE = 16000
BLOCK_SIZE = 2048  # Tamanho do bloco de áudio
MODEL_WHISPER = "base"  # Use "tiny" se o desempenho ainda for um problema
ACCUMULATE_SECONDS = 10  # Duração de cada bloco de áudio a ser transcrito

# Fila para comunicação entre as threads
audio_queue = queue.Queue()

def audio_capture_thread():
    """
    Thread para capturar o áudio do sistema e colocá-lo na fila.
    """
    try:
        with sc.get_microphone(id=str(sc.default_speaker().name), include_loopback=True).recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK_SIZE) as mic:
            while True:
                data = mic.record(numframes=BLOCK_SIZE)
                audio_queue.put(data)
    except Exception as e:
        print(f"\n[ERRO FATAL] Erro ao capturar o áudio: {e}", file=sys.stderr)
        print("Verifique se você possui um dispositivo de áudio de loopback ativado (ex: 'Mixagem Estéreo' no Windows).", file=sys.stderr)
        sys.exit(1)

def transcription_thread():
    """
    Thread para processar o áudio da fila e realizar a transcrição.
    """
    r = sr.Recognizer()
    
    # Define o número de blocos de áudio necessários para atingir ACCUMULATE_SECONDS
    chunks_to_accumulate = int((SAMPLE_RATE * ACCUMULATE_SECONDS) / BLOCK_SIZE)

    while True:
        try:
            # 1. Acumula um número fixo de blocos de áudio da fila
            audio_chunks = []
            for _ in range(chunks_to_accumulate):
                # Espera até que um bloco esteja disponível
                audio_chunks.append(audio_queue.get())
            
            # 2. Concatena os blocos em um único array numpy
            audio_data = np.concatenate(audio_chunks)
            
            # 3. Converte os dados de áudio para o formato AudioData
            audio_bytes = (audio_data * 32767).astype(np.int16).tobytes()
            audio_source = sr.AudioData(audio_bytes, SAMPLE_RATE, 2) # 2 bytes por amostra (int16)

            # 4. Tenta transcrever o bloco de áudio
            text = r.recognize_whisper(audio_source, language="portuguese", model=MODEL_WHISPER)
            if text.strip():
                print(f"{text.strip()}")
                response = model.generate_content(
                    contents=[f"{text.strip()}"],
                )
                answer = response.text
                print(f"{answer}")
                match answer:
                    case "sim":
                        mixer.music.play()
                    case "não":
                        pass

        except sr.UnknownValueError:
            # Simplesmente ignora blocos de silêncio ou ruído não reconhecível
            pass
        except Exception as e:
            print(f"[ERRO NA TRANSCRIÇÃO] {e}", file=sys.stderr)


if __name__ == "__main__":
    
    time.sleep(ACCUMULATE_SECONDS)

    capture_thread = threading.Thread(target=audio_capture_thread, daemon=True)
    transcribe_thread = threading.Thread(target=transcription_thread, daemon=True)

    capture_thread.start()
    transcribe_thread.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nEncerrando o programa.")
        sys.exit(0)