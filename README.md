# Voice Agent 1.0 - Francisco's Assistant

Este es un agente de voz local con memoria persistente.
Utiliza **Faster-Whisper** para el oído, **Ollama (Llama3)** para el cerebro y **Edge-TTS** para la voz.

## Requisitos
- Python 3.11
- Ollama corriendo localmente (`ollama run llama3`)
- Un micrófono configurado

## Instalación
1. Clonar repositorio
2. Crear venv: `python -m venv venv`
3. Activar venv: `.\venv\Scripts\activate`
4. Instalar: `pip install -r requirements.txt`
5. Correr: `python main.py`