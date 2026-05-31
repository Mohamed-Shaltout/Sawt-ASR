"""Gradio web demo for testing Arabic ASR models."""

import gradio as gr
import torch
import time
import os

from transformers import pipeline

from evaluation.metrics import ASRMetrics

# Global state for lazy loading
current_model_id = None
current_transcriber = None

MODEL_MAPPING = {
    "Whisper (openai/whisper-small)": "openai/whisper-small",
    "XLS-R (jonatasgrosman/xlsr-arabic)": "jonatasgrosman/wav2vec2-large-xlsr-53-arabic",
    "HuBERT (bakrianoo/sinai-voice-ar)": "bakrianoo/sinai-voice-ar-stt"
}

def get_transcriber(model_name: str, device: str = "cpu"):
    global current_model_id, current_transcriber
    
    model_id = MODEL_MAPPING[model_name]
    
    # If the requested model is already loaded, return it
    if current_model_id == model_id and current_transcriber is not None:
        return current_transcriber
        
    print(f"Loading {model_name} ({model_id}) into memory. This may download weights on first run...")
    
    # Unload previous model to save VRAM
    if current_transcriber is not None:
        del current_transcriber
        torch.cuda.empty_cache()
        current_transcriber = None
        
    device_id = 0 if device == "cuda" else -1
    
    current_transcriber = pipeline(
        "automatic-speech-recognition",
        model=model_id,
        device=device_id
    )
    current_model_id = model_id
    
    return current_transcriber

def process_audio(audio_path, model_name, reference_text):
    if not audio_path:
        return "Please provide an audio file.", "", ""
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        transcriber = get_transcriber(model_name, device)
        
        start_time = time.time()
        
        # Bypass transformers' ffmpeg requirement by loading audio with librosa
        import librosa
        audio_array, sr = librosa.load(audio_path, sr=16000)
        
        result = transcriber({"sampling_rate": sr, "raw": audio_array})
        prediction = result["text"]
        processing_time = time.time() - start_time
        
        metrics_output = "N/A"
        if reference_text:
            metrics = ASRMetrics()
            res = metrics.get_detailed_metrics(reference_text, prediction)
            metrics_output = f"WER: {res['wer']*100:.2f}%\nCER: {res['cer']*100:.2f}%"
            
        time_str = f"{processing_time:.2f} seconds"
        return prediction, metrics_output, time_str
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Error: {str(e)}", "", ""

# Gradio Interface
custom_css = r"""
body { background-color: #0b0f19; color: #f8f9fa; font-family: 'Inter', sans-serif; }
h1, h2, h3 { color: #00d2ff; }
.gradio-container { background: transparent !important; }
.dark \.box { background: rgba(255, 255, 255, 0.05); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; }
button.primary { background: linear-gradient(90deg, #00d2ff 0%, #3a7bd5 100%); border: none; font-weight: bold; }
button.primary:hover { background: linear-gradient(90deg, #3a7bd5 0%, #00d2ff 100%); box-shadow: 0 4px 15px rgba(0, 210, 255, 0.4); }
"""

with gr.Blocks(title="Sawt-ASR: Arabic Speech Recognition") as demo:
    gr.HTML("<div style='text-align: center; margin-bottom: 2rem;'><h1 style='font-size: 3rem; font-weight: 800; background: -webkit-linear-gradient(45deg, #00d2ff, #3a7bd5); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>Sawt-ASR Demo</h1><p style='font-size: 1.2rem; color: #a0aec0;'>State-of-the-art Arabic Speech Recognition powered by Whisper, XLS-R, and Conformer</p></div>")
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 🎙️ Input Settings")
            model_dropdown = gr.Dropdown(
                choices=list(MODEL_MAPPING.keys()),
                value=list(MODEL_MAPPING.keys())[0],
                label="Architecture (Lazy Loaded to save VRAM)"
            )
            audio_input = gr.Audio(type="filepath", label="Upload or Record Audio", interactive=True)
            reference_input = gr.Textbox(label="Reference Text (Optional for WER/CER calculation)", placeholder="Enter true transcription to calculate metrics...")
            submit_btn = gr.Button("Transcribe Audio", variant="primary", size="lg")
            
        with gr.Column(scale=1):
            gr.Markdown("### 📝 Results")
            transcription_output = gr.Textbox(label="Transcription", lines=5)
            with gr.Row():
                metrics_output = gr.Textbox(label="Metrics (WER/CER)")
                time_output = gr.Textbox(label="Processing Time")
                
    submit_btn.click(
        fn=process_audio,
        inputs=[audio_input, model_dropdown, reference_input],
        outputs=[transcription_output, metrics_output, time_output]
    )
    
if __name__ == "__main__":
    demo.launch(theme=gr.themes.Monochrome(), css=custom_css)
