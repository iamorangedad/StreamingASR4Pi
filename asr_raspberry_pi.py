"""
Real-time Streaming ASR System for Raspberry Pi 4.0
Using sherpa-onnx models optimized for ARM architecture
"""

import asyncio
import numpy as np
import gradio as gr
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, Dict, Any
import json
import threading
from datetime import datetime
from pathlib import Path

# sherpa-onnx for lightweight ASR on Raspberry Pi
import sherpa_onnx

from utils import get_local_ip, generate_ssl_cert


# Configuration for Raspberry Pi 4.0
class Config:
    SAMPLE_RATE = 16000
    CHANNELS = 1
    CHUNK_DURATION_MS = 100  # Process every 100ms for better Pi performance
    CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)

    # Streaming settings
    MIN_AUDIO_LENGTH = 0.5  # Minimum seconds before first transcription

    # Model paths - download from https://github.com/k2-fsa/sherpa-onnx/releases
    # Using streaming paraformer model (recommended for Raspberry Pi)
    MODEL_DIR = "./models/sherpa-onnx-streaming-paraformer-bilingual-zh-en"

    # Alternative model directories (uncomment to use):
    # MODEL_DIR = "./models/sherpa-onnx-streaming-zipformer-en-2023-06-26"
    # MODEL_DIR = "./models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"

    # Performance tuning for Raspberry Pi
    NUM_THREADS = 4  # Raspberry Pi 4 has 4 cores
    PROVIDER = "cpu"  # Use CPU for ARM architecture


class SherpaOnnxRecognizer:
    """Sherpa-ONNX based speech recognizer optimized for Raspberry Pi"""

    def __init__(self):
        print("Initializing Sherpa-ONNX recognizer...")
        print(f"Model directory: {Config.MODEL_DIR}")

        # Check if model directory exists
        if not Path(Config.MODEL_DIR).exists():
            self._print_download_instructions()
            raise FileNotFoundError(f"Model directory not found: {Config.MODEL_DIR}")

        # Detect model type and configure accordingly
        self.recognizer = self._create_recognizer()
        print("Sherpa-ONNX recognizer initialized successfully")

    def _create_recognizer(self):
        """Create recognizer based on available model files"""
        model_dir = Path(Config.MODEL_DIR)

        # Check for different model types
        if (model_dir / "encoder.onnx").exists():
            # Streaming Paraformer model
            return self._create_paraformer_recognizer()
        elif (model_dir / "encoder-epoch-99-avg-1.onnx").exists():
            # Streaming Zipformer model
            return self._create_zipformer_recognizer()
        else:
            # Try to auto-detect
            onnx_files = list(model_dir.glob("*.onnx"))
            if onnx_files:
                print(f"Found ONNX files: {[f.name for f in onnx_files]}")
                # Try paraformer first
                try:
                    return self._create_paraformer_recognizer()
                except:
                    pass
                # Then try zipformer
                try:
                    return self._create_zipformer_recognizer()
                except:
                    pass

            self._print_download_instructions()
            raise FileNotFoundError("Could not detect valid model files")

    def _create_paraformer_recognizer(self):
        """Create streaming paraformer recognizer"""
        print("Loading Streaming Paraformer model...")

        recognizer = sherpa_onnx.OnlineRecognizer.from_paraformer(
            encoder=f"{Config.MODEL_DIR}/encoder.onnx",
            decoder=f"{Config.MODEL_DIR}/decoder.onnx",
            tokens=f"{Config.MODEL_DIR}/tokens.txt",
            num_threads=Config.NUM_THREADS,
            sample_rate=Config.SAMPLE_RATE,
            feature_dim=80,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=2.4,
            rule2_min_trailing_silence=1.2,
            rule3_min_utterance_length=20,
        )
        print("Paraformer model loaded")
        return recognizer

    def _create_zipformer_recognizer(self):
        """Create streaming zipformer recognizer"""
        print("Loading Streaming Zipformer model...")

        # Find model files
        model_dir = Path(Config.MODEL_DIR)
        encoder = list(model_dir.glob("encoder*.onnx"))[0]
        decoder = list(model_dir.glob("decoder*.onnx"))[0]
        joiner = list(model_dir.glob("joiner*.onnx"))[0]
        tokens = model_dir / "tokens.txt"

        recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            tokens=str(tokens),
            num_threads=Config.NUM_THREADS,
            sample_rate=Config.SAMPLE_RATE,
            feature_dim=80,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=2.4,
            rule2_min_trailing_silence=1.2,
            rule3_min_utterance_length=20,
        )
        print("Zipformer model loaded")
        return recognizer

    def _print_download_instructions(self):
        """Print instructions for downloading models"""
        print("\n" + "=" * 70)
        print("Model files not found!")
        print("=" * 70)
        print("\nPlease download one of the recommended models below:")
        print("\n1. Streaming Paraformer (Bilingual ZH-EN, Recommended):")
        print(
            "   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2"
        )
        print("   tar -xvf sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2")
        print("   mv sherpa-onnx-streaming-paraformer-bilingual-zh-en models/")

        print("\n2. Streaming Zipformer English:")
        print(
            "   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2"
        )
        print("   tar -xvf sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2")
        print("   mv sherpa-onnx-streaming-zipformer-en-2023-06-26 models/")

        print("\n3. Streaming Zipformer Bilingual:")
        print(
            "   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2"
        )
        print(
            "   tar -xvf sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2"
        )
        print(
            "   mv sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20 models/"
        )

        print(
            "\nMore models: https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models"
        )
        print("=" * 70 + "\n")

    def create_stream(self):
        """Create a new recognition stream"""
        return self.recognizer.create_stream()


class StreamingAudioBuffer:
    """Manages audio buffering for streaming transcription"""

    def __init__(self, recognizer: SherpaOnnxRecognizer):
        self.recognizer = recognizer
        self.stream = recognizer.create_stream()
        self.last_result = ""
        self.final_results = []

    def add_chunk(self, audio_chunk: np.ndarray) -> tuple[Optional[str], bool]:
        """
        Add audio chunk and return (partial_result, is_endpoint)

        Returns:
            tuple: (transcription_text, is_final)
        """
        # Ensure audio is float32
        if audio_chunk.dtype != np.float32:
            audio_chunk = audio_chunk.astype(np.float32)

        # Feed audio to stream
        self.stream.accept_waveform(Config.SAMPLE_RATE, audio_chunk)

        # Decode stream
        while self.recognizer.recognizer.is_ready(self.stream):
            self.recognizer.recognizer.decode_stream(self.stream)

        # Get current result
        text = self.recognizer.recognizer.get_result(self.stream)

        # Check for endpoint (end of utterance)
        is_endpoint = self.recognizer.recognizer.is_endpoint(self.stream)

        if is_endpoint and text:
            # Save final result
            self.final_results.append(text)
            self.last_result = text

            # Reset stream for next utterance
            self.recognizer.recognizer.reset(self.stream)

            return text, True
        elif text and text != self.last_result:
            # Partial result
            self.last_result = text
            return text, False

        return None, False

    def get_full_text(self) -> str:
        """Get all final transcriptions"""
        return " ".join(self.final_results)

    def finalize(self) -> Optional[str]:
        """Get final result from remaining audio"""
        # Input end signal
        self.stream.input_finished()

        # Decode remaining audio
        while self.recognizer.recognizer.is_ready(self.stream):
            self.recognizer.recognizer.decode_stream(self.stream)

        final_text = self.recognizer.recognizer.get_result(self.stream)

        if final_text:
            self.final_results.append(final_text)

        return self.get_full_text()


class StreamingASRProcessor:
    """Main streaming ASR processing pipeline for Raspberry Pi"""

    def __init__(self):
        self.recognizer = SherpaOnnxRecognizer()
        self.clients: Dict[str, Dict[str, Any]] = {}

    def register_client(self, client_id: str):
        """Register a new client"""
        self.clients[client_id] = {
            "buffer": StreamingAudioBuffer(self.recognizer),
            "transcriptions": [],
            "partial_text": "",
        }
        print(f"Client registered: {client_id}")

    def unregister_client(self, client_id: str):
        """Remove a client"""
        if client_id in self.clients:
            del self.clients[client_id]
            print(f"Client unregistered: {client_id}")

    def process_audio_chunk(
        self, client_id: str, audio_data: np.ndarray
    ) -> tuple[Optional[str], str]:
        """
        Process audio chunk and return (transcription, status)

        Returns:
            tuple: (transcription_text or None, status_message)
        """
        if client_id not in self.clients:
            return None, "Client not registered"

        client = self.clients[client_id]
        buffer = client["buffer"]

        # Process chunk
        text, is_final = buffer.add_chunk(audio_data)

        if is_final and text:
            # Final result for this utterance
            client["transcriptions"].append(text)
            status = f"Segment complete: {len(client['transcriptions'])} total"
            return text, status
        elif text:
            # Partial result
            client["partial_text"] = text
            status = f"Listening... (partial)"
            return text, status

        return None, "Listening..."

    def get_full_text(self, client_id: str) -> str:
        """Get complete transcription so far"""
        if client_id not in self.clients:
            return ""

        client = self.clients[client_id]
        final_parts = client["transcriptions"]
        partial = client.get("partial_text", "")

        # Combine final results and current partial
        if partial and partial not in final_parts:
            return " ".join(final_parts + [partial])
        return " ".join(final_parts)

    def finalize_client(self, client_id: str) -> Optional[str]:
        """Get final transcription for remaining audio"""
        if client_id not in self.clients:
            return None

        client = self.clients[client_id]
        final_text = client["buffer"].finalize()
        return final_text


# Initialize ASR processor
asr_processor = StreamingASRProcessor()

# FastAPI app
app = FastAPI(title="Raspberry Pi Streaming ASR System")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.websocket("/ws/transcribe")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time streaming transcription"""
    await websocket.accept()
    client_id = f"client_{id(websocket)}"

    try:
        # Wait for configuration (optional)
        config_msg = await websocket.receive_text()
        config = json.loads(config_msg)

        # Register client
        asr_processor.register_client(client_id)

        await websocket.send_json(
            {"type": "status", "message": "Connected and ready for streaming"}
        )

        # Process audio stream
        while True:
            data = await websocket.receive_bytes()

            # Convert bytes to numpy array
            audio_np = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0

            # Process chunk
            transcription, status = asr_processor.process_audio_chunk(
                client_id, audio_np
            )

            # Send transcription if available
            if transcription:
                full_text = asr_processor.get_full_text(client_id)
                await websocket.send_json(
                    {
                        "type": "transcription",
                        "text": transcription,
                        "full_text": full_text,
                        "timestamp": datetime.now().isoformat(),
                    }
                )

    except WebSocketDisconnect:
        print(f"Client {client_id} disconnected")
    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()
    finally:
        # Get final transcription
        final_text = asr_processor.finalize_client(client_id)
        if final_text:
            try:
                await websocket.send_json(
                    {
                        "type": "final_transcription",
                        "text": final_text,
                        "timestamp": datetime.now().isoformat(),
                    }
                )
            except:
                pass

        # Unregister client
        asr_processor.unregister_client(client_id)


# Gradio Interface
def create_gradio_interface():
    """Create Gradio interface for Raspberry Pi"""

    def transcribe_streaming(audio_chunk):
        """Process streaming audio in real-time"""
        if audio_chunk is None:
            return "", "Waiting for audio..."

        # Generate unique client ID
        if not hasattr(transcribe_streaming, "client_id"):
            transcribe_streaming.client_id = (
                f"gradio_{threading.get_ident()}_{datetime.now().timestamp()}"
            )
            transcribe_streaming.initialized = False
            transcribe_streaming.chunk_count = 0
            print(f"New streaming session: {transcribe_streaming.client_id}")

        client_id = transcribe_streaming.client_id
        transcribe_streaming.chunk_count += 1

        # Initialize client
        if not transcribe_streaming.initialized:
            asr_processor.register_client(client_id)
            transcribe_streaming.initialized = True

        try:
            # Handle audio input
            if isinstance(audio_chunk, tuple):
                sample_rate, audio_data = audio_chunk
            else:
                sample_rate = Config.SAMPLE_RATE
                audio_data = audio_chunk

            if audio_data is None or len(audio_data) == 0:
                return "", f"Chunk {transcribe_streaming.chunk_count}"

            # Convert to numpy array
            if not isinstance(audio_data, np.ndarray):
                audio_data = np.array(audio_data)

            # Convert to mono if stereo
            if len(audio_data.shape) > 1:
                audio_data = audio_data.mean(axis=1)

            # Resample if needed
            if sample_rate != Config.SAMPLE_RATE:
                from scipy import signal

                num_samples = int(len(audio_data) * Config.SAMPLE_RATE / sample_rate)
                audio_data = signal.resample(audio_data, num_samples)

            # Normalize to float32 [-1, 1]
            if audio_data.dtype == np.int16:
                audio_data = audio_data.astype(np.float32) / 32768.0
            elif audio_data.dtype != np.float32:
                audio_data = audio_data.astype(np.float32)

            if np.abs(audio_data).max() > 1.0:
                audio_data = audio_data / np.abs(audio_data).max()

            # Process chunk
            transcription, status = asr_processor.process_audio_chunk(
                client_id, audio_data
            )

            # Get full text
            full_text = asr_processor.get_full_text(client_id)

            return full_text, status

        except Exception as e:
            error_msg = f"Error: {str(e)}"
            print(error_msg)
            import traceback

            traceback.print_exc()
            return "", error_msg

    # Create interface
    with gr.Blocks(title="Raspberry Pi Streaming ASR") as demo:
        gr.Markdown(
            """
        # Real-time Speech Recognition System for Raspberry Pi
        ### Powered by Sherpa-ONNX (ARM Optimized)
        
        Lightweight real-time speech recognition system optimized for Raspberry Pi 4.0
        
        **Features:**
        - High-performance on ARM architecture, low latency
        - Supports bilingual Chinese-English recognition
        - End-to-end streaming recognition
        - Lightweight model, low resource usage
        """
        )

        with gr.Row():
            with gr.Column():
                audio_input = gr.Audio(
                    sources=["microphone"],
                    type="numpy",
                    label="Record (Streaming Mode)",
                    streaming=True,
                )

                with gr.Row():
                    clear_btn = gr.Button("Reset", variant="secondary")
                    status_box = gr.Textbox(
                        label="Status",
                        value="Ready - Start recording",
                        interactive=False,
                        max_lines=1,
                    )

            with gr.Column():
                output = gr.Textbox(
                    label="Real-time Transcription",
                    placeholder="Start speaking, transcription will appear in real time...",
                    lines=15,
                    max_lines=20,
                )

        gr.Markdown(
            """
        ### System Info
        - **Sample Rate**: 16kHz
        - **Processor**: ARM Cortex-A72 (4-core)
        - **Model**: Sherpa-ONNX Streaming
        - **Latency**: < 500ms
        
        ### WebSocket API
        Connect to `ws://raspberrypi.local:8000/ws/transcribe`
        
        Send config message: `{"language": "auto"}`
        
        Then stream 16kHz, 16-bit PCM audio data
        """
        )

        # Set up streaming
        audio_input.stream(
            fn=transcribe_streaming,
            inputs=[audio_input],
            outputs=[output, status_box],
        )

        # Clear button
        def clear_session():
            if hasattr(transcribe_streaming, "client_id"):
                client_id = transcribe_streaming.client_id
                asr_processor.unregister_client(client_id)
                delattr(transcribe_streaming, "client_id")
                if hasattr(transcribe_streaming, "initialized"):
                    delattr(transcribe_streaming, "initialized")
                if hasattr(transcribe_streaming, "chunk_count"):
                    delattr(transcribe_streaming, "chunk_count")
            return "", "Ready - Start recording"

        clear_btn.click(
            fn=clear_session,
            inputs=None,
            outputs=[output, status_box],
        )

    return demo


# Mount Gradio to FastAPI
demo = create_gradio_interface()
app = gr.mount_gradio_app(app, demo, path="/")


if __name__ == "__main__":
    import uvicorn
    import socket
    import os
    import subprocess

    local_ip = get_local_ip()

    # Try to generate SSL certificate
    cert_file, key_file = generate_ssl_cert()

    print("\n" + "=" * 70)
    print("Raspberry Pi 4.0 Real-time Speech Recognition System Starting...")
    print("=" * 70)
    print(f"CPU Threads: {Config.NUM_THREADS}")
    print(f"Sample Rate: {Config.SAMPLE_RATE}Hz")
    print(f"Model: Sherpa-ONNX Streaming")
    print("=" * 70)

    if cert_file and key_file:
        print(f"\nHTTPS Mode (Recommended)")
        print(f"Local Access: https://localhost:8000")
        print(f"LAN Access: https://{local_ip}:8000")
        print(f"Hostname Access: https://raspberrypi.local:8000")
        print(f"\nWarning: First visit will show certificate warning")
        print(f"   Click 'Advanced' → 'Proceed' to continue")
        print(f"\nWebSocket API: wss://{local_ip}:8000/ws/transcribe")
    else:
        print(f"\nHTTP Mode (localhost only)")
        print(f"Local Access: http://localhost:8000")
        print(f"LAN Access: http://{local_ip}:8000")
        print(f"\nWarning: Microphone may not work when accessing via IP")
        print(f"   Solutions:")
        print(f"   1. Install openssl: sudo apt-get install openssl")
        print(f"   2. Restart the program to generate SSL certificate")
        print(f"   3. Or use SSH tunnel: ssh -L 8000:localhost:8000 pi@{local_ip}")

    print("=" * 70)
    print("\nTip: Start speaking, transcription will appear in real time!")
    print("=" * 70 + "\n")

    # Start server
    if cert_file and key_file:
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=8000,
            ssl_keyfile=key_file,
            ssl_certfile=cert_file,
            log_level="info",
        )
    else:
        uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
