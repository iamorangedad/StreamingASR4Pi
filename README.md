# 🎤 Raspberry Pi Real-time Streaming ASR System

A lightweight, real-time speech recognition system optimized for Raspberry Pi 4.0, powered by [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) with streaming transcription capabilities.

## ✨ Features

- **🚀 Real-time Streaming** - See transcription appear as you speak without waiting
- **⚡ ARM Optimized** - Specifically tuned for Raspberry Pi 4's ARM Cortex-A72 processor
- **🌐 Multilingual** - Supports Chinese, English, and bilingual models
- **💻 Lightweight** - Low memory footprint (~200-300MB) and CPU usage (~40-60% single core)
- **🔒 HTTPS Support** - Secure microphone access with auto-generated SSL certificates
- **📡 WebSocket API** - Easy integration with external applications
- **🎯 Low Latency** - Processing delay < 500ms

## 🎥 Demo
![system panel](./panel.png)
```
🎙️ User speaks: "Hello, how are you today?"
📝 Live output:   "Hello, how are" → "Hello, how are you" → "Hello, how are you today?"
```


## 📋 Requirements

### Hardware
- Raspberry Pi 4 (2GB RAM minimum, 4GB+ recommended)
- USB Microphone or audio input device
- MicroSD card (16GB+)

### Software
- Raspberry Pi OS (Bullseye or later)
- Python 3.8+
- Internet connection (for initial setup and model download)

## 🚀 Quick Start

### 1. Install System Dependencies

```bash
# Update system
sudo apt-get update
sudo apt-get upgrade -y

# Install required packages
sudo apt-get install -y python3-pip portaudio19-dev openssl
```

### 2. Install Python Dependencies

```bash
# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Install packages
pip install sherpa-onnx fastapi uvicorn gradio numpy scipy
```

### 3. Download ASR Model

Choose one of the following models:

#### Option A: Bilingual (Chinese + English) - Recommended
```bash
mkdir -p models
cd models
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2
tar -xvf sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2
cd ..
```

#### Option B: English Only
```bash
mkdir -p models
cd models
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2
tar -xvf sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2
cd ..
```

#### Option C: Chinese Only
```bash
mkdir -p models
cd models
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-zh-2023-10-17.tar.bz2
tar -xvf sherpa-onnx-streaming-zipformer-zh-2023-10-17.tar.bz2
cd ..
```

### 4. Update Model Path in Code

Edit `asr_raspberry_pi.py` and set the correct model directory in the `Config` class:

```python
class Config:
    # ... other settings ...
    
    # Update this to match your downloaded model
    MODEL_DIR = "./models/sherpa-onnx-streaming-paraformer-bilingual-zh-en"
```

### 5. Run the System

```bash
python3 asr_raspberry_pi.py
```

The system will:
1. Automatically generate SSL certificates (if needed)
2. Start the web server
3. Display access URLs

### 6. Access the Web Interface

Open your browser and navigate to:
```
https://192.168.1.XXX:8000
```
(Replace with your Raspberry Pi's actual IP address)

**Note:** On first access, you'll see a security warning. Click "Advanced" → "Proceed" to continue.

## 🔧 Configuration

### Model Settings

Edit the `Config` class in `asr_raspberry_pi.py`:

```python
class Config:
    SAMPLE_RATE = 16000           # Audio sample rate
    CHANNELS = 1                  # Mono audio
    CHUNK_DURATION_MS = 100       # Processing chunk size
    NUM_THREADS = 4               # CPU threads (match Pi's cores)
    MODEL_DIR = "./models/..."    # Path to model directory
```

### Performance Tuning

For better performance on Raspberry Pi:

```python
# Reduce chunk duration for lower latency (higher CPU usage)
CHUNK_DURATION_MS = 50

# Increase for lower CPU usage (higher latency)
CHUNK_DURATION_MS = 150

# Adjust threads based on workload
NUM_THREADS = 2  # Use fewer cores if running other services
```

## 🌐 API Usage

### WebSocket API

Connect to the WebSocket endpoint for real-time streaming:

```javascript
// Connect to WebSocket
const ws = new WebSocket('wss://192.168.1.XXX:8000/ws/transcribe');

// Send configuration
ws.onopen = () => {
  ws.send(JSON.stringify({ language: "auto" }));
};

// Receive transcriptions
ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  console.log(data.type, data.text);
};

// Send audio data (16kHz, 16-bit PCM, mono)
const audioData = new Int16Array(buffer);
ws.send(audioData.buffer);
```

### Response Types

```json
{
  "type": "status",
  "message": "Connected and ready for streaming"
}

{
  "type": "transcription",
  "text": "partial or final transcription",
  "full_text": "complete transcription so far",
  "timestamp": "2025-10-29T12:34:56.789"
}

{
  "type": "final_transcription",
  "text": "complete final transcription",
  "timestamp": "2025-10-29T12:34:56.789"
}
```

## 🔒 SSL Certificate Options

### Option 1: Auto-generated (Default)
The system automatically generates a self-signed certificate on first run.

### Option 2: Manual Generation
```bash
openssl req -x509 -newkey rsa:4096 -nodes \
  -keyout key.pem -out cert.pem -days 365 \
  -subj "/CN=raspberrypi.local"
```

### Option 3: SSH Tunnel (No SSL needed)
On your local computer:
```bash
ssh -L 8000:localhost:8000 pi@RASPBERRY_PI_IP
```
Then access `http://localhost:8000` in your browser.

## 📊 Performance Benchmarks

Tested on Raspberry Pi 4 (4GB):

| Metric | Value |
|--------|-------|
| Latency | < 500ms |
| CPU Usage | 40-60% (single core) |
| Memory Usage | 200-300MB |
| Real-time Factor | < 0.3 |
| Model Size | 60-100MB |

## 🛠️ Troubleshooting

### Microphone Access Error

**Problem:** "Media devices could not be accessed"

**Solutions:**
1. Use HTTPS (auto-configured)
2. Access via `https://PI_IP:8000` and accept security warning
3. Use SSH tunnel to access via localhost

### Cannot Access from Other Devices

**Problem:** Can't access from other computers on the network

**Solutions:**
```bash
# 1. Check Raspberry Pi IP
hostname -I

# 2. Check if service is running
sudo netstat -tulpn | grep 8000

# 3. Check firewall
sudo ufw allow 8000

# 4. Verify listening on all interfaces
# Should show 0.0.0.0:8000
```

### Model Not Found Error

**Problem:** "Model files not found"

**Solutions:**
1. Download model using commands in Quick Start section
2. Update `MODEL_DIR` in `Config` class to match downloaded model
3. Ensure all model files (encoder, decoder, tokens) are present

### High CPU Usage

**Problem:** CPU usage too high

**Solutions:**
```python
# In Config class:
CHUNK_DURATION_MS = 150  # Increase chunk size
NUM_THREADS = 2          # Reduce threads
```

### Audio Quality Issues

**Problem:** Poor transcription quality

**Solutions:**
1. Use better quality microphone
2. Reduce background noise
3. Try different model (bilingual model often better)
4. Check sample rate: `arecord -l`

## 📦 Project Structure

```
raspberry-pi-asr/
├── asr_raspberry_pi.py       # Main application
├── models/                    # ASR models directory
│   └── sherpa-onnx-*/        # Downloaded model files
├── cert.pem                   # SSL certificate (auto-generated)
├── key.pem                    # SSL private key (auto-generated)
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🔄 Systemd Service (Auto-start)

To run automatically on boot:

```bash
# Create service file
sudo nano /etc/systemd/system/asr.service
```

Add content:
```ini
[Unit]
Description=Raspberry Pi ASR Service
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/raspberry-pi-asr
ExecStart=/home/pi/raspberry-pi-asr/venv/bin/python3 asr_raspberry_pi.py
Restart=always

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl enable asr.service
sudo systemctl start asr.service
sudo systemctl status asr.service
```

## 📚 Model Information

### Available Models

| Model | Languages | Size | Speed | Quality |
|-------|-----------|------|-------|---------|
| Paraformer Bilingual | ZH + EN | ~60MB | ⚡⚡⚡ | ⭐⭐⭐ |
| Zipformer English | EN | ~80MB | ⚡⚡ | ⭐⭐⭐⭐ |
| Zipformer Bilingual | ZH + EN | ~100MB | ⚡⚡ | ⭐⭐⭐⭐ |

All models are from [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models).

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

### Development Setup

```bash
# Clone repository
git clone https://github.com/yourusername/raspberry-pi-asr.git
cd raspberry-pi-asr

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install in development mode
pip install -e .
```

## 📄 License

This project uses:
- **sherpa-onnx**: Apache License 2.0
- **FastAPI**: MIT License
- **Gradio**: Apache License 2.0

## 🙏 Acknowledgments

- [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) - Excellent ONNX-based speech recognition toolkit
- [FastAPI](https://fastapi.tiangolo.com/) - Modern web framework
- [Gradio](https://gradio.app/) - Easy-to-use ML interfaces

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/raspberry-pi-asr/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/raspberry-pi-asr/discussions)
- **sherpa-onnx**: [Official Documentation](https://k2-fsa.github.io/sherpa/)

## 🗺️ Roadmap

- [ ] Add speaker diarization
- [ ] Support for more languages
- [ ] Voice activity detection optimization
- [ ] Mobile app interface
- [ ] Docker container support
- [ ] Batch processing mode
- [ ] Custom model training guide

## 📊 Changelog

### Version 1.0.0 (2025-10-29)
- Initial release
- Real-time streaming transcription
- WebSocket API
- Auto SSL certificate generation
- Multi-language support
- Gradio web interface

---

**Made with ❤️ for Raspberry Pi community**

*For more information about sherpa-onnx models and capabilities, visit the [official repository](https://github.com/k2-fsa/sherpa-onnx).*