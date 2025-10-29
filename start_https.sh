#!/bin/bash

echo "Checking SSL certificate..."

# Check and generate SSL certificate
if [ ! -f "cert.pem" ] || [ ! -f "key.pem" ]; then
    echo "Generating SSL certificate..."
    openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem \
        -days 365 -nodes -subj "/CN=raspberrypi.local"
    
    if [ $? -eq 0 ]; then
        echo "SSL certificate generated successfully"
    else
        echo "Failed to generate SSL certificate"
        echo "Please install openssl: sudo apt-get install openssl"
        exit 1
    fi
else
    echo "SSL certificate already exists"
fi

# Get IP address
IP=$(hostname -I | awk '{print $1}')

echo ""
echo "Starting HTTPS server..."
echo ""
echo "Access URLs:"
echo "  Recommended: https://$IP:8000"
echo "  Alternative: https://raspberrypi.local:8000"
echo ""
echo "Warning: First access will show a security warning. Choose 'Proceed anyway' to continue."
echo ""

# Start the service
python3 asr_raspberry_pi.py