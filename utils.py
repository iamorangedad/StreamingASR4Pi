import socket
import os
import subprocess


# Get the Raspberry Pi's IP address
def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return "localhost"


# Generate a self-signed SSL certificate
def generate_ssl_cert():
    cert_file = "cert.pem"
    key_file = "key.pem"

    if not os.path.exists(cert_file) or not os.path.exists(key_file):
        print("Generating self-signed SSL certificate...")
        try:
            subprocess.run(
                [
                    "openssl",
                    "req",
                    "-x509",
                    "-newkey",
                    "rsa:4096",
                    "-keyout",
                    key_file,
                    "-out",
                    cert_file,
                    "-days",
                    "365",
                    "-nodes",
                    "-subj",
                    "/CN=raspberrypi.local",
                ],
                check=True,
                capture_output=True,
            )
            print("SSL certificate generated successfully")
            return cert_file, key_file
        except subprocess.CalledProcessError:
            print("SSL certificate generation failed, falling back to HTTP mode")
            return None, None
        except FileNotFoundError:
            print("openssl command not found, falling back to HTTP mode")
            print("   Installation: sudo apt-get install openssl")
            return None, None
    else:
        print("Using existing SSL certificate")
        return cert_file, key_file
