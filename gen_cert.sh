# Generate private key and certificate (in one step)
openssl req -x509 -newkey rsa:4096 -nodes \
  -keyout key.pem -out cert.pem -days 365 \
  -subj "/C=CN/ST=State/L=City/O=Organization/CN=raspberrypi.local"

# Or generate step by step
# 1. Generate private key
openssl genrsa -out key.pem 4096

# 2. Generate certificate signing request
openssl req -new -key key.pem -out cert.csr \
  -subj "/C=CN/ST=State/L=City/O=Organization/CN=raspberrypi.local"

# 3. Generate self-signed certificate
openssl x509 -req -days 365 -in cert.csr -signkey key.pem -out cert.pem