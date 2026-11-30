#!/usr/bin/env bash
# FedMed - generate the PKI for mutual TLS on the Flower gRPC channel.
#
#   ca.crt / ca.key               FedMed root CA (keep ca.key offline; never commit it)
#   server.pem / server.key       Flower server cert (serverAuth, SAN 127.0.0.1 + localhost)
#   hospital{1..N}.pem / .key     one client cert per hospital (clientAuth)
#
# Usage: backend/privacy/generate_certs.sh [num_hospitals=3] [server_ip=127.0.0.1]
# Output folder: $FEDMED_CERTS_DIR if set, else backend/privacy/.certs
set -euo pipefail

NUM_HOSPITALS="${1:-3}"
SERVER_IP="${2:-127.0.0.1}"
CERTS_DIR="${FEDMED_CERTS_DIR:-$(cd "$(dirname "$0")" && pwd)/.certs}"
DAYS=365
mkdir -p "$CERTS_DIR"
umask 077   # private keys readable by the owner only

echo "Generating FedMed root CA..."
openssl req -x509 -nodes -days "$DAYS" -newkey rsa:3072 -sha256 \
    -keyout "$CERTS_DIR/ca.key" -out "$CERTS_DIR/ca.crt" \
    -subj "/O=FedMed/CN=FedMed Root CA" \
    -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign"

sign() {  # name, subject, extensions
    local name="$1" subj="$2" ext="$3"
    openssl req -nodes -newkey rsa:2048 -sha256 \
        -keyout "$CERTS_DIR/$name.key" -out "$CERTS_DIR/$name.csr" -subj "$subj"
    openssl x509 -req -days "$DAYS" -sha256 -in "$CERTS_DIR/$name.csr" \
        -CA "$CERTS_DIR/ca.crt" -CAkey "$CERTS_DIR/ca.key" -CAcreateserial \
        -out "$CERTS_DIR/$name.pem" -extfile <(printf "%s" "$ext")
    rm -f "$CERTS_DIR/$name.csr"
}

echo "Generating Flower server certificate..."
sign server "/O=FedMed/CN=fedmed-server" \
    "subjectAltName=IP:${SERVER_IP},IP:127.0.0.1,DNS:localhost
extendedKeyUsage=serverAuth
keyUsage=critical,digitalSignature,keyEncipherment"

for i in $(seq 1 "$NUM_HOSPITALS"); do
    echo "Generating client certificate for hospital $i..."
    sign "hospital$i" "/O=FedMed/OU=Hospital Node/CN=hospital$i" \
        "extendedKeyUsage=clientAuth
keyUsage=critical,digitalSignature,keyEncipherment"
done

chmod 644 "$CERTS_DIR"/*.crt "$CERTS_DIR"/*.pem
echo "Certificates written to $CERTS_DIR (ignored by git)."
ls -la "$CERTS_DIR"
