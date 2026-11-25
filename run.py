"""Start the server.

python run.py            -> http://localhost:8000 (mic works on localhost)
python run.py --https    -> https://<laptop-LAN-IP>:8443 with a self-signed cert, for phones
"""

import argparse
import datetime as dt
import ipaddress
import socket
from pathlib import Path

import uvicorn

CERT_DIR = Path(__file__).resolve().parent / "certs"


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packets sent; just picks the outbound interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def ensure_cert(ip: str) -> tuple[Path, Path]:
    """Self-signed cert valid for localhost + the current LAN IP (regenerated if the IP changes)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    cert_path, key_path, ip_path = CERT_DIR / "cert.pem", CERT_DIR / "key.pem", CERT_DIR / "ip.txt"
    if cert_path.exists() and ip_path.exists() and ip_path.read_text() == ip:
        return cert_path, key_path
    CERT_DIR.mkdir(exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "live-english-copilot")])
    now = dt.datetime.now(dt.UTC)
    sans = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    if ip != "127.0.0.1":
        sans.append(x509.IPAddress(ipaddress.ip_address(ip)))
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=1))
        .not_valid_after(now + dt.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .sign(key, hashes.SHA256())
    )
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    ip_path.write_text(ip)
    return cert_path, key_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--https", action="store_true", help="serve on the LAN over HTTPS (phones)")
    p.add_argument("--port", type=int)
    p.add_argument("--reload", action="store_true")
    a = p.parse_args()

    if a.https:
        ip = lan_ip()
        cert, key = ensure_cert(ip)
        port = a.port or 8443
        print(f"\n  Open on your phone (same Wi-Fi):  https://{ip}:{port}")
        print("  Accept the self-signed certificate warning once.\n")
        uvicorn.run(
            "app.main:app",
            host="0.0.0.0",
            port=port,
            ssl_certfile=str(cert),
            ssl_keyfile=str(key),
            reload=a.reload,
        )
    else:
        port = a.port or 8000
        print(f"\n  Open:  http://localhost:{port}\n")
        uvicorn.run("app.main:app", host="127.0.0.1", port=port, reload=a.reload)


if __name__ == "__main__":
    main()
