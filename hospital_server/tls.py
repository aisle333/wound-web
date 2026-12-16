"""HTTPS(TLS) 암호화용 인증서. 병원 서버와 촬영 기기가 각자 폴더의 certs/ 에 자기 인증서를 만든다.
촬영 기기는 병원 서버 인증서(hospital_server/certs/wound.crt)를 capture_device/certs/server.crt 로 복사해 두고 그것만 믿는다.

시연용 자체 서명 인증서라 브라우저가 처음 한 번 "안전하지 않음" 경고를 띄운다 → [고급] → [계속] 으로 들어가면
그 뒤 통신은 암호화된다. 기기 → 서버 전송은 이 인증서 파일만 믿도록 해서 가짜 서버로 새지 않게 한다.
실제 서비스에서는 도메인에 정식 인증서(예: Let's Encrypt)를 붙인다.
필요 패키지: pip install cryptography
"""
import os
import ssl

HERE = os.path.dirname(os.path.abspath(__file__))
CERT_DIR = os.path.join(HERE, "certs")
BASE = os.path.join(CERT_DIR, "wound")


def ensure_cert():
    """certs/wound.crt, wound.key 가 없으면 만든다. (인증서, 키) 경로를 돌려준다."""
    crt, key = BASE + ".crt", BASE + ".key"
    if not (os.path.exists(crt) and os.path.exists(key)):
        os.makedirs(CERT_DIR, exist_ok=True)
        from werkzeug.serving import make_ssl_devcert
        make_ssl_devcert(BASE, host="wound-demo")
    return crt, key


def server_context():
    crt, key = ensure_cert()
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(crt, key)
    return ctx


def client_context(cafile=None):
    """기기 → 서버. cafile(서버 인증서)만 믿는다. 주소(IP)가 인증서 이름과 달라도 되게 이름 확인은 끈다."""
    cafile = cafile or (BASE + ".crt")
    if not os.path.exists(cafile):
        return ssl.create_default_context()           # 정식 인증서 서버라면 기본 검증
    ctx = ssl.create_default_context(cafile=cafile)
    ctx.check_hostname = False
    return ctx
