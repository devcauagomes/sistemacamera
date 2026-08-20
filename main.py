"""
main.py
-------
Backend FastAPI: abre a câmera, roda a detecção de EPIs (via API do Roboflow
OU via modelo local, configurável abaixo) e expõe:

  GET /            -> frontend (index.html)
  GET /video_feed  -> stream MJPEG do vídeo já processado (com bounding boxes)
  GET /status      -> JSON com status de conformidade de cada pessoa

Para rodar:
    cd backend
    uvicorn main:app --host 0.0.0.0 --port 8000
"""

import os
import time
import threading

import cv2
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from camera import CameraStream
from detector import RoboflowAPIDetector, LocalYOLODetector, analyze_detections

# ---------------------------------------------------------------------- #
# CONFIGURAÇÃO GERAL
# ---------------------------------------------------------------------- #

# Fonte da câmera:
#   0                              -> webcam padrão do computador
#   "rtsp://usuario:senha@ip/..."  -> câmera IP / RTSP
CAMERA_SOURCE = "rtsp://admin:admin@192.168.1.10:554/live/ch0"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")

# Aumentar resolução e qualidade para o modelo ter mais detalhes para processar
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 24          
JPEG_QUALITY = 95        # Máxima fidelidade para não perder detalhes de EPIs pequenos

# Limiares rigorosos para eliminar detecções falsas (Falsos Positivos)
CONF_THRESHOLD = 0.50    # Só processa se o modelo tiver 50% de certeza absoluta
HIGH_CONF = 0.75      # confiança mínima para considerar um EPI/pessoa "confirmado"

# ---------------------------------------------------------------------- #
# ESCOLHA DO BACKEND DE DETECÇÃO
# ---------------------------------------------------------------------- #
# "roboflow_api"  -> usa a API hospedada do Roboflow (sem baixar .pt)
# "local_model"   -> usa um modelo .pt local em models/ppe_model.pt
DETECTION_BACKEND = "roboflow_api"

# --- Config da API do Roboflow (usado se DETECTION_BACKEND == "roboflow_api") ---
# Pegue sua API key gratuita em: https://app.roboflow.com -> Settings -> API Keys
# Por segurança, prefira definir via variável de ambiente:
#   export ROBOFLOW_API_KEY="skBx5lv0ozRHKLmLCy6rh"
# --- Config da API do Roboflow ---
ROBOFLOW_API_KEY = "9GyYlKS10Sowi9B8jAot"
ROBOFLOW_MODEL_ID = "ppe-8k2vo/3"
ROBOFLOW_API_URL = "https://detect.roboflow.com"

# Intervalo (segundos) entre chamadas à API. O vídeo continua fluido a
# TARGET_FPS; as caixas detectadas só são atualizadas nesse intervalo.
# Baixe esse valor para detecção mais "ao vivo" (mais chamadas de API =
# mais uso de cota); suba para poupar cota/latência.
API_INFERENCE_INTERVAL = 1.0

# --- Config do modelo local (usado se DETECTION_BACKEND == "local_model") ---
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "ppe_model.pt")

# ---------------------------------------------------------------------- #
# INICIALIZAÇÃO
# ---------------------------------------------------------------------- #

app = FastAPI(title="PPE Monitor - Prova de Conceito")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

camera = CameraStream(CAMERA_SOURCE, width=FRAME_WIDTH, height=FRAME_HEIGHT).start()

if DETECTION_BACKEND == "roboflow_api":
    detector = RoboflowAPIDetector(
        api_key=ROBOFLOW_API_KEY,
        model_id=ROBOFLOW_MODEL_ID,
        api_url=ROBOFLOW_API_URL,
        conf_threshold=CONF_THRESHOLD,
    )
    detection_interval = API_INFERENCE_INTERVAL
else:
    detector = LocalYOLODetector(MODEL_PATH, conf_threshold=CONF_THRESHOLD)
    detection_interval = 0  # roda o mais rápido possível

state_lock = threading.Lock()
latest_jpeg = None
latest_status = {
    "model_ready": detector.is_ready,
    "people_count": 0,
    "people": [],
    "timestamp": time.time(),
}

detection_lock = threading.Lock()
latest_detections = []
latest_people = []

COLOR_OK = (0, 200, 0)       # verde   (BGR)
COLOR_BAD = (0, 0, 255)      # vermelho
COLOR_WARN = (0, 200, 255)   # amarelo/laranja
COLOR_OTHER = (200, 200, 200)


def status_color(status):
    return {
        "CONFORME": COLOR_OK,
        "NAO_CONFORME": COLOR_BAD,
        "INCONCLUSIVO": COLOR_WARN,
    }.get(status, COLOR_WARN)


def draw_overlay(frame, detections, people):
    for d in detections:
        if d["canon"] == "person":
            continue
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_OTHER, 1)
        label = f'{d["name"]} {d["conf"] * 100:.0f}%'
        cv2.putText(frame, label, (x1, max(y1 - 6, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_OTHER, 1, cv2.LINE_AA)

    for p in people:
        x1, y1, x2, y2 = map(int, p["box"])
        color = status_color(p["status"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f'PESSOA #{p["id"]} - {p["status"]} ({p["conf"] * 100:.0f}%)'
        cv2.putText(frame, label, (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    if not detector.is_ready:
        cv2.putText(frame, "DETECTOR NAO CONFIGURADO (veja backend/main.py)",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_BAD, 2, cv2.LINE_AA)

    return frame


def detection_loop():
    """
    Loop separado, que roda a detecção (local ou via API) no seu próprio
    ritmo. Para a API do Roboflow, isso evita travar o vídeo esperando
    a resposta de rede a cada frame.
    """
    global latest_detections, latest_people

    while True:
        start = time.time()

        frame = camera.read()
        if frame is None:
            time.sleep(0.05)
            continue

        detections = detector.infer(frame)
        people = analyze_detections(detections, high_conf=HIGH_CONF)

        with detection_lock:
            latest_detections = detections
            latest_people = people

        elapsed = time.time() - start
        sleep_time = detection_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            time.sleep(0.001)  # cede a CPU mesmo em modo local "sem intervalo"


def display_loop():
    """Loop de vídeo: sempre fluido a TARGET_FPS, desenhando as últimas
    detecções disponíveis (que podem vir de um frame um pouco anterior)."""
    global latest_jpeg, latest_status
    frame_interval = 1.0 / TARGET_FPS

    while True:
        loop_start = time.time()

        frame = camera.read()
        if frame is None:
            time.sleep(0.05)
            continue

        with detection_lock:
            detections = latest_detections
            people = latest_people

        frame = draw_overlay(frame, detections, people)

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            with state_lock:
                latest_jpeg = buf.tobytes()
                latest_status = {
                    "model_ready": detector.is_ready,
                    "people_count": len(people),
                    "people": people,
                    "timestamp": time.time(),
                }

        elapsed = time.time() - loop_start
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)


threading.Thread(target=detection_loop, daemon=True).start()
threading.Thread(target=display_loop, daemon=True).start()


# ---------------------------------------------------------------------- #
# ROTAS
# ---------------------------------------------------------------------- #

def mjpeg_generator():
    frame_interval = 1.0 / TARGET_FPS
    while True:
        with state_lock:
            jpeg = latest_jpeg
        if jpeg is None:
            time.sleep(0.05)
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
        time.sleep(frame_interval)


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/status")
def status():
    with state_lock:
        return JSONResponse(latest_status)


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))
