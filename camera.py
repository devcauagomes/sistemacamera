"""
camera.py
----------
Captura de vídeo em thread separada, sempre entregando o frame mais recente.
Isso evita acúmulo de buffer (latência) e permite reconexão automática
tanto para webcam (índice inteiro) quanto para câmera IP/RTSP (string de URL).
"""

import time
import threading
import cv2


class CameraStream:
    def __init__(self, source, width=None, height=None, reconnect_delay=2.0):
        """
        source: 0 (webcam) ou string "rtsp://..." / "http://..." (câmera IP)
        """
        self.source = source
        self.width = width
        self.height = height
        self.reconnect_delay = reconnect_delay

        self.cap = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.last_ok = False

        self._open()

    def _open(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass

        self.cap = cv2.VideoCapture(self.source)

        if self.width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        # Reduz buffer interno para diminuir latência (funciona em boa parte
        # dos backends; se não suportado, é ignorado silenciosamente).
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        self.last_ok = self.cap.isOpened()
        if self.last_ok:
            print(f"[camera] Conectado à fonte: {self.source}")
        else:
            print(f"[camera] Não foi possível abrir a fonte: {self.source}")

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        return self

    def _update(self):
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                print(f"[camera] Fonte '{self.source}' indisponível. Tentando reconectar em "
                      f"{self.reconnect_delay}s...")
                time.sleep(self.reconnect_delay)
                self._open()
                continue

            ok, frame = self.cap.read()
            if not ok or frame is None:
                print("[camera] Falha ao ler frame. Reconectando...")
                time.sleep(self.reconnect_delay)
                self._open()
                continue

            # Inverte o frame horizontalmente (efeito espelho)
            frame = cv2.flip(frame, 1)

            with self.lock:
                self.frame = frame

    def read(self):
        """Retorna uma cópia do frame mais recente (ou None se ainda não houver)."""
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1)
        if self.cap is not None:
            self.cap.release()