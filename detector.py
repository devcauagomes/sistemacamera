"""
detector.py
-----------
Duas formas de detectar EPIs, escolhidas em main.py (DETECTION_BACKEND):

1) RoboflowAPIDetector  -> usa a API hospedada do Roboflow (inference_sdk).
   Não precisa baixar nenhum arquivo .pt. Cada frame é enviado para a nuvem
   e a resposta traz as detecções. Requer internet e uma API key gratuita.

2) LocalYOLODetector    -> roda um modelo .pt local via Ultralytics,
   sem depender de internet. Usado se você depois baixar/treinar seu
   próprio ppe_model.pt.

Ambos devolvem o mesmo formato de detecção, e a lógica de associação
EPI <-> pessoa (analyze_detections) é compartilhada entre os dois.
"""

import os
import unicodedata


# Palavras-chave usadas para identificar cada categoria a partir do nome
# de classe devolvido pelo modelo (local ou da API).
CLASS_SYNONYMS = {
    "person": ["person", "pessoa"],
    "capacete": ["helmet", "hardhat", "hard hat", "capacete", "head"],
    "oculos": ["glasses", "goggles", "oculos", "eyewear", "eye protection", "safety glasses"],
    "colete": ["vest", "colete"],
    "luvas": ["glove", "gloves", "luva"],
}

# EPIs obrigatórios para considerar uma pessoa "CONFORME".
# Ajuste conforme os EPIs exigidos no seu ambiente e as classes do seu modelo.
REQUIRED_PPE = ["capacete", "oculos", "colete", "luvas"]


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )
    return text


def classify_name(name: str) -> str:
    """Mapeia o nome de uma classe (do modelo local ou da API) para a
    categoria canônica usada pelo sistema."""
    norm = _normalize(str(name))
    for canon, keywords in CLASS_SYNONYMS.items():
        if any(_normalize(k) in norm for k in keywords):
            return canon
    return "other"


def _center_inside(inner_box, outer_box, margin_ratio=0.25):
    """Verifica se o centro de `inner_box` está dentro de `outer_box`
    expandida por uma margem (capacete/óculos ficam acima da cabeça,
    luvas nas extremidades dos braços, etc)."""
    ix1, iy1, ix2, iy2 = inner_box
    cx, cy = (ix1 + ix2) / 2, (iy1 + iy2) / 2

    ox1, oy1, ox2, oy2 = outer_box
    w, h = ox2 - ox1, oy2 - oy1
    ox1 -= w * margin_ratio
    ox2 += w * margin_ratio
    oy1 -= h * margin_ratio
    oy2 += h * margin_ratio

    return ox1 <= cx <= ox2 and oy1 <= cy <= oy2


def analyze_detections(detections, high_conf=0.6):
    """
    Recebe as detecções cruas de um frame (já com campo "canon" preenchido)
    e retorna, para cada pessoa, o status de conformidade dos EPIs.
    """
    persons = [d for d in detections if d["canon"] == "person"]
    ppe_items = [d for d in detections if d["canon"] != "person"]

    people_status = []
    for i, person in enumerate(sorted(persons, key=lambda p: p["box"][0])):
        entry = {
            "id": i + 1,
            "box": person["box"],
            "conf": person["conf"],
            "items": {},
            "others": [],
            "status": None,
        }

        if person["conf"] < high_conf:
            entry["status"] = "INCONCLUSIVO"

        nearby = [it for it in ppe_items if _center_inside(it["box"], person["box"])]

        ambiguous = False
        for req in REQUIRED_PPE:
            matches = [it for it in nearby if it["canon"] == req]
            if not matches:
                entry["items"][req] = {"present": False, "conf": None}
                continue
            best = max(matches, key=lambda m: m["conf"])
            if best["conf"] < high_conf:
                ambiguous = True
                entry["items"][req] = {"present": None, "conf": best["conf"]}
            else:
                entry["items"][req] = {"present": True, "conf": best["conf"]}

        entry["others"] = [
            {"name": it["name"], "conf": it["conf"]}
            for it in nearby if it["canon"] == "other"
        ]

        if entry["status"] is None:
            if ambiguous:
                entry["status"] = "INCONCLUSIVO"
            elif all(v["present"] for v in entry["items"].values()):
                entry["status"] = "CONFORME"
            else:
                entry["status"] = "NAO_CONFORME"

        people_status.append(entry)

    return people_status


# ---------------------------------------------------------------------- #
# BACKEND 1: API hospedada do Roboflow (sem baixar .pt)
# ---------------------------------------------------------------------- #

class RoboflowAPIDetector:
    def __init__(self, api_key, model_id, api_url="https://detect.roboflow.com",
                 conf_threshold=0.35):
        self.model_id = model_id
        self.conf_threshold = conf_threshold
        self._ready = False
        self._client = None

        if not api_key:
            print("[detector] AVISO: ROBOFLOW_API_KEY não configurada. "
                  "Defina em backend/main.py ou na variável de ambiente ROBOFLOW_API_KEY.")
            return

        try:
            from inference_sdk import InferenceHTTPClient
            self._client = InferenceHTTPClient(api_url=api_url, api_key=api_key)
            self._ready = True
            print(f"[detector] Usando API do Roboflow (detect.roboflow.com). model_id='{model_id}'")
        except ImportError:
            print("[detector] AVISO: pacote 'inference-sdk' não instalado. "
                  "Rode: pip install inference-sdk")
        except Exception as e:
            print(f"[detector] Erro ao inicializar Inference SDK: {e}")

    @property
    def is_ready(self):
        return self._ready

    def infer(self, frame):
        if not self.is_ready:
            return []

        try:
            # O SDK moderno aceita o frame (numpy array) diretamente via memória
            result = self._client.infer(frame, model_id=self.model_id)
        except Exception as e:
            print(f"[detector] Erro ao chamar a API do Roboflow: {e}")
            return []

        detections = []
        for pred in result.get("predictions", []):
            conf = float(pred.get("confidence", 0))
            if conf < self.conf_threshold:
                continue
            name = pred.get("class", "unknown")
            cx, cy = pred.get("x", 0), pred.get("y", 0)
            w, h = pred.get("width", 0), pred.get("height", 0)
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            detections.append({
                "class_id": pred.get("class_id"),
                "canon": classify_name(name),
                "name": name,
                "conf": conf,
                "box": (x1, y1, x2, y2),
            })
        return detections


# ---------------------------------------------------------------------- #
# BACKEND 2: modelo YOLO local (models/ppe_model.pt), sem depender de internet
# ---------------------------------------------------------------------- #

class LocalYOLODetector:
    def __init__(self, model_path, conf_threshold=0.35, device=None):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.device = device
        self.model = None
        self.class_map = {}
        self.id_to_name = {}
        self._load_model()

    def _load_model(self):
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            if self.device:
                self.model.to(self.device)
            self._build_class_map()
            print(f"[detector] Modelo local carregado: {self.model_path}")
        except Exception as e:
            self.model = None
            print(f"[detector] AVISO: não foi possível carregar '{self.model_path}'. ({e})")

    def _build_class_map(self):
        names = self.model.names
        self.id_to_name = names
        for cid, name in names.items():
            self.class_map[cid] = classify_name(name)
        print("[detector] Mapeamento de classes:",
              {names[cid]: v for cid, v in self.class_map.items()})

    @property
    def is_ready(self):
        return self.model is not None

    def infer(self, frame):
        if not self.is_ready:
            return []

        results = self.model.predict(frame, conf=self.conf_threshold, verbose=False)[0]
        detections = []
        if results.boxes is None:
            return detections

        for box in results.boxes:
            cid = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                "class_id": cid,
                "canon": self.class_map.get(cid, "other"),
                "name": self.id_to_name.get(cid, str(cid)),
                "conf": conf,
                "box": (x1, y1, x2, y2),
            })
        return detections