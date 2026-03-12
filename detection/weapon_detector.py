from ultralytics import YOLO


class WeaponDetector:

    def __init__(self):

        # Load models
        self.general_model = YOLO("yolov8m.pt")
        self.firearm_model = YOLO("yolov8n.pt")

        # Weapon classes
        self.weapon_keywords = [
            "knife",
            "scissors",
            "gun",
            "pistol",
            "rifle",
            "firearm"
        ]

    def detect(self, frame):

        boxes = []

        # Disable console logs
        results_general = self.general_model(frame, verbose=False)
        results_firearm = self.firearm_model(frame, verbose=False)

        results = list(results_general) + list(results_firearm)

        for r in results:

            for box in r.boxes:

                cls_id = int(box.cls[0])
                name = r.names[cls_id].lower()
                conf = float(box.conf[0])

                if name in self.weapon_keywords:

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    boxes.append((x1, y1, x2, y2, name, conf))

        return boxes