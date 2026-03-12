import cv2

class HumanDetector:

    def __init__(self):

        self.net = cv2.dnn.readNetFromCaffe(
            "MobileNetSSD_deploy.prototxt",
            "MobileNetSSD_deploy.caffemodel"
        )

        self.person_class_id = 15

    def detect(self,frame):

        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame,(300,300)),
            0.007843,
            (300,300),
            127.5
        )

        self.net.setInput(blob)

        detections = self.net.forward()

        for i in range(detections.shape[2]):

            confidence = detections[0,0,i,2]

            if confidence > 0.5:

                class_id = int(detections[0,0,i,1])

                if class_id == self.person_class_id:
                    return True

        return False