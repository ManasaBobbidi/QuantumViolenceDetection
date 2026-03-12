import cv2

def preprocess_frame(frame):

    frame = cv2.resize(frame,(640,480))

    frame = cv2.GaussianBlur(frame,(3,3),0)

    frame = cv2.normalize(frame,None,0,255,cv2.NORM_MINMAX)

    return frame