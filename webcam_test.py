import cv2
import time

cap = cv2.VideoCapture(0) #the 0 here means the first camera
if not cap.isOpened():
    raise SystemExit("Could not open webcam")
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

 #returns the current clock time in seconds, as decimal
prev = time.perf_counter()
fps = 0
#while webcam is opened
while True:
    ok, frame = cap.read() #each cap read would be saved into frame
    if not ok:
        break

    frame = cv2.flip(frame, 1) #mirrors the image from left to right

    now = time.perf_counter()
    dt = now - prev
    prev = now
    if dt > 0:
        fps = 0.9 * fps + 0.1 * (1/dt)
    

    cv2.putText(frame, f"FPS: {fps:.0f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Webcam", frame) #opens a window with that titel showing the frame

    #pressing q makes u exit the webcam(loop)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()