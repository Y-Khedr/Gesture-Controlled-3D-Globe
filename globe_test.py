import cv2
from globe import make_grid, render_globe

texture = cv2.imread("earth.jpg")
if texture is None:
    raise SystemExit("Count not load earth.jpg")

grid = make_grid(400)
angle = 0.0

while True:
    frame = render_globe(texture, grid, angle)
    cv2.imshow("Globe", frame)
    angle += 0.03
    if cv2.waitKey(16) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()