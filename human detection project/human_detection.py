import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
print("Ready Classes known:", len(model.names))

img = cv2.imread(r"human detection project\sample.jpg")
cv2.imshow("img", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

#Conert the BGR img to the gray which is based on the intensity of the light
gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
cv2.imshow("gray",gray)
cv2.waitKey(0)
cv2.destroyAllWindows()

#BLur this feature is use to reduce the noise from the img
#it will smooth the edges of the image and also remove the unnecessary details
blur = cv2.GaussianBlur(gray, (5, 5), 0)
cv2.imshow("blur",blur)
cv2.waitKey(0)
cv2.destroyAllWindows()

# this fetaure is use to convert the blur img to the binary accoring to the light intensity
#whole photo convert in to the black or white
_, thresh = cv2.threshold(blur , 127,255,cv2.THRESH_BINARY)

#this feature is use to remove the noise from the image
kernel = np.ones((5, 5), np.uint8)
clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

cv2.imshow("thresh", thresh)
cv2.waitKey(0)
cv2.destroyAllWindows()

cv2.imshow("clean", clean)
cv2.waitKey(0)
cv2.destroyAllWindows()  

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
lower1 = np.array([0, 120, 70])
upper1 = np.array([10, 255, 255])
lower2 = np.array([170, 120, 70])
upper2 = np.array([180, 255, 255])
mask1 = cv2.inRange(hsv, lower1, upper1)
mask2 = cv2.inRange(hsv, lower2, upper2)
mask = mask1 | mask2
result = cv2.bitwise_and(img, img, mask=mask)
cv2.imshow("mask",mask)
cv2.waitKey(0)
cv2.destroyAllWindows()

cv2.imshow("result",result)
cv2.waitKey(0)
cv2.destroyAllWindows()

res = model(r"human detection project\sample.jpg")
annotated = res[0].plot()
cv2.imshow("annotated", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()

for b in res[0].boxes:
  label = model.names[int(b.cls)]
  conf = float(b.conf)
  print(f"{label:15s} {conf:.0%}")
