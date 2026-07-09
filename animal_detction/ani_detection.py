from cv2 import THRESH_BINARY
import numpy as np
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
print("Ready Classes known:", len(model.names))


img = cv2.imread(r'animal_detction\cat.jpg')
img =cv2.resize(img,(600,600))
cv2.imshow('cat',img)
cv2.waitKey(0)
cv2.destroyAllWindows()

print(img.size)
print(img.shape)
print(img.dtype)

crop = img[100:400,200:500]
cv2.imshow('crop',crop)
cv2.waitKey(0)
cv2.destroyAllWindows()

#This will convert the BGR img to the Gray accoring to the light intensity
gray =cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
cv2.imshow("gray",gray)
cv2.waitKey(0)
cv2.destroyAllWindows()

#This will redice the noise effect on the img and also smooth the edges
blur=cv2.GaussianBlur(gray,(5,5),0)
cv2.imshow("blur",blur)
cv2.waitKey(0)
cv2.destroyAllWindows()

#this part wil convert the blur img to the binary accoring to the light intensity
#whole photo convert in to the black or white 
_,thresh= cv2.threshold(blur,127,255,cv2.THRESH_BINARY)
cv2.imshow("thresh",thresh)
cv2.waitKey(0)
cv2.destroyAllWindows()


#lets move to the morphological operation
# it  will help us to remove the noise from the image
#it will also fill the gaps in the image and also smooth the edges
# for every operation we have to define a kernel

kernel =np.ones((5,5),np.uint8)
gradient = cv2.morphologyEx(thresh,cv2.MORPH_OPEN,kernel)

cv2.imshow("gradient",gradient)
cv2.waitKey(0)
cv2.destroyAllWindows()

#know lets use the hsv to understand more
hsv =cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
cv2.imshow("hsv",hsv)
cv2.waitKey(0)
cv2.destroyAllWindows()
lower=np.array([0,0,50])
upper=np.array([179,50,200])
mask=cv2.inRange(hsv,lower,upper)
cv2.imshow("mask",mask)
cv2.waitKey(0)
cv2.destroyAllWindows()
result=cv2.bitwise_and(img,img,mask=mask)
cv2.imshow("result",result)
cv2.waitKey(0)
cv2.destroyAllWindows()

res = model(r"animal_detction\cat.jpg")
annotated = res[0].plot()
annotated =cv2.resize(annotated,(600,600))
cv2.imshow("annotated", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
