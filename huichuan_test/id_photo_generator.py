import cv2
import numpy as np

img = cv2.imread("images/4a782837e44bdb3eb5e2908efeaab3ff.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 回到之前让衬衫干净的阈值和腐蚀逻辑
_, mask = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
mask = cv2.medianBlur(mask, 5)
kernel = np.ones((3,3), np.uint8)
mask = cv2.erode(mask, kernel, iterations=2)

# 只给发丝区域做1次极小范围的膨胀补白边，绝对不碰衣服
hair_kernel = np.ones((2,2), np.uint8)
mask = cv2.dilate(mask, hair_kernel, iterations=1)

# 蓝底和合成逻辑全用之前跑通的版本
blue_bg = np.zeros_like(img)
blue_bg[:] = [255, 0, 0]
result = cv2.bitwise_and(img, img, mask=mask) + cv2.bitwise_and(blue_bg, blue_bg, mask=cv2.bitwise_not(mask))

cv2.imwrite("./images/blue_bg.jpg", result)
cv2.imshow("result", result)
cv2.waitKey(0)
cv2.destroyAllWindows()