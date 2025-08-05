

import cv2 as cv
import numpy as np
import os
from scipy.fftpack import dct, idct
from matplotlib import pyplot as plt

# ✅ Use built-in OpenCV path for haarcascade
Face_Cascade = cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_frontalface_default.xml')

def dct2(a):
    return dct(dct(a.T, norm='ortho').T, norm='ortho')
    

def idct2(a):
    return idct(idct(a.T, norm='ortho').T, norm='ortho')


Path = 'C:/Users/Prakrithi/Documents/PRRS/database'

for Image in os.listdir(Path):
    File = os.path.join(Path, Image)

    
    Feature_Image = cv.imread(File)
    if Feature_Image is None:
        print(f" Error: Could not load image at {File}")
        continue

    Gray_Img = cv.cvtColor(Feature_Image, cv.COLOR_BGR2GRAY)
    faces = Face_Cascade.detectMultiScale(Gray_Img, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        Face = Feature_Image[y:y + h, x:x + w]
        DCT_B = dct2(Face[:, :, 0])
        DCT_G = dct2(Face[:, :, 1])
        DCT_R = dct2(Face[:, :, 2])

        DCT_B[100:, :] = 0
        DCT_B[:, 100:] = 0
        DCT_G[100:, :] = 0
        DCT_G[:, 100:] = 0
        DCT_R[100:, :] = 0
        DCT_R[:, 100:] = 0

        IDCT_B = idct2(DCT_B)
        IDCT_G = idct2(DCT_G)
        IDCT_R = idct2(DCT_R)

        DCT_Img = np.zeros(Face.shape, dtype=np.uint8)
        DCT_Img[:, :, 0] = np.uint8(IDCT_B)
        DCT_Img[:, :, 1] = np.uint8(IDCT_G)
        DCT_Img[:, :, 2] = np.uint8(IDCT_R)

        # Brightness enhancement
        Enhanced_Image_A = cv.convertScaleAbs(DCT_Img, alpha=1.5, beta=0)

        FaceImageYCrCb = cv.cvtColor(Enhanced_Image_A, cv.COLOR_RGB2YCrCb)

        Face_Skin_Image = Enhanced_Image_A.copy()

        Row, Col, Dim = FaceImageYCrCb.shape

        for a in range(Row):
            for b in range(Col):
                for c in range(Dim):
                    Y = FaceImageYCrCb[a, b, 0]
                    Cr = FaceImageYCrCb[a, b, 1]
                    Cb = FaceImageYCrCb[a, b, 2]

                    Flag_B = 1 if 80 <= Cb <= 120 else 0
                    Flag_G = 1 if 135 <= Cr <= 170 else 0
                    Flag_R = 1 if 80 <= Y <= 255 else 0

                   
                    if Flag_B == 1 and Flag_G == 1 and Flag_R == 1:
                        pass
                    else:
                        Face_Skin_Image[a, b, c] = 0

        # Show results
        cv.imshow("Original Face", Face)
        cv.imshow("Skin Detected Face", Face_Skin_Image)
        cv.waitKey(0)

cv.destroyAllWindows()
