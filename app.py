from ultralytics import YOLO #untuk import YOLO
import cv2 

#Load the YOLO model
model = YOLO("yolov8n.pt") #pre-trained

#Buka webcam
cap = cv2.VideoCapture(0) #0 berarti kamera bawaan laptop

#Loop untuk mendeteksi frame webcam
while True:
    ret, frame = cap.read() #ret = return boolean, frame = gambar yang didapat dari webcam
    if not ret:
        break

    #Deteksi object pada frame
    results = model(frame) #kirim frame ke model supaya dideteksi sama YOLO

    #plot hasil deteksi ke frame (Bounding box + label)
    annotated_frame = results[0].plot()
    #gambar hasil deteksi ke frame supaya muncul bounding box dan label

    cv2.imshow("YOLO Realtime Detection", annotated_frame)
    
    #tekan 'q' untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()





