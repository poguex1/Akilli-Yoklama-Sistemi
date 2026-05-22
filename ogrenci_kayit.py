import cv2
import dlib
import numpy as np
import sqlite3
import qrcode
import sys
import os
from picamera2 import Picamera2

# --- İNTERAKTİF İSİM GİRİŞİ ---
print("==========================================")
print("       YENİ ÖĞRENCİ KAYIT SİSTEMİ")
print("==========================================")
yeni_ogrenci = input("Kaydedilecek Öğrencinin Adını Giriniz: ").strip()

if not yeni_ogrenci:
    print("Hata: İsim boş bırakılamaz! Program kapatılıyor.")
    sys.exit()

DB_YOLU = "/home/raspberrypi/yoklama_makinesi/yoklama.db"
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("/home/raspberrypi/yoklama_makinesi/modeller/shape_predictor_68_face_landmarks.dat")
face_rec = dlib.face_recognition_model_v1("/home/raspberrypi/yoklama_makinesi/modeller/dlib_face_recognition_resnet_model_v1.dat")

print(f"Hazırlık yapılıyor: {yeni_ogrenci} için kamera başlatılıyor...")
picam = Picamera2()
config = picam.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)})
picam.configure(config)
picam.start()

cv2.namedWindow("Ogrenci Kayit", cv2.WINDOW_AUTOSIZE)
print("Kamera açıldı! Fotoğraf çekmek için SPACE (Boşluk) tuşuna basın, çıkmak için 'q' tuşuna basın.")

while True:
    frame = picam.capture_array()

    if frame is not None:
        cv2.imshow("Ogrenci Kayit", frame)

    tus = cv2.waitKey(10) & 0xFF
    if tus == ord(' '):
        rects = detector(frame, 0)

        if len(rects) == 1:
            shape = predictor(frame, rects[0])
            kodlama = np.array(face_rec.compute_face_descriptor(frame, shape))
            kodlama_str = ",".join(map(str, kodlama))

            conn = sqlite3.connect(DB_YOLU)
            c = conn.cursor()
            qr_icerik = yeni_ogrenci.strip().lower().replace(" ", "_")
            try:
                c.execute("INSERT INTO ogrenciler (isim, yuz_kodlamasi, qr_kod) VALUES (?, ?, ?)", (yeni_ogrenci.strip().title(), kodlama_str, qr_icerik))
                conn.commit()

                qr_klasor = "/home/raspberrypi/yoklama_makinesi/qrcodlar"
                os.makedirs(qr_klasor, exist_ok=True)
                qr = qrcode.make(qr_icerik)
                qr.save(os.path.join(qr_klasor, f"{qr_icerik}.png"))

                print(f"[BAŞARILI] {yeni_ogrenci} kaydedildi ve QR kod oluşturuldu!")
                break # Kayıt başarılı olduğu için döngüden çıkıyoruz
            except sqlite3.IntegrityError:
                print(f"[DB] {yeni_ogrenci} zaten mevcut.")
                break
            finally:
                conn.close()
        else:
            print(f"Hata: Ekranda tam olarak 1 yüz olmalı! Algılanan yüz: {len(rects)}")

    elif tus == ord('q'):
        break

picam.stop()
cv2.destroyAllWindows()
