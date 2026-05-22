import cv2
import dlib
import numpy as np
import sqlite3
from datetime import datetime
import os
from picamera2 import Picamera2
from pyzbar.pyzbar import decode

# --- TERMİNALİ TEMİZLEME ---
os.system('clear')

print("==========================================")
print("      AKILLI YOKLAMA SİSTEMİ BAŞLATILIYOR")
print("==========================================")

DB_YOLU = "/home/raspberrypi/yoklama_makinesi/yoklama.db"

# 1. Modelleri Yukle
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("/home/raspberrypi/yoklama_makinesi/modeller/shape_predictor_68_face_landmarks.dat")
face_rec = dlib.face_recognition_model_v1("/home/raspberrypi/yoklama_makinesi/modeller/dlib_face_recognition_resnet_model_v1.dat")

# 2. Veritabanı Hafıza Yüklemesi
bilinen_kodlamalar = []
bilinen_isimler = []
kayitli_qrlar = {}

conn = sqlite3.connect(DB_YOLU)
cursor = conn.cursor()

cursor.execute("SELECT isim, yuz_kodlamasi FROM ogrenciler WHERE yuz_kodlamasi IS NOT NULL")
for isim, kodlama_str in cursor.fetchall():
    bilinen_kodlamalar.append(np.fromstring(kodlama_str, sep=','))
    bilinen_isimler.append(isim)

cursor.execute("SELECT qr_kod, isim FROM ogrenciler")
for qr_kod, isim in cursor.fetchall():
    kayitli_qrlar[qr_kod] = isim

conn.close()

# Program her açıldığında boş başlar
son_yoklamalar = []

print("Kamera baslatiliyor, lutfen bekleyin...")

picam = Picamera2()
config = picam.create_preview_configuration(
    main={"format": "RGB888", "size": (640, 480)}
)

picam.configure(config)
picam.start()

cv2.namedWindow('Yoklama Terminali', cv2.WINDOW_AUTOSIZE)

print("[SİSTEM] Sistem hazır! Kapatmak için sadece 'q' tuşuna basın.")

son_okunan_qr = None
son_qr_zamani = datetime.now()

while True:
    frame = picam.capture_array()

    if frame is None:
        continue

    simdi = datetime.now()

    tarih_str = simdi.strftime('%d.%m.%Y')
    saat_str = simdi.strftime('%H:%M:%S')
    tarih_db = simdi.strftime('%Y-%m-%d')

    # ==========================================
    # 1. QR KOD TARAMA MOTORU
    # ==========================================
    qr_kodlar = decode(frame)

    for kod in qr_kodlar:

        qr_veri = kod.data.decode('utf-8').strip()

        if qr_veri in kayitli_qrlar:

            qr_ogrenci = kayitli_qrlar[qr_veri]
            qr_renk = (0, 255, 0)

            if (
                qr_veri != son_okunan_qr or
                (simdi - son_qr_zamani).total_seconds() > 5
            ):

                son_okunan_qr = qr_veri
                son_qr_zamani = simdi

                conn = sqlite3.connect(DB_YOLU)
                c = conn.cursor()

                c.execute(
                    "SELECT * FROM yoklama WHERE isim=? AND tarih=?",
                    (qr_ogrenci, tarih_db)
                )

                if not c.fetchone():

                    c.execute(
                        """
                        INSERT INTO yoklama
                        (isim, tarih, saat, yontem, durum)
                        VALUES (?, ?, ?, 'QR Kod', 'GELDI')
                        """,
                        (qr_ogrenci, tarih_db, saat_str)
                    )

                    conn.commit()

                    print(f"[YOKLAMA - QR] {qr_ogrenci}")

                    son_yoklamalar.insert(
                        0,
                        f"{saat_str} - {qr_ogrenci} (QR)"
                    )

                    if len(son_yoklamalar) > 5:
                        son_yoklamalar.pop()

                conn.close()

        else:
            qr_ogrenci = "Gecersiz QR"
            qr_renk = (0, 0, 255)

        pts = np.array(
            [[p.x, p.y] for p in kod.polygon],
            dtype=np.int32
        ).reshape((-1, 1, 2))

        cv2.polylines(frame, [pts], True, qr_renk, 3)

        cv2.putText(
            frame,
            "QR OKUNDU",
            (kod.rect.left, kod.rect.top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            qr_renk,
            2
        )

    # ==========================================
    # 2. YÜZ TANIMA MOTORU
    # ==========================================
    rects = detector(frame, 0)

    for rect in rects:

        shape = predictor(frame, rect)

        current_encoding = np.array(
            face_rec.compute_face_descriptor(frame, shape)
        )

        yuz_isim = "Bilinmeyen"
        yuz_renk = (0, 0, 255)

        if len(bilinen_kodlamalar) > 0:

            mesafeler = np.linalg.norm(
                bilinen_kodlamalar - current_encoding,
                axis=1
            )

            en_yakin = np.argmin(mesafeler)

            if mesafeler[en_yakin] < 0.55:

                yuz_isim = bilinen_isimler[en_yakin]
                yuz_renk = (0, 255, 0)

                conn = sqlite3.connect(DB_YOLU)
                c = conn.cursor()

                c.execute(
                    "SELECT * FROM yoklama WHERE isim=? AND tarih=?",
                    (yuz_isim, tarih_db)
                )

                if not c.fetchone():

                    c.execute(
                        """
                        INSERT INTO yoklama
                        (isim, tarih, saat, yontem, durum)
                        VALUES (?, ?, ?, 'Yuz Tanima', 'GELDI')
                        """,
                        (yuz_isim, tarih_db, saat_str)
                    )

                    conn.commit()

                    print(f"[YOKLAMA - YÜZ] {yuz_isim}")

                    son_yoklamalar.insert(
                        0,
                        f"{saat_str} - {yuz_isim} (Yüz)"
                    )

                    if len(son_yoklamalar) > 5:
                        son_yoklamalar.pop()

                conn.close()

        cv2.rectangle(
            frame,
            (rect.left(), rect.top()),
            (rect.right(), rect.bottom()),
            yuz_renk,
            2
        )

        cv2.putText(
            frame,
            yuz_isim,
            (rect.left(), rect.top() - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            yuz_renk,
            2
        )

    # ==========================================
    # 3. SAĞ PANEL VE DİJİTAL SAAT
    # ==========================================
    panel = np.zeros((480, 300, 3), dtype=np.uint8)

    panel[:] = (30, 30, 30)

    cv2.putText(
        panel,
        "YOKLAMA TERMINALI",
        (20, 35),
        cv2.FONT_HERSHEY_TRIPLEX,
        0.6,
        (255, 255, 255),
        1
    )

    cv2.line(panel, (15, 45), (285, 45), (100, 100, 100), 1)

    cv2.putText(
        panel,
        saat_str,
        (45, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 255, 255),
        2
    )

    cv2.putText(
        panel,
        tarih_str,
        (80, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 180, 180),
        1
    )

    cv2.line(panel, (15, 160), (285, 160), (100, 100, 100), 1)

    cv2.putText(
        panel,
        "SON GIRIS YAPANLAR",
        (20, 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1
    )

    y_koordinati = 225

    for kayit in son_yoklamalar:

        if len(kayit) > 32:
            kayit = kayit[:29] + "..."

        cv2.putText(
            panel,
            kayit,
            (15, y_koordinati),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 240),
            1
        )

        y_koordinati += 45

    # Ekranları Birleştir ve Göster
    birlesik_ekran = np.hstack((frame, panel))

    cv2.imshow('Yoklama Terminali', birlesik_ekran)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

picam.stop()

cv2.destroyAllWindows()

print("[SİSTEM] Program başarıyla sonlandırıldı.")
