import cv2
import face_recognition
import os
import csv
from datetime import datetime

# --- Muat semua wajah yang dikenal ---
known_faces = [] 
known_names = []

path = 'known_faces'
for file_name in os.listdir(path):
    try:
        img = face_recognition.load_image_file(f"{path}/{file_name}")
        encodings = face_recognition.face_encodings(img)
        if encodings:  # Pastikan ada encoding (ada wajah di gambar)
            known_faces.append(encodings[0])
            known_names.append(os.path.splitext(file_name)[0])  # Nama dari nama file tanpa ekstensi
        else:
            print(f"Warning: Tidak ada wajah terdeteksi di {file_name}")
    except Exception as e:
        print(f"Error loading {file_name}: {e}")

# --- Fungsi untuk mencatat absensi ---
def catat_absen(nama):
    tanggal = datetime.now().strftime("%Y-%m-%d")
    waktu = datetime.now().strftime("%H:%M:%S")
    
    file_path = 'absen.csv'
    file_exists = os.path.exists(file_path)
    file_empty = (not file_exists) or (os.path.getsize(file_path) == 0)
    with open(file_path, 'a+', newline='') as f:  # 'a+' untuk append dan read
        writer = csv.writer(f)
        if file_empty:
            writer.writerow(['Nama', 'Tanggal', 'Waktu'])
        
        # Cek apakah sudah absen hari ini (lebih robust dengan csv.reader)
        f.seek(0)  # Kembali ke awal file
        reader = csv.reader(f)
        next(reader, None)  # Skip header jika ada
        for row in reader:
            if len(row) >= 2 and row[0] == nama and row[1] == tanggal:
                return False  # Sudah absen hari ini
        
        # Tambahkan data baru
        writer.writerow([nama, tanggal, waktu])
        return True

# --- Jalankan kamera ---
cam = cv2.VideoCapture(0)

while True:
    ret, frame = cam.read()
    if not ret:
        print("Error: Tidak bisa membaca frame dari kamera.")
        break
    
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        # Gunakan face_distance untuk match yang lebih akurat
        if known_faces:  # Pastikan ada known_faces
            face_distances = face_recognition.face_distance(known_faces, face_encoding)
            best_match_index = face_distances.argmin()
            if face_distances[best_match_index] < 0.6:  # Threshold 0.6 (bisa disesuaikan)
                name = known_names[best_match_index]
                
                # Catat absensi jika belum hari ini
                if catat_absen(name):
                    print(f"✅ {name} berhasil absen.")
                else:
                    print(f"ℹ️ {name} sudah absen hari ini.")
            else:
                name = "Unknown"
        else:
            name = "Unknown"

        # Gambar kotak & nama
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
        cv2.putText(frame, name, (left + 6, bottom - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    cv2.imshow("Absensi Wajah - CUYFACE", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
