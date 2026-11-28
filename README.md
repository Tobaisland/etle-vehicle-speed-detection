# E-TLE Vehicle Speed Estimation & Traffic Violation Detection

Sistem pemantauan lalu lintas cerdas setara Electronic Traffic Law Enforcement (E-TLE) berbasis Computer Vision. Proyek ini menggabungkan deteksi objek **YOLOv8**, pelacakan multi-objek **ByteTrack**, transformasi perspektif **Bird's-Eye View (BEV)**, serta **EasyOCR** untuk menghitung kecepatan kendaraan dan menindak pelanggaran lalu lintas secara otomatis.

## Fitur Utama

1. **Estimasi Kecepatan Berbasis Bird's-Eye View (BEV):** Mengonversi koordinat piksel kamera ke bidang datar metrik (meter) untuk menghitung kecepatan kendaraan (`km/h`) secara akurat.
2. **Deteksi Batas Kecepatan (`OVERSPEED`):** Menandai kendaraan yang melaju melebihi batas kecepatan yang ditentukan (`> 100 km/h`).
3. **Deteksi Lawan Arah (`WRONG_WAY`):** Mendeteksi kendaraan yang bergerak berlawanan dengan vektor arus lalu lintas pada masing-masing ruas jalan.
4. **Deteksi Pelanggaran Lajur (`LANE_VIOLATION`):** Memetakan posisi horizontal kendaraan ke nomor lajur dan mendeteksi kendaraan berat (`Bus` dan `Truck`) yang memasuki lajur cepat/terlarang.
5. **Deteksi Pelanggaran Virtual Loop (`LOOP_VIOLATION`):** Memproyeksikan zona *virtual induction loop* ke badan jalan untuk mendeteksi kendaraan yang berhenti terlalu lama di zona terlarang atau melakukan putar balik melintasi pembatas tengah.
6. **Automatic Number Plate Recognition (ANPR):** Memotong area pelat nomor kendaraan pelanggar dan mengekstrak karakter pelat menggunakan `EasyOCR` dengan validasi Regex format pelat Indonesia.
7. **Auto-Capture Bukti & Pencatatan Log:** Menyimpan foto bukti pelanggaran resolusi penuh beserta *thumbnail* pelat nomor ke 8.8. **folder `violations/` dan mencatat seluruh rekapitulasi:** ke file `speed_log.csv` serta `violation_log.csv`. 
*Traffic Counting & Live HUD Dashboard*, Deteksi Tailgating, Deteksi Zig-Zag Weaving, dan Ekspor `traffic_summary.json`

## Kebutuhan Sistem

* Python 3.8 – 3.11
* Koneksi internet saat eksekusi pertama (untuk mengunduh bobot model `yolov8m.pt` dan model `EasyOCR`)
* Video input beresolusi `1920x1080` dengan sudut kamera statis menghadap lurus ke ruas jalan

## Menjalankan Menggunakan Docker

1. Pastikan **Docker Desktop** sudah berjalan di perangkat Anda.
2. Letakkan file `video.mp4` di direktori utama proyek.
3. Build image dan jalankan container:
   ```bash
   docker compose up --build
   
## Instalasi

1. **Clone repositori ini:**
   ```bash
   git clone [https://github.com/Tobaisland/etle-vehicle-speed-detection.git](https://github.com/Tobaisland/etle-vehicle-speed-detection.git)
   cd etle-vehicle-speed-detection