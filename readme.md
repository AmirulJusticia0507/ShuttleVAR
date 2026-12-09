
# 🏸 ShuttleVision: Single-Camera Badminton VAR & Match Analytics

**ShuttleVision** adalah sistem *computer vision* berbasis AI yang mengubah rekaman video pertandingan bulutangkis dari satu kamera statis menjadi sistem tinjauan garis (*line-call* / VAR) dan analitik performa pertandingan secara otomatis tanpa *manual tagging*.

---

## 🎯 Fitur Utama

1. **Automated Line-Call (Mini-VAR / Out-or-In Detection)**
   - Mendeteksi titik jatuh *shuttlecock* ke lantai lapangan dengan presisi tinggi menggunakan proyeksi homografi 2D.
   - Menentukan status **IN** atau **OUT** secara otomatis pada garis tunggal (*singles*) maupun ganda (*doubles*).
2. **Player Tracking & Court Coverage**
   - Melacak hingga 4 pemain sekaligus secara konsisten menggunakan **ByteTrack**.
   - Menghitung total jarak tempuh (*distance covered*), kecepatan lari (*sprint speed*), posisi *base* (tengah lapangan), serta menghasilkan *heatmap* pergerakan pemain.
3. **3D Shuttlecock Trajectory & Speed Estimation**
   - Rekonstruksi lintasan *shuttlecock* secara 3D untuk menghitung ketinggian pukulan (*smash contact height*), sudut tukikan, dan estimasi kecepatan *smash*.
4. **Pose-Based Shot Classification**
   - Mengklasifikasikan jenis pukulan secara otomatis: *Service*, *Clear/Lob*, *Drop Shot*, *Smash*, *Drive*, dan *Netting* menggunakan kombinasi *pose estimation* dan arah lintasan *shuttlecock*.
5. **Automated Rally & Match Statistics**
   - Memotong video otomatis berdasarkan durasi reli (*rally segmentation*).
   - Rekapitulasi skor, persentase kemenangan reli, rasio *unforced errors*, dan distribusi area jatuh bola.

---

## 🧠 Arsitektur & Tech Stack

| Komponen                            | Teknologi / Model                      | Fungsi pada Bulutangkis                                                                                     |
| :---------------------------------- | :------------------------------------- | :---------------------------------------------------------------------------------------------------------- |
| **Object & Player Detection** | `YOLO11-Seg`                         | Segmentasi tubuh pemain dan raket secara presisi untuk memisahkan *foreground* dari latar lapangan.       |
| **Shuttlecock Tracking**      | `TrackNetV3` / `YOLO11` (High-FPS) | Melacak *shuttlecock* berukuran kecil dan berkecepatan tinggi (mengatasi *motion blur*).                |
| **Multi-Object Tracking**     | `ByteTrack`                          | Menjaga ID masing-masing pemain (maks. 4 pemain) tetap konsisten meski saling berpapasan di lapangan ganda. |
| **Pose Estimation**           | `YOLO11-Pose` / `RTMPose`          | Ekstraksi *keypoints* sendi bahu, siku, pergelangan tangan, dan kaki untuk mengenali gestur ayunan raket. |
| **Court Calibration**         | `Homography Matrix (OpenCV)`         | Memetakan koordinat piksel kamera ke denah standar BWF ($13.4\text{ m} \times 6.1\text{ m}$).             |

---

## ⚙️ Alur Kerja Sistem (Pipeline)

```text
[Input Video (60/120 FPS)]
       │
       ├──► 1. Court Keypoint Detection ──► Matriks Homografi (2D Top-Down View)
       │
       ├──► 2. Player Segmentation + Pose + ByteTrack ──► Koordinat & Gestur Pemain
       │
       └──► 3. Shuttlecock Detection & 3D Trajectory ──► Deteksi Titik Jatuh (Floor Impact)
                     │
                     ▼
         [Logic & Event Engine]
          ├── Line Call (IN / OUT)
          ├── Shot Classifier (Smash, Lob, Net, dll.)
          └── Rally Segmentation & Stats Export (JSON / CSV / Dashboard)
🚀 Instalasi & Penggunaan
1. Prasyarat
Python 3.10+

PyTorch dengan dukungan CUDA (disarankan GPU minimal VRAM 8GB untuk inferensi real-time)

Video rekaman kamera statis (sudut belakang atas lapangan, minimal resolusi 1080p @ 60fps)

2. Setup Environment
Bash


git clone [https://github.com/username/shuttlevision.git](https://github.com/username/shuttlevision.git)
cd shuttlevision
pip install -r requirements.txt
3. Menjalankan Analisis Video
Bash


python main.py \
  --source "data/match_doubles.mp4" \
  --court-type "doubles" \
  --fps 60 \
  --export-json "output/match_stats.json" \
  --save-var-clips
📊 Contoh Output Data (match_stats.json)
JSON


{
  "match_id": "GOR_YOGYA_001",
  "court_type": "doubles",
  "total_rallies": 42,
  "rallies": [
    {
      "rally_id": 1,
      "duration_sec": 14.2,
      "total_shots": 11,
      "winner_side": "near",
      "end_reason": "LINE_CALL_IN",
      "landing_coordinate_m": [5.98, 13.32],
      "max_smash_speed_kmh": 284.5
    }
  ]
}
⚠️ Catatan Penyesuaian Teknis (Padel vs. Bulutangkis)
Tidak Ada Pantulan Lantai: Berbeda dengan padel di mana pantulan pertama masih sah, di bulutangkis sentuhan shuttlecock ke lantai langsung menghentikan reli sekaligus menjadi titik acuan VAR Line-Call.

Kecepatan & Motion Blur: Shuttlecock melaju jauh lebih cepat dibanding bola padel. Sangat disarankan menggunakan kamera minimal 60–120 FPS serta model pelacak berbasis heatmap (seperti TrackNet) karena detektor objek standar sering kehilangan jejak shuttlecock saat smash.

Posisi Kamera: Posisi terbaik adalah di belakang lapangan agak tinggi (sudut elevated) agar garis batas belakang (baseline) dan garis samping (sideline) tidak tertutup badan pemain.


---

Beberapa hal penting kalau ide ini mau langsung dieksekusi ke tahap *prototyping*:
- **Fokus MVP di Line-Call & Rally Cutter:** Dua fitur ini paling terasa manfaatnya buat pemain amatir/klub (nggak perlu debat bola *out/in* dan gampang bikin *highlight* reli).
- **Dataset Lokal:** Kamu bisa mulai melatih deteksi garis lapangan dan *shuttlecock* pakai rekaman pertandingan di GOR lokal dengan sudut kamera dari tribun atau tiang penyangga di belakang lapangan.
```
