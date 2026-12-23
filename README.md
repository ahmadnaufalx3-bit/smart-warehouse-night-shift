# Smart Warehouse: Night Shift

Game survival isometrik 2D yang mengintegrasikan **4 modul AI**: **A\***, **BFS**, **Logika Fuzzy Mamdani**, dan **Genetic Algorithm (GA)** untuk mempertahankan delapan jendela barikade (`J1`–`J8`).

## Cara Menjalankan
```bash
python -m pip install -r requirements.txt
python game_gui.py
```

## Kontrol Permainan
- `Enter`: mulai atau jeda
- `M` / `I`: mode Manual / AI Auto
- `WASD` atau panah: bergerak
- `E`: pasang papan barikade di jendela terdekat
- `Space`: pukul zombie di sekitar karakter
- `1` / `2`: pilih algoritma A\* / BFS
- `P`: tampilkan atau sembunyikan rute
- `G`: buka snapshot Diagram AI
- `F`: ganti skenario Fuzzy (ancaman `J1`, `J7`, `J8` tinggi)
- `T`: jalankan eksperimen otomatis & simpan grafik ke `outputs/night_shift/`
- `X`: simpan diagram saat ini
- `R`: mulai ulang | `Esc`: keluar

## Tujuan Pengembangan

- Menerapkan algoritma pencarian pada lingkungan berbentuk grid.
- Menggunakan Logika Fuzzy untuk menentukan prioritas penanganan ancaman.
- Menerapkan Genetic Algorithm untuk optimasi pemilihan target.
- Membandingkan algoritma pencarian melalui eksperimen.
- Memvisualisasikan proses pengambilan keputusan AI dalam game.

## Struktur Berkas
```
smart_warehouse_night_shift_diagram/
├── game_gui.py                              # Entry point utama
├── night_shift.py                           # Game isometrik 2D & integrasi AI
├── night_shift_charts.py                    # Diagram AI & eksperimen otomatis
├── environment.py                           # Loader grid 16x16
├── pathfinding.py                           # Implementasi mandiri A* & BFS
├── fuzzy_system.py                          # Logika Fuzzy Mamdani (scikit-fuzzy)
├── genetic_algorithm.py                     # Implementasi mandiri GA & Brute Force
├── config.json                              # Konfigurasi peta & parameter
├── requirements.txt                         # Daftar library Python
├── Laporan_Smart_Warehouse_Night_Shift.docx # Laporan Tugas Besar 
└── outputs/                                 # Hasil eksperimen & screenshot game
```
