# Tugas-Besar_Grafkom_Tatasurya
# Tugas Besar Grafika Komputer — Pemodelan dan Visualisasi 3D Interaktif
## Studi Kasus 3: Taman Sains Tata Surya

- **Mata Kuliah:** Grafika Komputer (S1 Informatika, Universitas Atma Jaya Yogyakarta)
- **Penyusun:** Grant Marks Siregar (230712479) — Pengerjaan mandiri (1 anggota) dengan koordinasi/konfirmasi dosen pengampu
- **Pustaka:** Python 3, NumPy, Matplotlib (`mplot3d`, `FuncAnimation`, `Button`)

---

## Struktur Repositori
- `main.py` — Aplikasi utama simulasi 3D tata surya interaktif (GUI lokal).
- `tatasurya_3d.ipynb` — Versi Jupyter Notebook (menggunakan magic backend interaktif `%matplotlib qt` / `%matplotlib tk`).
- `requirements.txt` — Daftar dependensi pustaka Python.
- `diagrams/` — Diagram tata letak tampak atas dan diagram hierarki induk–anak.
- `bukti_uji/` — Tangkapan layar bukti hasil pengujian fungsional[cite: 1, 2].

---

## Cara Menjalankan Program

### 1. Menjalankan `main.py` (Terminal / VS Code)
1. Pastikan Python 3.9+ terpasang di komputer lokal dengan backend GUI aktif (mis. `TkAgg` atau `QtAgg`).
2. Buka terminal di folder repositori, lalu instal dependensi:
   ```bash
   pip install -r requirements.txt
