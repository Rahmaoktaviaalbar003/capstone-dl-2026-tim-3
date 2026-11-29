# Rencana eksperimen tim 3: Kata bangun 'Halo Meja'
# Label: Desain: ucapan yang diminta; negatif = rekaman program harian
tim: 3
judul: Kata bangun 'Halo Meja'
pembimbing: Ardika Satria
pilar: Suara
seed: 1003
ulangan: 4
durasi_kondisi_detik: 2.5
jeda_detik: 0.5
rekam:
audio:
aktif: true
sample_rate: 16000
kamera:
aktif: false
faktor:
partisipan:
jenis: manual
taraf:
- P01
- P02
- P03
- P04
- P05
- P06
- P07
- P08
instruksi: Partisipan {taraf} siap di posisi (formulir persetujuan sudah
↪ ditandatangani)
ucapan:
jenis: isyarat
taraf:
- HALO MEJA
- halo teman
- meja makan
- (diam)
instruksi: 'Ucapkan: {taraf}'
kipas:
- 0
- 255
catatan: 'Metrik utama: alarm palsu per jam pada data bersama'
metode:
jenis_tugas: Deteksi biner
masukan_model: Log-mel 64 pita, 1 s
metrik_utama: Alarm palsu per jam + recall
jalur:
- CNN
- TL
- Transformer
- AE
pembanding_non_dl: MFCC rata-rata dan simpangan + Random Forest/SVM
catatan_metode: Alarm palsu dihitung pada rekaman program harian