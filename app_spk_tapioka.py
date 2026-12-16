import streamlit as st
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# ------------------------------------------------------------------------------
# KONFIGURASI HALAMAN STREAMLIT
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="SPK Stok Tepung Tapioka (Aci) - UMKM Tegal",
    page_icon="🥟",
    layout="wide"
)

# ------------------------------------------------------------------------------
# 1. INISIALISASI MODEL FUZZY LOGIC MAMDANI (CACHE AGAR CEPAT)
# ------------------------------------------------------------------------------
@st.cache_resource
def bangun_model_fuzzy():
    # Semesta Pembicaraan (Universe of Discourse)
    harga = ctrl.Antecedent(np.arange(12000, 25001, 50), 'harga')
    pasokan = ctrl.Antecedent(np.arange(0, 101, 1), 'pasokan')
    permintaan = ctrl.Antecedent(np.arange(0, 101, 1), 'permintaan')
    urgensi = ctrl.Consequent(np.arange(0, 100.5, 0.5), 'urgensi', defuzzify_method='centroid')

    # Fungsi Keanggotaan Input 1: Harga Tapioka Curah (Rp/kg)
    harga['Normal'] = fuzz.trapmf(harga.universe, [12000, 12000, 14000, 15500])
    harga['Naik'] = fuzz.trimf(harga.universe, [14500, 17000, 19500])
    harga['Melonjak'] = fuzz.trapmf(harga.universe, [18500, 21000, 25000, 25000])

    # Fungsi Keanggotaan Input 2: Indeks Ketersediaan Pasokan (0 - 100)
    pasokan['Langka'] = fuzz.trapmf(pasokan.universe, [0, 0, 25, 45])
    pasokan['Terbatas'] = fuzz.trimf(pasokan.universe, [35, 55, 75])
    pasokan['Melimpah'] = fuzz.trapmf(pasokan.universe, [65, 85, 100, 100])

    # Fungsi Keanggotaan Input 3: Indeks Momentum Permintaan Musiman (0 - 100)
    permintaan['Sepi'] = fuzz.trapmf(permintaan.universe, [0, 0, 25, 45])
    permintaan['Normal'] = fuzz.trimf(permintaan.universe, [35, 55, 75])
    permintaan['Ramai'] = fuzz.trapmf(permintaan.universe, [65, 85, 100, 100])

    # Fungsi Keanggotaan Output: Skor Urgensi Pengadaan Stok (0 - 100)
    urgensi['Beli Harian'] = fuzz.trapmf(urgensi.universe, [0, 0, 25, 45])
    urgensi['Beli Normal'] = fuzz.trimf(urgensi.universe, [35, 52.5, 70])
    urgensi['Amankan Stok Ekstra'] = fuzz.trapmf(urgensi.universe, [60, 80, 100, 100])

    # 27 Aturan IF-THEN
    daftar_aturan_teks = [
        # Harga Normal (R1 - R9)
        ('Normal', 'Langka', 'Sepi', 'Beli Normal'),
        ('Normal', 'Langka', 'Normal', 'Amankan Stok Ekstra'),
        ('Normal', 'Langka', 'Ramai', 'Amankan Stok Ekstra'),
        ('Normal', 'Terbatas', 'Sepi', 'Beli Normal'),
        ('Normal', 'Terbatas', 'Normal', 'Amankan Stok Ekstra'),
        ('Normal', 'Terbatas', 'Ramai', 'Amankan Stok Ekstra'),
        ('Normal', 'Melimpah', 'Sepi', 'Beli Harian'),
        ('Normal', 'Melimpah', 'Normal', 'Beli Normal'),
        ('Normal', 'Melimpah', 'Ramai', 'Amankan Stok Ekstra'),
        # Harga Naik (R10 - R18)
        ('Naik', 'Langka', 'Sepi', 'Beli Normal'),
        ('Naik', 'Langka', 'Normal', 'Amankan Stok Ekstra'),
        ('Naik', 'Langka', 'Ramai', 'Amankan Stok Ekstra'),
        ('Naik', 'Terbatas', 'Sepi', 'Beli Harian'),
        ('Naik', 'Terbatas', 'Normal', 'Beli Normal'),
        ('Naik', 'Terbatas', 'Ramai', 'Amankan Stok Ekstra'),
        ('Naik', 'Melimpah', 'Sepi', 'Beli Harian'),
        ('Naik', 'Melimpah', 'Normal', 'Beli Normal'),
        ('Naik', 'Melimpah', 'Ramai', 'Amankan Stok Ekstra'),
        # Harga Melonjak (R19 - R27)
        ('Melonjak', 'Langka', 'Sepi', 'Beli Harian'),
        ('Melonjak', 'Langka', 'Normal', 'Beli Normal'),
        ('Melonjak', 'Langka', 'Ramai', 'Amankan Stok Ekstra'),
        ('Melonjak', 'Terbatas', 'Sepi', 'Beli Harian'),
        ('Melonjak', 'Terbatas', 'Normal', 'Beli Harian'),
        ('Melonjak', 'Terbatas', 'Ramai', 'Beli Normal'),
        ('Melonjak', 'Melimpah', 'Sepi', 'Beli Harian'),
        ('Melonjak', 'Melimpah', 'Normal', 'Beli Harian'),
        ('Melonjak', 'Melimpah', 'Ramai', 'Beli Normal'),
    ]

    rules = [
        ctrl.Rule(harga[h] & pasokan[p] & permintaan[m], urgensi[o])
        for h, p, m, o in daftar_aturan_teks
    ]

    sistem = ctrl.ControlSystem(rules)
    return harga, pasokan, permintaan, urgensi, sistem, daftar_aturan_teks

harga_var, pasokan_var, permintaan_var, urgensi_var, sistem_spk, rules_list = bangun_model_fuzzy()

def hitung_keputusan(nilai_harga, nilai_pasokan, nilai_permintaan):
    sim = ctrl.ControlSystemSimulation(sistem_spk)
    sim.input['harga'] = nilai_harga
    sim.input['pasokan'] = nilai_pasokan
    sim.input['permintaan'] = nilai_permintaan
    sim.compute()

    skor = round(float(sim.output['urgensi']), 2)

    # Derajat keanggotaan input aktif
    deg_h = {t: round(float(fuzz.interp_membership(harga_var.universe, harga_var[t].mf, nilai_harga)), 3) for t in harga_var.terms}
    deg_p = {t: round(float(fuzz.interp_membership(pasokan_var.universe, pasokan_var[t].mf, nilai_pasokan)), 3) for t in pasokan_var.terms}
    deg_m = {t: round(float(fuzz.interp_membership(permintaan_var.universe, permintaan_var[t].mf, nilai_permintaan)), 3) for t in permintaan_var.terms}

    # Hitung area agregasi output untuk visualisasi Centroid
    agregasi_mf = np.zeros_like(urgensi_var.universe, dtype=float)
    aturan_aktif = []
    for idx, (h_t, p_t, m_t, o_t) in enumerate(rules_list, start=1):
        alpha = min(deg_h[h_t], deg_p[p_t], deg_m[m_t])
        if alpha > 0:
            aturan_aktif.append((f"R{idx}", h_t, p_t, m_t, o_t, round(alpha, 3)))
            clipped = np.fmin(alpha, urgensi_var[o_t].mf)
            agregasi_mf = np.fmax(agregasi_mf, clipped)

    # Kategori keputusan akhir
    deg_out = {t: float(fuzz.interp_membership(urgensi_var.universe, urgensi_var[t].mf, skor)) for t in urgensi_var.terms}
    keputusan = max(deg_out, key=deg_out.get)

    return skor, keputusan, deg_h, deg_p, deg_m, agregasi_mf, aturan_aktif

# ------------------------------------------------------------------------------
# DATA 20 SKENARIO UJI KALIBRASI TEGAL (BAWAAN / DEFAULT)
# ------------------------------------------------------------------------------
def muat_data_skenario():
    data = [
        ("S01", "Januari 2026", 12500, 90, 50, "Harga awal tahun stabil di Pasar Pagi Tegal, stok melimpah, hari kerja normal.", "Beli Normal"),
        ("S02", "Februari 2026", 13000, 85, 25, "Harga stabil Rp13.000/kg, stok agen melimpah, cuaca cerah hari biasa sepi.", "Beli Harian"),
        ("S03", "Maret 2026", 13500, 60, 90, "Harga normal menjelang libur Idulfitri (SKB 2026), permintaan tahu aci ramai.", "Amankan Stok Ekstra"),
        ("S04", "April 2026", 14000, 55, 55, "Pasca-Lebaran harga eceran bertahan di Rp14.000/kg, pasokan kembali normal.", "Amankan Stok Ekstra"),
        ("S05", "Mei 2026", 13500, 40, 85, "Menjelang libur Iduladha (SKB 2026), harga terjangkau namun kiriman terbatas.", "Amankan Stok Ekstra"),
        ("S06", "Juni 2026", 13000, 25, 20, "Stok agen terbatas karena jeda distribusi, harga murah dan hari biasa sepi.", "Beli Normal"),
        ("S07", "Juli 2026", 14000, 80, 80, "Libur sekolah pertengahan tahun mendorong keramaian wisata Tegal, harga normal.", "Amankan Stok Ekstra"),
        ("S08", "Agustus 2026", 15500, 55, 85, "Harga mulai merangkak naik saat kemarau, permintaan ramai jelang 17 Agustus.", "Amankan Stok Ekstra"),
        ("S09", "Agustus 2026", 16000, 50, 55, "Fase awal kenaikan harga akibat menyusutnya panen singkong, pasokan normal.", "Beli Normal"),
        ("S10", "September 2026", 16500, 55, 20, "Harga naik ke Rp16.500/kg, kemarau cerah hari kerja membuat pembeli sepi.", "Beli Harian"),
        ("S11", "September 2026", 17000, 20, 60, "Harga naik dan pasokan singkong mulai langka, permintaan harian stabil.", "Amankan Stok Ekstra"),
        ("S12", "Oktober 2026", 17500, 85, 25, "Harga naik tinggi namun stok toko bahan kue melimpah dan pasar sepi.", "Beli Harian"),
        ("S13", "Oktober 2026", 18000, 25, 90, "Harga menyentuh Rp18.000/kg, pasokan menipis dan hujan awal musim ramai.", "Amankan Stok Ekstra"),
        ("S14", "November 2026", 19500, 55, 55, "Harga menembus Rp19.500/kg di Tegal, pasokan terbatas, pembeli hari biasa.", "Beli Harian"),
        ("S15", "November 2026", 20000, 20, 85, "Harga tembus Rp20.000/kg di Tegal, barang langka dan hujan sedang BMKG ramai.", "Amankan Stok Ekstra"),
        ("S16", "November 2026", 21000, 55, 20, "Harga melonjak ke Rp21.000/kg pada hari kerja cerah (sepi); cegah modal tertahan.", "Beli Harian"),
        ("S17", "Desember 2026", 20800, 38, 62, "Pasokan distributor mulai langka di awal Desember, jaga stok standar harian.", "Beli Normal"),
        ("S18", "Desember 2026", 21800, 42, 80, "Menjelang libur Natal & Tahun Baru (SKB 2026), harga Rp21.800/kg dan ramai.", "Beli Normal"),
        ("S19", "Desember 2026", 23000, 85, 25, "Harga puncak Rp23.000/kg, stok karungan tersedia dan pembeli sepi; beli harian.", "Beli Harian"),
        ("S20", "Desember 2026", 23500, 80, 82, "Harga ekstrem koridor Pantura Rp23.500/kg jelang akhir tahun, pembeli ramai.", "Beli Normal"),
    ]
    return pd.DataFrame(data, columns=[
        "ID_Skenario", "Periode_Acuan", "Harga_Rp_Kg",
        "Indeks_Pasokan", "Indeks_Permintaan",
        "Keterangan_Kondisi_Tegal", "Target_Keputusan"
    ])

# ------------------------------------------------------------------------------
# ANTARMUKA PENGGUNA (UI)
# ------------------------------------------------------------------------------
st.title("Sistem Pendukung Keputusan Pembelian Stok Tepung Tapioka (Aci)")
st.caption("Berbasis Fuzzy Logic Mamdani (27 Aturan IF-THEN & Centroid) bagi UMKM Olahan Aci di Tegal • S1 Informatika TMU")

tab_spk, tab_validasi, tab_aturan = st.tabs([
    "Simulasi Keputusan Stok",
    "Evaluasi & Validasi 20 Skenario",
    "Basis 27 Aturan IF-THEN"
])

# === TAB 1: SIMULASI KEPUTUSAN ===
with tab_spk:
    st.sidebar.header("Parameter Kondisi Pasar")
    input_harga = st.sidebar.slider(
        "Harga Tapioka Curah Saat Ini (Rp/kg)",
        min_value=12000, max_value=25000, value=20000, step=500,
        help="Normal: Rp12.000–14.000 | Naik: Rp15.000–18.000 | Melonjak: >Rp19.000"
    )
    input_pasokan = st.sidebar.slider(
        "Indeks Ketersediaan Pasokan (0–100)",
        min_value=0, max_value=100, value=20, step=5,
        help="0–35: Langka | 40–70: Terbatas | 75–100: Melimpah"
    )
    input_permintaan = st.sidebar.slider(
        "Indeks Permintaan Musiman (0–100)",
        min_value=0, max_value=100, value=85, step=5,
        help="0–35: Sepi | 40–70: Normal | 75–100: Ramai (Hujan BMKG / Libur SKB)"
    )

    st.sidebar.markdown("---")
    st.sidebar.header("Profil Produksi UMKM")
    kebutuhan_harian = st.sidebar.number_input(
        "Rata-rata Pemakaian Aci Harian (kg/hari)",
        min_value=1, max_value=500, value=15, step=1
    )
    sisa_stok = st.sidebar.number_input(
        "Sisa Stok Aci di Warung/Gudang (kg)",
        min_value=0, max_value=500, value=5, step=1
    )

    # Jalankan inferensi Mamdani
    skor, keputusan, deg_h, deg_p, deg_m, agregasi_mf, aturan_aktif = hitung_keputusan(
        input_harga, input_pasokan, input_permintaan
    )

    # Hitung saran volume pembelian (kg)
    if keputusan == "Beli Harian":
        target_hari = 1
        penjelasan_aksi = "Beli secukupnya untuk operasional hari ini agar modal tidak tertahan."
    elif keputusan == "Beli Normal":
        target_hari = 3
        penjelasan_aksi = "Pertahankan pola belanja rutin standar untuk menjaga kelancaran produksi 3 hari."
    else:
        target_hari = 6
        penjelasan_aksi = "Segera amankan stok cadangan untuk 6 hari ke depan sebelum harga/kelangkaan memburuk."

    saran_beli_kg = max(0, (target_hari * kebutuhan_harian) - sisa_stok)
    estimasi_biaya = saran_beli_kg * input_harga

    # Kartu Metrik Utama
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Skor Urgensi Mamdani", f"{skor} / 100")
    col2.metric("Rekomendasi Keputusan", keputusan)
    col3.metric("Saran Volume Beli", f"{saran_beli_kg} kg", f"Target stok {target_hari} hari")
    col4.metric("Estimasi Modal Belanja", f"Rp {estimasi_biaya:,.0f}".replace(",", "."))

    if keputusan == "Amankan Stok Ekstra":
        st.warning(f"**Saran Tindakan ({keputusan}):** {penjelasan_aksi}")
    elif keputusan == "Beli Normal":
        st.info(f"**Saran Tindakan ({keputusan}):** {penjelasan_aksi}")
    else:
        st.success(f"**Saran Tindakan ({keputusan}):** {penjelasan_aksi}")

    # Visualisasi 4 Kurva Keanggotaan Aktif
    st.subheader("Visualisasi Kurva Keanggotaan Aktif & Defuzzifikasi Centroid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))

    # Plot 1: Harga
    for t in harga_var.terms:
        axes[0, 0].plot(harga_var.universe, harga_var[t].mf, linewidth=2, label=f"{t} (μ={deg_h[t]})")
    axes[0, 0].axvline(input_harga, color='black', linestyle='--', linewidth=1.5)
    axes[0, 0].set_title(f"Input 1: Harga Tapioka (Rp {input_harga:,}/kg)".replace(",", "."))
    axes[0, 0].legend(loc="upper right", fontsize=9)
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Pasokan
    for t in pasokan_var.terms:
        axes[0, 1].plot(pasokan_var.universe, pasokan_var[t].mf, linewidth=2, label=f"{t} (μ={deg_p[t]})")
    axes[0, 1].axvline(input_pasokan, color='black', linestyle='--', linewidth=1.5)
    axes[0, 1].set_title(f"Input 2: Ketersediaan Pasokan (Indeks = {input_pasokan})")
    axes[0, 1].legend(loc="upper right", fontsize=9)
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Permintaan
    for t in permintaan_var.terms:
        axes[1, 0].plot(permintaan_var.universe, permintaan_var[t].mf, linewidth=2, label=f"{t} (μ={deg_m[t]})")
    axes[1, 0].axvline(input_permintaan, color='black', linestyle='--', linewidth=1.5)
    axes[1, 0].set_title(f"Input 3: Permintaan Musiman (Indeks = {input_permintaan})")
    axes[1, 0].legend(loc="upper right", fontsize=9)
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Output & Area Agregasi Centroid
    for t in urgensi_var.terms:
        axes[1, 1].plot(urgensi_var.universe, urgensi_var[t].mf, linewidth=1.8, linestyle=':', label=t)
    axes[1, 1].fill_between(urgensi_var.universe, 0, agregasi_mf, color='#f59e0b', alpha=0.45, label='Area Agregasi MAX')
    axes[1, 1].axvline(skor, color='#dc2626', linestyle='--', linewidth=2.2, label=f'Centroid = {skor}')
    axes[1, 1].set_title(f"Output: Skor Urgensi = {skor} ({keputusan})")
    axes[1, 1].legend(loc="upper left", fontsize=8.5)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)

    # Rincian Aturan yang Terpicu (Transparansi Inferensi)
    with st.expander("Lihat Rincian Aturan IF-THEN yang Aktif (α > 0)"):
        df_aktif = pd.DataFrame(
            aturan_aktif,
            columns=["Kode", "IF Harga", "AND Pasokan", "AND Permintaan", "THEN Keputusan", "Derajat Predikat (α)"]
        )
        st.dataframe(df_aktif, use_container_width=True, hide_index=True)

# === TAB 2: EVALUASI 20 SKENARIO UJI ===
with tab_validasi:
    st.subheader("Pengujian Akurasi Keputusan pada 20 Skenario Pasar Tegal (Jan–Des 2026)")
    uploaded_csv = st.file_uploader("Unggah file CSV skenario uji (opsional, otomatis memakai 20 skenario kalibrasi Tegal jika kosong)", type=["csv"])

    if uploaded_csv is not None:
        df_uji = pd.read_csv(uploaded_csv)
    else:
        df_uji = muat_data_skenario()

    skor_list, pred_list = [], []
    for _, row in df_uji.iterrows():
        s, k, *_ = hitung_keputusan(row["Harga_Rp_Kg"], row["Indeks_Pasokan"], row["Indeks_Permintaan"])
        skor_list.append(s)
        pred_list.append(k)

    df_uji["Skor_Urgensi"] = skor_list
    df_uji["Prediksi_Sistem"] = pred_list
    df_uji["Status"] = np.where(df_uji["Target_Keputusan"] == df_uji["Prediksi_Sistem"], "Sesuai", "Tidak Sesuai")

    jumlah_sesuai = int((df_uji["Status"] == "Sesuai").sum())
    akurasi = (jumlah_sesuai / len(df_uji)) * 100

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Skenario Uji", f"{len(df_uji)} Kasus")
    c2.metric("Keputusan Sesuai", f"{jumlah_sesuai} / {len(df_uji)}")
    c3.metric("Tingkat Kesesuaian (Accuracy)", f"{akurasi:.1f}%")

    st.dataframe(df_uji, use_container_width=True, hide_index=True)

    csv_export = df_uji.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Unduh Laporan Hasil Validasi (.csv)",
        data=csv_export,
        file_name="laporan_validasi_20_skenario_tapioka.csv",
        mime="text/csv"
    )

# === TAB 3: BASIS 27 ATURAN ===
with tab_aturan:
    st.subheader("Matriks Lengkap 27 Aturan IF-THEN (3 × 3 × 3)")
    df_rules = pd.DataFrame([
        (f"R{i}", h, p, m, o) for i, (h, p, m, o) in enumerate(rules_list, start=1)
    ], columns=["ID Aturan", "IF Harga", "AND Pasokan", "AND Permintaan", "THEN Rekomendasi Stok"])
    st.dataframe(df_rules, use_container_width=True, hide_index=True)
