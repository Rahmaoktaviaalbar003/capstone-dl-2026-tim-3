import io
import wave

import numpy as np
import pytest

from src.protokol import data


def test_geser_dalam_peserta_tanpa_wrap(monkeypatch):
    baris = [
        {"no": str(urutan), "partisipan": peserta}
        for urutan, peserta in enumerate(["P01"] * 4 + ["P02"] * 4, 1)
    ]
    monkeypatch.delenv("HALOMEJA_GESER", raising=False)
    a1 = data.pasangan_label_audio(list(reversed(baris)))
    assert [(a["no"], b["no"]) for a, b in a1] == [("1", "3"), ("2", "4"), ("5", "7"), ("6", "8")]
    assert all(a["partisipan"] == b["partisipan"] for a, b in a1)
    monkeypatch.setenv("HALOMEJA_GESER", "0")
    assert data.pasangan_label_audio(baris) == list(zip(baris, baris))
    with pytest.raises(ValueError, match="harus 0"):
        data.pasangan_label_audio(baris, 1)


def test_split_menjaga_peserta_dan_seed():
    peserta = [f"P{i:02}" for i in range(1, 9)] * 32
    grup = [set(g) for g in data.grup_primer(peserta)]
    assert [len(g) for g in grup] == [5, 1, 2]
    assert not (grup[0] & grup[1] or grup[0] & grup[2] or grup[1] & grup[2])
    assert set.union(*grup) == set(peserta)
    assert grup == [set(g) for g in data.grup_primer(list(reversed(peserta)))]


def test_potong_jendela_senyap_dan_berenergi():
    laju = data.SR_TARGET
    senyap = np.arange(int(2.5 * laju), dtype=np.float32)
    hasil = data._ekstrak_window_1s(senyap, is_diam=True)
    np.testing.assert_array_equal(hasil, senyap[int(1.25 * laju):int(2.25 * laju)])
    ucapan = np.zeros(int(2.5 * laju), dtype=np.float32)
    ucapan[:laju] = 5
    ucapan[-800:] = 1
    klip = data._ekstrak_window_1s(ucapan, is_diam=False)
    np.testing.assert_array_equal(klip, ucapan[-laju:])
    with pytest.raises(ValueError, match="satu detik"):
        data._ekstrak_window_1s(ucapan[:2 * laju - 1], is_diam=False)


def test_potong_audio_melintasi_wav():
    def buka(nama):
        berkas = io.BytesIO()
        with wave.open(berkas, "wb") as wav:
            wav.setparams((1, 2, 1000, 0, "NONE", "not compressed"))
            wav.writeframes(np.full(20, int(nama), dtype="<i2").tobytes())
        berkas.seek(0)
        return berkas

    indeks = [
        {"berkas": "0", "jumlah_sampel": 20, "t_mulai_host": 0},
        {"berkas": "220", "jumlah_sampel": 20, "t_mulai_host": 0.022},
    ]
    klip = data._audio_sim(buka, indeks, 0.018, 1000, 6)
    np.testing.assert_allclose(klip * 32768, [0, 0, 220 / 3, 440 / 3, 220, 220])
    with pytest.raises(ValueError, match="tidak lengkap"):
        data._audio_sim(buka, indeks, 0.018, 1000, 30)
