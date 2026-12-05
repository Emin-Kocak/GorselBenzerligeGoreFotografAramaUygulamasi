# Tanıtım arayüzü — kısa tasarım

## Amaç
Ders için 3-4 dakikalık, tek kişinin yaptığı proje tanıtımı. Slayt yok; arayüzün kendisi projeyi anlatır.
Öğretmen teknik ayrıntı istemiyor. Hedef: tam puan.

## Hedefler
- Projenin ne yaptığını tek cümlede söylemek.
- Canlı aramayla çalıştığını göstermek.
- Aynı fotoğrafta renk yöntemi ile ResNet50'yi yan yana göstermek (doğru/yanlış işaretli).
- Başarıyı üç büyük rakamla vermek: %81 doğruluk, %8 renk yöntemi, ~0,04 sn arama.

## Hedef dışı
- Tablolar, istatistik testleri, sınıf bazlı listeler, grafik sayfaları (sorulursa `results/` klasöründe hazır).
- Ayrı bir web sitesi (FastAPI vb.). Streamlit yeterli.

## Olmaması gerekenler
- Sunum sırasında takılan ya da 15 sn bekleten ilk arama.
- Metin yığını; anlatıcının okuması gereken uzun paragraflar.

## Yaklaşımlar
- **A · Tek sayfa, yukarıdan aşağı hikâye** — seçildi. Kaydırarak anlatılır, sekme yok, karşılaştırma tek bakışta.
- B · Üç sekme (Proje / Dene / Sonuçlar) — anlatırken sekme değiştirmek ve yöntemi elle seçmek vakit kaybettirir.
- Nasıl yapılacağı: mevcut `app/app.py` (Streamlit) genişletilir; arama motoru (`src/search.py`) değişmez.
  Ayrı bir site seçeneği zaten elendi.

## Sayfa akışı (onaylandı, ~3,5 dk)
1. **Başlık + tek cümle:** "Bir fotoğraf verin, 8.677 fotoğraf arasından en benzerlerini saniyenin altında bulalım." (101 kategori)
2. **Nasıl çalışıyor:** üç kutu — 📷 Fotoğraf → 🧠 Yapay zekâ fotoğrafı 2048 sayıya çevirir → 🔍 en yakın sayılar = en benzer fotoğraflar.
3. **Dene:** hazır örnek fotoğraflar (tıklanır), fotoğraf yükleme ya da **kamera** (`st.camera_input`). Üçü aynı sorgu alanını besler.
4. **Aynı fotoğraf, iki yöntem:** üstte renk yöntemi, altta ResNet50; her biri 5'li iki satır = 10 sonuç.
5. **Sonuç:** üç büyük rakam (`st.metric`).

Elenenler: fotoğraf haritası (yeni kütüphane, soyut), "nerede zorlanıyor" bölümü (süre).
Sunumdan önce kamerayla hangi nesnenin deneneceği prova edilmeli (veri setinde olan bir kategori: cellphone, chair, watch, scissors, cup...).

## Güncelleme (2026-12-06): görsel tarz ve iki arayüz
- Kamera kaldırıldı: sunumda telefonla çekilen fotoğraflar **yüklenerek** gösterilecek.
- Tarz: **"Galeri / müze kataloğu"** (kullanıcı seçti). Krem zemin `#f4efe6`, mürekkep `#1d1a16`, soluk `#8a7f70`,
  vurgu kiremit `#b23a1e`; başlıklar serif (Georgia), etiketler küçük büyük-harf sans; ince çizgiler.
  Yanlış sonuçlar soluk, doğrular tam renk. **Emoji, gradyan, neon, renkli kutu yok** (kullanıcı bunları "AI slop" buluyor).
- İki arayüz aynı tarzda: Streamlit (`app/app.py`, tema + HTML ızgara) ve özel site (`app/server.py` Starlette + `app/static/index.html`).
  Ortak mantık `app/demo.py`'de (örnekler, iki yöntemle karşılaştırma). Yeni bağımlılık yok (Starlette/uvicorn Streamlit ile geliyor).
- Özel sitede: sürükle-bırak yükleme, sonuçların sırayla belirmesi (azaltılmış hareket tercihine uyar), görsel yolları yalnızca veri klasörü içinden.

## Kararlarım (düzeltebilirsin)
- **✓/✗ işaretleri yalnızca örnek fotoğraflarda çıkar.** Yüklenen dışarıdan bir fotoğrafın kategorisi bilinmez; o zaman işaret yerine
  yalnızca sonuçların kategori adı gösterilir.
- **Örnek fotoğraflar:** veri setinden 6 tane, farklı kategorilerden ve farkın net göründüğü (ResNet50 iyi, renk kötü) örnekler.
  Örnek sorgu kendi sonuçlarında çıkmaz (`search_by_index`).
- **Isınma:** uygulama açılırken iki motor ve model önceden yüklenir; ilk arama da hızlı olur.
- Rakamlar `results/evaluation_summary.txt` değerlerinden sabit yazılır (değişmeyecekler).
- Görünüm Streamlit'in kendi teması; tasarım cilası hedef dışı.

## Kurucuya kalanlar
- Örnek fotoğrafların hangileri olacağı (yukarıdaki ölçüte göre).
- Metinlerin son hali.
