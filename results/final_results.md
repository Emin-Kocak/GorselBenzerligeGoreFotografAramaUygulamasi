# Final Değerlendirme Sonuçları

## Deneysel Ayarlar
- Koleksiyon: 8677 görsel, 101 sınıf (arıka plan sınıfı hariç).
- Sorgu sayısı: 505 (her sınıftan 5; seed=42).
- Sorgunun kendisi çıkarıldı; ilgili sonuçlar sorguyla aynı sınıftan gelen sonuçlar olarak değerlendirildi.
- Sıralama derinliği: AP için sorgu dışındaki tüm koleksiyon; P@10 için ilk 10 sonuç.
- Kullanılan indeks: IndexFlatIP, tam (exact) iç çarpım.

## 1. Ana Sonuçlar
| Yöntem | P@10 (%) | Ham P@10 | mAP | Ham mAP |
|---|---:|---:|---:|---:|
| HSV renk histogramı | 8.3 | 0.082886 | 0.041 | 0.040627 |
| ResNet50 | 81.1 | 0.811263 | 0.641 | 0.641369 |

## 2. Bootstrap Güven Aralıkları
| Yöntem | P@10 (%) [%95 GA] | Ham P@10 GA | mAP [%95 GA] | Ham mAP GA |
|---|---:|---:|---:|---:|
| HSV renk histogramı | 8.3 [6.8, 9.9] | [0.067921, 0.099208] | 0.041 [0.032, 0.050] | [0.032334, 0.050085] |
| ResNet50 | 81.1 [78.7, 83.5] | [0.786535, 0.835050] | 0.641 [0.616, 0.667] | [0.615977, 0.666640] |

## 3. Yöntemler Arası Eşleştirilmiş Fark
| Metrik | Ortalama fark (ResNet50 − HSV) | Ham fark | %95 GA | Wilcoxon p |
|---|---:|---:|---:|---:|
| P@10 | 72.8 puan | 0.728119 | [0.701188, 0.754455] | < 0,001 (ham: 1.96485261328e-81) |
| AP/mAP | +0.601 | 0.600550 | [0.575404, 0.625449] | < 0,001 (ham: 2.21293814522e-84) |

## 4. Sınıf Bazlı Analiz
| Sınıf | Görsel sayısı | HSV P@10 (%) | ResNet50 P@10 (%) |
|---|---:|---:|---:|
| Faces | 435 | 38.0 | 74.0 |
| Faces_easy | 435 | 48.0 | 82.0 |
| Leopards | 200 | 36.0 | 100.0 |
| Motorbikes | 798 | 76.0 | 100.0 |
| accordion | 55 | 4.0 | 100.0 |
| airplanes | 800 | 60.0 | 100.0 |
| anchor | 42 | 4.0 | 30.0 |
| ant | 42 | 4.0 | 40.0 |
| barrel | 47 | 0.0 | 66.0 |
| bass | 54 | 0.0 | 72.0 |
| beaver | 46 | 0.0 | 60.0 |
| binocular | 33 | 0.0 | 88.0 |
| bonsai | 128 | 8.0 | 96.0 |
| brain | 98 | 18.0 | 96.0 |
| brontosaurus | 43 | 0.0 | 36.0 |
| buddha | 85 | 2.0 | 94.0 |
| butterfly | 91 | 2.0 | 48.0 |
| camera | 50 | 10.0 | 94.0 |
| cannon | 43 | 0.0 | 64.0 |
| car_side | 123 | 94.0 | 100.0 |
| ceiling_fan | 47 | 0.0 | 72.0 |
| cellphone | 59 | 2.0 | 100.0 |
| chair | 62 | 0.0 | 76.0 |
| chandelier | 107 | 2.0 | 78.0 |
| cougar_body | 47 | 8.0 | 74.0 |
| cougar_face | 69 | 8.0 | 80.0 |
| crab | 73 | 0.0 | 72.0 |
| crayfish | 70 | 2.0 | 62.0 |
| crocodile | 50 | 2.0 | 52.0 |
| crocodile_head | 51 | 6.0 | 76.0 |
| cup | 57 | 2.0 | 94.0 |
| dalmatian | 67 | 2.0 | 100.0 |
| dollar_bill | 52 | 10.0 | 90.0 |
| dolphin | 65 | 16.0 | 100.0 |
| dragonfly | 68 | 2.0 | 86.0 |
| electric_guitar | 75 | 2.0 | 76.0 |
| elephant | 64 | 2.0 | 76.0 |
| emu | 53 | 4.0 | 94.0 |
| euphonium | 64 | 6.0 | 80.0 |
| ewer | 85 | 4.0 | 100.0 |
| ferry | 67 | 0.0 | 100.0 |
| flamingo | 67 | 6.0 | 90.0 |
| flamingo_head | 45 | 2.0 | 70.0 |
| garfield | 34 | 22.0 | 82.0 |
| gerenuk | 34 | 6.0 | 78.0 |
| gramophone | 51 | 6.0 | 94.0 |
| grand_piano | 99 | 4.0 | 100.0 |
| hawksbill | 100 | 0.0 | 100.0 |
| headphone | 42 | 8.0 | 94.0 |
| hedgehog | 54 | 2.0 | 92.0 |
| helicopter | 88 | 4.0 | 88.0 |
| ibis | 80 | 2.0 | 88.0 |
| inline_skate | 31 | 4.0 | 78.0 |
| joshua_tree | 64 | 0.0 | 90.0 |
| kangaroo | 86 | 4.0 | 96.0 |
| ketch | 114 | 10.0 | 82.0 |
| lamp | 61 | 2.0 | 82.0 |
| laptop | 81 | 10.0 | 100.0 |
| llama | 78 | 0.0 | 76.0 |
| lobster | 41 | 4.0 | 54.0 |
| lotus | 66 | 2.0 | 62.0 |
| mandolin | 43 | 4.0 | 56.0 |
| mayfly | 40 | 4.0 | 48.0 |
| menorah | 87 | 8.0 | 92.0 |
| metronome | 32 | 8.0 | 90.0 |
| minaret | 76 | 28.0 | 100.0 |
| nautilus | 55 | 0.0 | 90.0 |
| octopus | 35 | 14.0 | 28.0 |
| okapi | 39 | 2.0 | 92.0 |
| pagoda | 47 | 20.0 | 86.0 |
| panda | 38 | 2.0 | 96.0 |
| pigeon | 45 | 0.0 | 90.0 |
| pizza | 53 | 10.0 | 100.0 |
| platypus | 34 | 0.0 | 60.0 |
| pyramid | 57 | 4.0 | 64.0 |
| revolver | 82 | 10.0 | 100.0 |
| rhino | 59 | 0.0 | 98.0 |
| rooster | 49 | 6.0 | 94.0 |
| saxophone | 40 | 6.0 | 100.0 |
| schooner | 63 | 0.0 | 58.0 |
| scissors | 39 | 6.0 | 80.0 |
| scorpion | 84 | 4.0 | 100.0 |
| sea_horse | 57 | 4.0 | 48.0 |
| snoopy | 35 | 16.0 | 60.0 |
| soccer_ball | 64 | 4.0 | 100.0 |
| stapler | 45 | 10.0 | 72.0 |
| starfish | 86 | 8.0 | 100.0 |
| stegosaurus | 59 | 2.0 | 74.0 |
| stop_sign | 64 | 2.0 | 100.0 |
| strawberry | 35 | 2.0 | 86.0 |
| sunflower | 85 | 22.0 | 92.0 |
| tick | 49 | 6.0 | 100.0 |
| trilobite | 86 | 18.0 | 100.0 |
| umbrella | 75 | 10.0 | 88.0 |
| watch | 239 | 2.0 | 98.0 |
| water_lilly | 37 | 2.0 | 46.0 |
| wheelchair | 59 | 4.0 | 58.0 |
| wild_cat | 34 | 0.0 | 52.0 |
| windsor_chair | 56 | 2.0 | 96.0 |
| wrench | 39 | 0.0 | 32.0 |
| yin_yang | 60 | 6.0 | 94.0 |

### ResNet50'ye göre P@10 en yüksek 3 sınıf
| Sınıf | Görsel sayısı | ResNet50 P@10 (%) | Ham ResNet50 | HSV P@10 (%) | Ham HSV |
|---|---:|---:|---:|---:|---:|
| Leopards | 200 | 100.0 | 1.000000 | 36.0 | 0.360000 |
| Motorbikes | 798 | 100.0 | 1.000000 | 76.0 | 0.760000 |
| accordion | 55 | 100.0 | 1.000000 | 4.0 | 0.040000 |

### ResNet50'ye göre P@10 en düşük 3 sınıf
| Sınıf | Görsel sayısı | ResNet50 P@10 (%) | Ham ResNet50 | HSV P@10 (%) | Ham HSV |
|---|---:|---:|---:|---:|---:|
| octopus | 35 | 28.0 | 0.280000 | 14.0 | 0.140000 |
| anchor | 42 | 30.0 | 0.300000 | 4.0 | 0.040000 |
| wrench | 39 | 32.0 | 0.320000 | 0.0 | 0.000000 |

### HSV P@10 en yüksek ilk 3 sınıf
| Sınıf | Görsel sayısı | HSV P@10 (%) | Ham HSV |
|---|---:|---:|---:|
| car_side | 123 | 94.0 | 0.940000 |
| Motorbikes | 798 | 76.0 | 0.760000 |
| airplanes | 800 | 60.0 | 0.600000 |

## 5. Hata Analizi
### ResNet50: en sık ilk 10 yanlış eşleşme çiftleri
| Sorgu sınıfı | Yanlış çıkan sınıf | Sıklık |
|---|---|---:|
| schooner | ketch | 21 |
| crocodile | crocodile_head | 17 |
| lotus | water_lilly | 17 |
| lobster | crayfish | 16 |
| wheelchair | Motorbikes | 16 |
| flamingo_head | flamingo | 15 |
| mandolin | electric_guitar | 15 |
| water_lilly | lotus | 14 |
| Faces | Faces_easy | 13 |
| brontosaurus | elephant | 12 |

### HSV: en sık ilk 10 yanlış eşleşme çiftleri
| Sorgu sınıfı | Yanlış çıkan sınıf | Sıklık |
|---|---|---:|
| headphone | Motorbikes | 22 |
| inline_skate | Motorbikes | 20 |
| Faces | Faces_easy | 16 |
| camera | Motorbikes | 16 |
| electric_guitar | airplanes | 16 |
| wheelchair | Motorbikes | 16 |
| dolphin | airplanes | 15 |
| ferry | airplanes | 14 |
| pyramid | airplanes | 14 |
| chair | Motorbikes | 13 |

## 6. Süre Ölçümleri
### Donanım
- CPU: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics
- GPU: Bulunmuyor (CPU kullanılıyor)
- PyTorch cihazı: cpu
- RAM: 31.23 GB

### a) Yalnız arama süresi
| Yöntem | Ortalama (ms) | Medyan (ms) |
|---|---:|---:|
| HSV renk histogramı | 1.358 | 1.315 |
| ResNet50 | 48.396 | 50.197 |
- Kapsam: 505 sorgu, her sorgu 10 tekrar; özellik çıkarımı + FAISS indeks arama değil, yalnız işlenen sorgu görselinin vektörle encode edilmesi ve FAISS aramasıdır. Görsel diskten okunmadı.

### b) Uygulama içi uçtan uca süre
| Yöntem | Ortalama (ms) | Medyan (ms) | Örnek sayısı |
|---|---:|---:|---:|
| HSV renk histogramı | 3.174 | 3.110 | 505 |
| ResNet50 | 50.656 | 50.489 | 505 |
- Kapsam: diskten görsel yükleme, RGB dönüşümü, ön işleme, özellik çıkarımı, FAISS araması ve sonuç listeleme. İlk 10 çağrı ısınma için atıldı.

### c) ResNet50 model ilk yükleme süresi
- 0.397 sn (yüklendikten sonra hazır model; ağırlıkları indirme önbelleğine bağlı olabilir).

## 7. Grafik Dosyaları
- `fig1_yontem_karsilastirma.png`
- `fig2_ornek_sonuclar.png`
- `fig3_sinif_bazli.png`

## Örnek sorgular
- Başarılı ResNet50 sorgusu: `caltech101/101_ObjectCategories/Faces/image_0335.jpg` (P@10=100.0%, AP=0.576)
- Başarısız ResNet50 sorgusu: `caltech101/101_ObjectCategories/ant/image_0017.jpg` (P@10=0.0%, AP=0.013)

## Dikkat edilecekler
- Hafta 5 hedefleri: HSV P@10 ≈ %8,3 ve mAP ≈ 0,041; ResNet50 P@10 ≈ %81,1 ve mAP ≈ 0,641.
- Bu çalışmadaki HSV P@10: 8.3%; mAP: 0.041.
- Bu çalışmadaki ResNet50 P@10: 81.1%; mAP: 0.641.
- Sorgunun kendisi kodda `row = row[row != query_index]` satırıyla sonuçlardan çıkarıldı.
- AP, sorgu çıkarıldıktan sonra kalan tüm koleksiyon sıralaması üzerinde hesaplandı.
- Arama süresi özellik çıkarımını kapsamaz; uçtan uca süre disk yükleme ve çıkarımı kapsar.
- Bootstrap yineleme sayısı 10.000 ve seed 42; Wilcoxon testindeki sıfır farklar SciPy'nin varsayılan zero_method='wilcox' yöntemiyle işlendi.
- Bu çıkarımda mevcut özellik dosyaları ve mevcut `SearchEngine`/`evaluate.py` sözleşmeleri kullanıldı; yeni ana kod değiştirilmedi.
