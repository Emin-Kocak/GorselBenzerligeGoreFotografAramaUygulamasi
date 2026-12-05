# Tanıtım Arayüzü Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `app/app.py`'yi 3-4 dakikalık tek kişilik tanıtım için tek sayfalık hikâyeye çevirmek.

**Architecture:** Yalnızca `app/app.py` değişir. Arama `src.search.get_engine(m)` üzerinden yapılır; örnek fotoğraflar
koleksiyon içinden olduğu için `search_by_index(i, k)` kullanılır (sorgu kendisi çıkarılır), yükleme/kamera için `search(image, k)`.

**Tech Stack:** Streamlit 1.68 (`st.camera_input`, `st.metric`, `st.columns`), mevcut `src/search.py`.

**Spec:** `docs/superpowers/specs/2026-12-05-tanitim-arayuzu-design.md`

## Global Constraints
- Arama motoru (`src/`) değişmez.
- Yeni bağımlılık yok.
- Rakamlar sabit: P@10 %81 (ResNet50), %8 (renk), sorgu ~0,04 sn; 8.677 fotoğraf, 101 kategori.
- `use_container_width` kullanılmaz (`width="stretch"`).

## Review Focus
- İlk tıklama yavaş olmamalı → açılışta iki motor + ResNet modeli ısıtılır (`st.cache_resource`).
- Yüklenen/kamera fotoğrafının kategorisi bilinmez → ✓/✗ yok, yalnızca kategori adı.
- PNG (alfa kanallı) ya da gri fotoğraf → `.convert("RGB")`.
- Örnek seçiliyken fotoğraf yüklenirse yüklenen kazanır; yükleme temizlenince örnek seçimi geri gelir.
- Kamera izni verilmezse sayfa çökmez (Streamlit bileşeni kendisi uyarı gösterir).

---

### Task 1: Örnek fotoğrafları seç

**Files:** Modify `app/app.py` (sabit `EXAMPLES`)

- [ ] Koleksiyonda ResNet50 P@10 = 1.0 ve renk P@10 ≤ 0.1 olan, tanıdık kategorilerden 6 indeks bul (scratch betik).
- [ ] `EXAMPLES = [(rel_path, kısa_ad), ...]` olarak yaz; yol → indeks `paths` içinden çözülür.

### Task 2: Sayfa akışını yaz

**Files:** Modify `app/app.py`

**Interfaces:** `get_engine(m).search_by_index(i, k) -> [(path, score)]`, `get_engine(m).search(img, k) -> [(path, score)]`,
`engine.paths/labels/classes`.

- [ ] Bölümler sırayla: başlık+cümle → "Nasıl çalışıyor" 3 kutu → Dene (örnekler / yükle / kamera) → iki yöntem yan yana (5'li 2 satır) → 3 `st.metric`.
- [ ] ✓/✗: sonucun sınıfı == sorgunun sınıfı (yalnızca örnek sorguda); diğer durumlarda kategori adı.
- [ ] Isınma: `@st.cache_resource` ile iki motor yüklenir ve birer kez `encode` çağrılır.

### Task 3: Doğrula

- [ ] `AppTest.from_file("app/app.py").run()` → istisna yok.
- [ ] Tarayıcıda: örnek tıkla → iki satır sonuç ve ✓/✗; PNG yükle → kategori adları; kamera bileşeni görünür.
- [ ] Sunucu logunda uyarı yok.
