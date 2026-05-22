# Radyoloji Rapor Denetim Sistemi (Rapor - Transkript)

BT Toraks raporlarında raportör çıktısı (rapor) ile radyolog dikte kaydı (transkript) arasındaki uyumsuzlukları tespit eden fine-tuned LLM sistemi. Qwen3-14B üzerine LoRA ile eğitilmiş; FastAPI aracılığıyla servis edilmektedir.

---

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `train.ipynb` | Fine-tuning ve validasyon notebook'u |
| `radyoloji_denetim_api.py` | Inference + API servisi |
| `radyoloji_train.jsonl` | Eğitim veri seti (%90) |
| `radyoloji_val.jsonl` | Validasyon veri seti (%10) |
| `radyoloji_test.jsonl` | Test veri seti |

---

## Kurulum

```bash
pip install unsloth peft transformers accelerate bitsandbytes \
            trl datasets fastapi uvicorn pyngrok nest-asyncio scikit-learn
```

> Google Colab önerilir — GPU: A100 veya G4, High RAM seçeneği açık olmalı.

---

## Eğitim

### 1. Veri formatı — `radyoloji_train.jsonl` ve `radyoloji_val.jsonl`

Her satır bir JSON nesnesidir. İki alan zorunludur:

```json
{
  "rapor": "## BT, toraks   (Toraks)\n\nSolunum artefaktlarına bağlı değerlendirme suboptimaldir. \n \n Sağ aberan subklavian arter izlenmiştir.  \n Kardiotorasik oran kalp lehine artmıştır.   \n Perikardial alanda minimal efüzyon dikkati çekmiştir.   \n Hemotoraks lehine bulgu saptanmadı. \n Pnömotoraks gözlenmedi. \n Sol akciğer alt lob tama yakın kollabedir. \n Her iki akciğerde interlobüler septal kalınlaşmalar, bant atelektaziler izlenmiştir. Bulgular kardiovasküler yetmezlik ile uyumludur. \n Her iki hemitoraksta sağda 15 mm, solda 20 mm plevral effüzyon izlenmiştir.   \n Sternumda metalik klipsler izlenmektedir.   \n Sağ adrenal bezde 20 mm çapında nodüler kalınlaşma dikkati çekmiştir (adenom?).",
  "transkript": "Solunum atıflarını yazalım. Torakal veya torakal ve sağ abeden su kıvreden artar izlenmiştir. Kart artmıştır. Perikardial hatta minimal efüzyon izlenmiştir. Her iki hemitoraksta sağda belirgin yerinde 15, solda belirgin yerinde 20 mm ölçülen pleval efüzyon izlenmiştir. Sternomiye ait görünümler izlenmiştir. Sol akciğer alt lob tam yakınıyla kollebedir. Her iki akciğerde interloblar septal anlaşmalar bant izlenmiştir. Bulgular kardiyovasküler yetmezlikle uyumludur diye yazalım. Sağ adrenal bezde 20 mm çapında nodüler kalınlaşma dikkat çekmiştir. Adenom soru işareti diyelim. Hastayı bu şekliyle bitirelim."
}
```

- `rapor` — raportörün yazdığı nihai rapor (denetlenecek metin)
- `transkript` — radyolog dikte kaydının metni (altın standart)
- `cevap` — modelin öğrenmesi gereken hedef JSON çıktısı (aşağıdaki şemaya uymalı)

**`cevap` şeması (Altın Standart / Hata Yok - Eğitim Seti Formatı):**

```json
{
  "skor": 100,
  "uygun": true,
  "hatalar": [],
  "ozet": "Rapor, transkriptte belirtilen tüm tıbbi bulguları eksiksiz ve doğru bir şekilde içermektedir. Herhangi bir yazım, dilbilgisi veya anlamsal hata tespit edilmemiştir."
}
```

**`cevap` şeması (Denetim Tespit - Örnek Hata Senaryosu):**

```json
{
  "skor": 30,
  "uygun": false,
  "hatalar": [
    {
      "tur": "semantic",
      "transkript_ifade": "Sol alt lobda konsolidasyon",
      "rapor_ifade": "Sağ alt lobda konsolidasyon",
      "aciklama": "Transkriptte sol yazmasına rağmen raporda sağ yazılmış."
    }
  ],
  "ozet": "Kritik lokalizasyon hatası mevcut. Sol/sağ karışıklığı tanısal kararı doğrudan etkiler."
}
```

Desteklenen hata türleri: `semantic` · `omission` · `hallucination` · `typographical` · `syntactic`

> **Not:** Aşağıdaki 4 cümle standarttır ve `cevap` içinde hiçbir zaman hata olarak işaretlenmemelidir:
> - `"Hemotoraks lehine bulgu saptanmadı."`
> - `"Pnömotoraks gözlenmedi."`
> - `"Her iki akciğerde acil şartlarda değerlendirmede majör patoloji saptanmamıştır."`
> - `"Plevral efüzyon izlenmedi."`

---

### 2. `train.ipynb` içindeki ayarlar

```python
BASE_MODEL_PATH   = "/root/.cache/modelscope/hub/models/unsloth/Qwen3-14B-bnb-4bit"
TRAIN_FILE        = "/content/drive/MyDrive/radyoloji_train.jsonl"
VAL_FILE          = "/content/drive/MyDrive/radyoloji_val.jsonl"
OUTPUT_DIR        = "/content/radyoloji-qwen3-14b-lora"
SAVE_ZIP_PATH     = "/content/drive/MyDrive/radyoloji-qwen3-14b-lora.zip"

BATCH_SIZE  = 2
GRAD_ACCUM  = 4   # efektif batch: 8
EPOCHS      = 3
LR          = 2e-4
```

LoRA hedef katmanları: `q_proj · k_proj · v_proj · o_proj · gate_proj · up_proj · down_proj`  
`r=16`, `lora_alpha=16`, `lora_dropout=0.05`

### 3. Çalıştırma

`train.ipynb` notebook'unu Google Colab üzerinde açıp sırasıyla tüm hücreleri çalıştırabilirsiniz. Hücreler şunları gerçekleştirir:
1. Gerekli kütüphaneleri kurar ve Google Drive'ı mount eder.
2. Model ve tokenizer'ı `Unsloth` ile yükler.
3. Eğitim ve validasyon veri setlerini yükleyip tokenizasyon işleminden geçirir.
4. `SFTTrainer` ile LoRA eğitimini başlatır (50 adımda bir validasyon kaybını takip eder).
5. Eğitilmiş adaptörü kaydeder ve zip formatında Google Drive'a yedekler.

---

## Inference / API

### 1. Model yükleme

`radyoloji_denetim_api.py` içindeki iki yolu kendi dosya konumlarınıza göre güncelleyin:

```python
BASE_MODEL_PATH   = "/root/.cache/modelscope/hub/models/unsloth/Qwen3-14B-bnb-4bit"
LORA_ADAPTER_PATH = "/content/radyoloji-qwen3-14b-lora"
```

### 2. ngrok token

```python
NGROK_TOKEN = ""   # ngrok.com > Your Authtoken
api_baslat(ngrok_token=NGROK_TOKEN, port=8000)
```

### 3. Endpoint'ler

#### `POST /degerlendir` — tekil denetim

```bash
curl -X POST {URL}/degerlendir \
  -H "Content-Type: application/json" \
  -d '{
    "worknum": 101,
    "rapor": "Hemotoraks lehine bulgu saptanmadı.\nPnömotoraks gözlenmedi.\nPlevral efüzyon izlenmedi.\nSağ alt lobda konsolidasyon izlenmektedir.",
    "transkript": "Sol alt lobda konsolidasyon mevcut, pnömoni düşünüldü."
  }'
```

**Yanıt:**

```json
{
  "worknum": 101,
  "degerlendirme": {
    "skor": 30,
    "uygun": false,
    "hatalar": [
      {
        "tur": "semantic",
        "transkript_ifade": "Sol alt lobda konsolidasyon",
        "rapor_ifade": "Sağ alt lobda konsolidasyon",
        "aciklama": "Transkriptte 'sol' yazmasına rağmen raporda 'sağ' yazılmış."
      }
    ],
    "ozet": "Kritik lokalizasyon hatası tespit edildi."
  }
}
```

---

#### `POST /metrik` — toplu test ve metrik hesaplama

Test seti için `radyoloji_test.jsonl` formatını kullanın. Her satırda `gercek_etiket` alanı bulunmalıdır (`true` = raporda hata var):

```json
{"rapor": "...", "transkript": "...", "gercek_etiket": true}
```

```bash
curl -X POST {URL}/metrik \
  -H "Content-Type: application/json" \
  -d '{
    "test_seti": [
      {"rapor": "...", "transkript": "...", "gercek_etiket": true},
      {"rapor": "...", "transkript": "...", "gercek_etiket": false}
    ]
  }'
```

**Yanıt:**

```json
{
  "ornek_sayisi": 1024,
  "accuracy": 0.948,
  "precision": 0.923,
  "recall": 0.923,
  "f1_score": 0.919
}
```

---

#### `GET /` — sağlık kontrolü

```json
{"durum": "aktif", "model": "Qwen3-14B-LoRA (Radyoloji Fine-tuned)"}
```