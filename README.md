# ERAsist Türkçe Duygu Sınıflandırma Sistemi

`dbmdz/bert-base-turkish-cased` (BERTurk) tabanlı, 9 sınıflı Türkçe duygu sınıflandırma modülü ve ERAsist entegrasyonu.

## Desteklenen Duygu Sınıfları
- `Mutluluk`
- `Üzüntü`
- `Öfke`
- `Korku`
- `Tiksinme`
- `Şaşkınlık`
- `Minnet`
- `Pişmanlık`
- `Nötr`

## Kurulum (Arkadaşının Bilgisayarında)

1. Depoyu klonla (Git LFS ile eğitilmiş model de otomatik iner):
   ```bash
   git lfs install
   git clone https://github.com/dtb-collab/erasist-duygu-analizi.git
   cd erasist-duygu-analizi
   ```

2. Gerekli kütüphaneleri kur:
   ```bash
   pip install -r requirements.txt
   ```
   *(NVIDIA GPU varsa `requirements.txt` içindeki CUDA `torch` satırıyla kurulum hızlanır; GPU yoksa CPU ile de çalışır.)*

3. Çalıştır:
   ```bash
   python main.py
   ```
   Tek cümle / JSON çıktı testi:
   ```bash
   python main.py --text "Bugün çok mutluyum" --json
   ```

## Kod İçinden Kullanım (`emotion_classifier.py`)

```python
from emotion_classifier import analyze_emotion

sonuc = analyze_emotion("Yanımda olduğun için sana minnettarım.")
print(sonuc["predicted_emotion"], sonuc["confidence"])
```

## Dosyalar
- `emotion_classifier.py`: Bağımsız BERTurk duygu sınıflandırma modülü (`analyze_emotion`).
- `main.py`: ERAsist giriş noktası (`process_transcript`, CLI).
- `download_dataset.py`: Hugging Face veri setlerini (ses olmadan) indirir.
- `prepare_dataset.py`: Temizleme, yakın-kopya sızıntı kontrolü ve bölme.
- `train_model.py`: BERTurk fine-tuning.
- `evaluate_model.py`: Bağımsız test seti ve kontrol cümlesi değerlendirmesi.
- `legacy_lstm_model.py`: Önceki 2 sınıflı LSTM modelinin yedeği.
