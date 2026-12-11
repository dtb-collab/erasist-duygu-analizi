import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Önceki 2 sınıflı (OLUMLU/OLUMSUZ) LSTM modelinin yedek kopyasıdır.
# Yeni 9 sınıflı BERTurk duygu sınıflandırma sistemi main.py ve emotion_classifier.py içindedir.

# 1. Cihaz Seçimi
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Eğitim cihazı: {device}")

# 2. CSV Dosyasından Veriyi Okuma
df = pd.read_csv("veri_seti.csv")
df = df.dropna()

# 3. Kelime Dağarcığı (Vocabulary) Oluşturma
kelime_sozlugu = {"<PAD>": 0, "<UNK>": 1}
for cumle in df["text"]:
    for kelime in str(cumle).lower().split():
        if kelime not in kelime_sozlugu:
            kelime_sozlugu[kelime] = len(kelime_sozlugu)

def cumleyi_sayiya_cevir(cumle, max_uzunluk=25):
    sayilar = [kelime_sozlugu.get(k, 1) for k in str(cumle).lower().split()]
    if len(sayilar) < max_uzunluk:
        sayilar += [0] * (max_uzunluk - len(sayilar))
    else:
        sayilar = sayilar[:max_uzunluk]
    return torch.tensor(sayilar, dtype=torch.long)

# 4. PyTorch Dataset Sınıfı
class DuyguVeriSeti(Dataset):
    def __init__(self, dataframe):
        self.X = [cumleyi_sayiya_cevir(c) for c in dataframe["text"]]
        self.y = torch.tensor(dataframe["label"].values, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

veri_seti = DuyguVeriSeti(df)
veri_yukleyici = DataLoader(veri_seti, batch_size=32, shuffle=True)

# 5. Sinir Ağı Mimarisi
class DuyguSinirAgi(nn.Module):
    def __init__(self, sozluk_boyutu, gomme_boyutu=64, gizli_katman=128, sinif_sayisi=2):
        super().__init__()
        self.embedding = nn.Embedding(sozluk_boyutu, gomme_boyutu, padding_idx=0)
        self.lstm = nn.LSTM(gomme_boyutu, gizli_katman, batch_first=True)
        self.fc = nn.Linear(gizli_katman, sinif_sayisi)

    def forward(self, x):
        x = self.embedding(x)
        _, (gizli_durum, _) = self.lstm(x)
        return self.fc(gizli_durum[-1])

model = DuyguSinirAgi(len(kelime_sozlugu)).to(device)
kriter = nn.CrossEntropyLoss()
optimize_edici = optim.Adam(model.parameters(), lr=0.003)

# 6. Eğitim Döngüsü
print("Eğitim başlıyor...")
for epoch in range(25):
    toplam_kayip = 0
    for X_batch, y_batch in veri_yukleyici:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimize_edici.zero_grad()
        tahminler = model(X_batch)
        kayip = kriter(tahminler, y_batch)
        kayip.backward()
        optimize_edici.step()
        toplam_kayip += kayip.item()
    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1}/25 - Ortalama Kayıp: {toplam_kayip/len(veri_yukleyici):.4f}")

# 7. Modeli ve Sözlüğü Kaydetme (.pth)
torch.save({
    "model_durumu": model.state_dict(),
    "kelime_sozlugu": kelime_sozlugu
}, "duygu_modeli.pth")
print("\nModel 'duygu_modeli.pth' olarak kaydedildi!\n")

# 8. Hızlı Test
model.eval()
while True:
    test_cumlesi = input("Duygu analizi için cümle yaz (çıkmak için 'q'): ")
    if test_cumlesi.lower() == 'q':
        break
    girdi = cumleyi_sayiya_cevir(test_cumlesi).unsqueeze(0).to(device)
    with torch.no_grad():
        sonuc = model(girdi)
        tahmin = torch.argmax(sonuc, dim=1).item()
    print("Tahmin:", "OLUMLU (+)\n" if tahmin == 1 else "OLUMSUZ (-)\n")
