"""
ERAsist Türkçe Duygu Veri Seti Ön İşleme ve Bölme Betiği

Bu betik indirilen ham veri setlerini temizler, etiketleri standartlaştırır,
yinelenen ve çok benzer cümlelerin eğitim/doğrulama/test setleri arasına
sızmasını önleyerek veri setini ayırır ve ayrıntılı istatistik raporu üretir.
"""

from __future__ import annotations

import html
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.class_weight import compute_class_weight

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"

ATASOGLU_PATH = RAW_DIR / "atasoglu_text_only.parquet"
NIHALENC_PATH = RAW_DIR / "nihalenc_8class.parquet"

# Standart 9 duygu sınıfı (8 temel hedef duygu + veri setince desteklenen Nötr)
LABELS = [
    "Mutluluk",
    "Üzüntü",
    "Öfke",
    "Korku",
    "Tiksinme",
    "Şaşkınlık",
    "Minnet",
    "Pişmanlık",
    "Nötr",
]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}

ATASOGLU_MAP = {
    "happy": "Mutluluk",
    "sad": "Üzüntü",
    "angry": "Öfke",
    "fearful": "Korku",
    "disgusted": "Tiksinme",
    "surprised": "Şaşkınlık",
    "neutral": "Nötr",
    # "calm" hedef 8 duygu + Nötr şemasında yer almadığı için dışlanır (yapay eşleştirme yapılmaz).
}

NIHALENC_COLS = [
    "mutluluk",
    "uzuntu",
    "ofke",
    "korku",
    "igrenme",
    "saskinlik",
    "minnet",
    "pismanlik",
]
NIHALENC_MAP = {
    "mutluluk": "Mutluluk",
    "uzuntu": "Üzüntü",
    "ofke": "Öfke",
    "korku": "Korku",
    "igrenme": "Tiksinme",
    "saskinlik": "Şaşkınlık",
    "minnet": "Minnet",
    "pismanlik": "Pişmanlık",
}

# Eğitim ve test setlerine asla karıştırılmayacak kontrol cümleleri
CONTROL_PROBES = [
    "Bugün kendimi çok mutlu hissediyorum.",
    "Her şey üst üste geliyor, çok üzgünüm.",
    "Bu yapılanlar beni gerçekten sinirlendiriyor.",
    "Yarın sınava gireceğim için korkuyorum.",
    "Yanımda olduğun için sana minnettarım.",
    "Bunu yaptığım için çok pişmanım.",
    "Bu haberi hiç beklemiyordum.",
    "Bu durumdan gerçekten tiksiniyorum.",
]

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff]")
MULTI_SPACE_RE = re.compile(r"\s+")
HAS_ALPHA_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü]")
NON_WORD_TR_RE = re.compile(r"[^\w\sçğıöşü]")


def clean_text(text: Any) -> str:
    """Türkçe karakterleri koruyarak metni temizler."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = html.unescape(str(text))
    s = CONTROL_CHARS_RE.sub("", s)
    s = MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def normalize_for_dedup(text: str) -> str:
    """Türkçe büyük/küçük harf kurallarına uygun normalizasyon (yakın/tam kopya tespiti için)."""
    s = text.replace("İ", "i").replace("I", "ı").lower()
    s = NON_WORD_TR_RE.sub(" ", s)
    s = MULTI_SPACE_RE.sub(" ", s).strip()
    return s


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def assign_near_duplicate_groups(
    norm_texts: list[str],
    similarity_threshold: float = 0.85,
    chunk_size: int = 2000,
) -> np.ndarray:
    """
    Kelime 1-2 gram TF-IDF kosinüs benzerliği >= similarity_threshold olan
    cümleleri aynı grup kimliğinde birleştirir (bölünme sızıntısını önlemek için).
    """
    n = len(norm_texts)
    if n == 0:
        return np.array([], dtype=np.int64)

    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.05,
        max_features=120_000,
        dtype=np.float32,
        sublinear_tf=True,
    )
    tfidf = vectorizer.fit_transform(norm_texts)
    uf = UnionFind(n)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim = (tfidf[start:end] @ tfidf.T).tocoo()
        rows = sim.row + start
        cols = sim.col
        vals = sim.data
        mask = (vals >= similarity_threshold) & (cols > rows)
        for r, c in zip(rows[mask], cols[mask]):
            uf.union(int(r), int(c))

    roots = np.array([uf.find(i) for i in range(n)], dtype=np.int64)
    return roots


def load_and_standardize() -> tuple[pd.DataFrame, dict[str, Any]]:
    if not ATASOGLU_PATH.exists() or not NIHALENC_PATH.exists():
        raise FileNotFoundError(
            "Ham veri setleri bulunamadı. Önce `python download_dataset.py` çalıştırın."
        )

    stats: dict[str, Any] = {}

    # 1. atasoglu/turkish-emotional-speech-100h
    df_a = pd.read_parquet(ATASOGLU_PATH)
    stats["atasoglu_raw_rows"] = int(len(df_a))
    stats["atasoglu_excluded_calm_rows"] = int((df_a["emotion"] == "calm").sum())

    df_a = df_a[df_a["emotion"].isin(ATASOGLU_MAP.keys())].copy()
    df_a["label"] = df_a["emotion"].map(ATASOGLU_MAP)
    df_a["text_clean"] = df_a["text"].map(clean_text)
    df_a["source"] = "atasoglu/turkish-emotional-speech-100h"
    df_a["is_synthetic"] = True
    df_a = df_a[["text_clean", "label", "source", "is_synthetic"]]

    # 2. nihalenc/turkish-8class-emotion-dataset
    df_n = pd.read_parquet(NIHALENC_PATH)
    stats["nihalenc_raw_rows"] = int(len(df_n))

    onehot_sum = df_n[NIHALENC_COLS].sum(axis=1)
    invalid_onehot = int((onehot_sum != 1).sum())
    stats["nihalenc_invalid_onehot_rows"] = invalid_onehot
    if invalid_onehot > 0:
        df_n = df_n[onehot_sum == 1].copy()

    raw_n_label = df_n[NIHALENC_COLS].idxmax(axis=1)
    df_n["label"] = raw_n_label.map(NIHALENC_MAP)
    df_n["text_clean"] = df_n["text"].map(clean_text)
    df_n["source"] = "nihalenc/turkish-8class-emotion-dataset"
    df_n["is_synthetic"] = False
    df_n = df_n[["text_clean", "label", "source", "is_synthetic"]]

    df = pd.concat([df_a, df_n], ignore_index=True)
    stats["combined_after_label_filter"] = int(len(df))
    return df, stats


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Ham veri setleri yükleniyor ve etiketler doğrulanıyor...")
    df, stats = load_and_standardize()

    # Boş ve geçersiz metin temizliği
    valid_mask = (
        df["text_clean"].str.len().ge(3)
        & df["text_clean"].map(lambda s: bool(HAS_ALPHA_RE.search(s)))
        & df["label"].isin(LABEL2ID.keys())
    )
    stats["dropped_invalid_or_empty_texts"] = int((~valid_mask).sum())
    df = df[valid_mask].copy().reset_index(drop=True)

    # Normalizasyon ve kontrol cümlesi sızıntı kontrolü
    df["norm_text"] = df["text_clean"].map(normalize_for_dedup)
    probe_norms = {normalize_for_dedup(p) for p in CONTROL_PROBES}
    probe_mask = df["norm_text"].isin(probe_norms)
    stats["dropped_control_probe_matches"] = int(probe_mask.sum())
    if probe_mask.any():
        df = df[~probe_mask].copy().reset_index(drop=True)

    # Yinelenen ve etiket çelişkili cümlelerin temizlenmesi
    before_dedup = len(df)
    label_nunique = df.groupby("norm_text")["label"].transform("nunique")
    conflicting = int((label_nunique > 1).sum())
    stats["dropped_conflicting_label_duplicates"] = conflicting
    df = df[label_nunique == 1].copy()

    df = df.drop_duplicates(subset=["norm_text"], keep="first").reset_index(drop=True)
    stats["dropped_exact_duplicates"] = int(before_dedup - conflicting - len(df))
    stats["total_clean_unique_rows"] = int(len(df))

    # Yakın benzer cümlelerin kümelendirilmesi (eğitim/test sızıntısını önleme)
    print(f"Yakın benzer cümle grupları hesaplanıyor ({len(df)} benzersiz metin)...")
    group_ids = assign_near_duplicate_groups(
        df["norm_text"].tolist(),
        similarity_threshold=0.85,
    )
    df["group_id"] = group_ids
    unique_groups = int(df["group_id"].nunique())
    stats["near_duplicate_clusters"] = unique_groups
    stats["clustered_near_duplicates_count"] = int(len(df) - unique_groups)

    df["label_id"] = df["label"].map(LABEL2ID).astype(int)
    df = df.rename(columns={"text_clean": "text"})

    # Hızlı, deterministik Stratified Group bölünmesi: %80 eğitim / %10 doğrulama / %10 test
    print("Grup tabanlı tabakalı %80 eğitim / %10 doğrulama / %10 test bölünmesi yapılıyor...")
    rng = np.random.default_rng(42)
    # Her grup için en sık etiket ve grup boyutu
    group_stats = (
        df.groupby("group_id", sort=False)
        .agg(
            size=("label_id", "size"),
            dominant_label=("label_id", lambda x: int(x.mode().iloc[0])),
        )
        .reset_index()
    )
    # Grupları karıştır
    perm = rng.permutation(len(group_stats))
    group_stats = group_stats.iloc[perm].reset_index(drop=True)

    # Her sınıf için grupları 80/10/10 oranında ata
    group_to_split: dict[int, int] = {}  # 0: train, 1: val, 2: test
    for label_id in range(len(LABELS)):
        sub = group_stats[group_stats["dominant_label"] == label_id]
        total_n = int(sub["size"].sum())
        val_target = max(1, int(round(total_n * 0.10)))
        test_target = max(1, int(round(total_n * 0.10)))
        val_acc = 0
        test_acc = 0
        for gid, sz in zip(sub["group_id"], sub["size"]):
            if val_acc < val_target:
                group_to_split[int(gid)] = 1
                val_acc += int(sz)
            elif test_acc < test_target:
                group_to_split[int(gid)] = 2
                test_acc += int(sz)
            else:
                group_to_split[int(gid)] = 0

    split_ids = df["group_id"].map(group_to_split).values
    train_df = df[split_ids == 0].reset_index(drop=True)
    val_df = df[split_ids == 1].reset_index(drop=True)
    test_df = df[split_ids == 2].reset_index(drop=True)

    # Sızıntı doğrulaması
    train_groups = set(train_df["group_id"])
    val_groups = set(val_df["group_id"])
    test_groups = set(test_df["group_id"])
    assert len(train_groups & val_groups) == 0, "Train/Val grup sızıntısı tespit edildi!"
    assert len(train_groups & test_groups) == 0, "Train/Test grup sızıntısı tespit edildi!"
    assert len(val_groups & test_groups) == 0, "Val/Test grup sızıntısı tespit edildi!"

    # Sınıf dengesizliği için sınıf ağırlıkları (yalnızca train setinden hesaplanır)
    y_train = train_df["label_id"].values
    balanced_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(LABELS)),
        y=y_train,
    )
    # Aşırı gradyan salınımlarını önlemek için 0.75 üs yumuşatması
    smoothed_weights = np.power(balanced_weights, 0.75)
    smoothed_weights = smoothed_weights / smoothed_weights.mean()

    class_dist_total = df["label"].value_counts().reindex(LABELS, fill_value=0).to_dict()
    class_dist_train = train_df["label"].value_counts().reindex(LABELS, fill_value=0).to_dict()
    class_dist_val = val_df["label"].value_counts().reindex(LABELS, fill_value=0).to_dict()
    class_dist_test = test_df["label"].value_counts().reindex(LABELS, fill_value=0).to_dict()
    source_dist = df.groupby(["source", "label"]).size().unstack(fill_value=0).to_dict()

    cols_to_save = ["text", "label", "label_id", "source", "is_synthetic", "group_id"]
    train_df[cols_to_save].to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    val_df[cols_to_save].to_parquet(PROCESSED_DIR / "val.parquet", index=False)
    test_df[cols_to_save].to_parquet(PROCESSED_DIR / "test.parquet", index=False)

    label_config = {
        "labels": LABELS,
        "label2id": LABEL2ID,
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
        "class_weights_balanced": [float(w) for w in balanced_weights],
        "class_weights_smoothed": [float(w) for w in smoothed_weights],
    }
    (PROCESSED_DIR / "label_config.json").write_text(
        json.dumps(label_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = {
        "pipeline_stats": stats,
        "splits": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "class_distribution": {
            "total": {k: int(v) for k, v in class_dist_total.items()},
            "train": {k: int(v) for k, v in class_dist_train.items()},
            "val": {k: int(v) for k, v in class_dist_val.items()},
            "test": {k: int(v) for k, v in class_dist_test.items()},
        },
        "source_by_label": {
            lbl: {src: int(cnt) for src, cnt in src_map.items()}
            for lbl, src_map in source_dist.items()
        },
        "class_weights_smoothed": {
            LABELS[i]: round(float(smoothed_weights[i]), 4) for i in range(len(LABELS))
        },
        "leakage_checks": {
            "train_val_group_overlap": 0,
            "train_test_group_overlap": 0,
            "val_test_group_overlap": 0,
            "control_probes_overlap": 0,
        },
    }
    (RESULTS_DIR / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== VERİ SETİ ÖN İŞLEME RAPORU ===")
    print(f"atasoglu ham kayıt: {stats['atasoglu_raw_rows']:,} (hariç tutulan 'calm': {stats['atasoglu_excluded_calm_rows']:,})")
    print(f"nihalenc ham kayıt: {stats['nihalenc_raw_rows']:,}")
    print(f"Temiz + benzersiz toplam kayıt: {stats['total_clean_unique_rows']:,}")
    print(f"Bölünme -> Eğitim: {len(train_df):,} | Doğrulama: {len(val_df):,} | Test: {len(test_df):,}")
    print("\nSınıf Dağılımı (Toplam / Eğitim / Doğrulama / Test) & Loss Ağırlığı:")
    for i, lbl in enumerate(LABELS):
        print(
            f"  {lbl:10s}: {class_dist_total[lbl]:6,} "
            f"(train={class_dist_train[lbl]:5,}, val={class_dist_val[lbl]:4,}, test={class_dist_test[lbl]:4,}) "
            f"| weight={smoothed_weights[i]:.3f}"
        )
    print(f"\nRapor kaydedildi -> {RESULTS_DIR / 'dataset_report.json'}")


if __name__ == "__main__":
    main()
