"""
ERAsist Türkçe Duygu Sınıflandırma Modeli Bağımsız Test ve Değerlendirme Betiği

Eğitilmiş modeli models/erasist-emotion-berturk/ klasöründen yükler,
eğitimde hiç kullanılmamış bağımsız test seti (data/processed/test.parquet)
ve kontrol cümleleri üzerinde ayrıntılı metrikleri hesaplar ve results/ klasörüne kaydeder.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from emotion_classifier import DEFAULT_MODEL_DIR, TurkishEmotionClassifier

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"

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


def save_confusion_matrix_plot(cm: np.ndarray, labels: list[str], out_path: Path) -> None:
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title("ERAsist Türkçe Duygu Sınıflandırma - Test Karışıklık Matrisi")
    plt.xlabel("Tahmin Edilen Duygu")
    plt.ylabel("Gerçek Duygu")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    test_path = PROCESSED_DIR / "test.parquet"
    if not test_path.exists():
        raise FileNotFoundError(f"Test verisi bulunamadı: {test_path}")

    clf = TurkishEmotionClassifier(model_dir=DEFAULT_MODEL_DIR)
    labels = clf.labels
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}

    test_df = pd.read_parquet(test_path)
    print(f"Bağımsız test seti yüklendi: {len(test_df):,} kayıt | Cihaz: {clf.device}")

    preds_out = clf.analyze_batch(test_df["text"].tolist(), batch_size=64)
    y_true = test_df["label"].map(label2id).values
    y_pred = np.array([label2id[r["predicted_emotion"]] for r in preds_out], dtype=int)
    confs = np.array([r["confidence"] for r in preds_out], dtype=float)
    low_conf_count = int(sum(1 for r in preds_out if r["is_low_confidence"]))

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    cls_report_dict = classification_report(
        y_true,
        y_pred,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    cls_report_text = classification_report(
        y_true,
        y_pred,
        target_names=labels,
        digits=4,
        zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    cm_path = RESULTS_DIR / "confusion_matrix.png"
    save_confusion_matrix_plot(cm, labels, cm_path)

    # Kaynak bazında şeffaflık analizi
    source_breakdown = {}
    for src, grp in test_df.groupby("source"):
        idx = grp.index.values
        src_true = y_true[idx]
        src_pred = y_pred[idx]
        present_labels = sorted(set(src_true.tolist()))
        source_breakdown[src] = {
            "count": int(len(idx)),
            "accuracy": round(float(accuracy_score(src_true, src_pred)), 4),
            "macro_f1_present_classes": round(
                float(f1_score(src_true, src_pred, labels=present_labels, average="macro", zero_division=0)),
                4,
            ),
        }

    # 8 Kontrol cümlesi + uzun metin + nötr testi
    probe_results = []
    for text in CONTROL_PROBES:
        res = clf.analyze(text)
        probe_results.append(res)

    long_text = (
        "Sabah uyandığımda güneşli havayı görünce gerçekten çok mutlu oldum, içim umutla doldu. "
        * 35
    ).strip()
    long_res = clf.analyze(long_text)
    neutral_res = clf.analyze("Toplantı yarın saat 14:00'te üçüncü katta yapılacak.")

    results_payload = {
        "test_samples": int(len(test_df)),
        "overall_metrics": {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "macro_precision": round(macro_prec, 4),
            "macro_recall": round(macro_rec, 4),
            "mean_confidence": round(float(confs.mean()), 4),
            "low_confidence_predictions": low_conf_count,
            "low_confidence_ratio": round(low_conf_count / len(test_df), 4),
        },
        "per_class_metrics": {
            lbl: {
                "precision": round(float(cls_report_dict[lbl]["precision"]), 4),
                "recall": round(float(cls_report_dict[lbl]["recall"]), 4),
                "f1_score": round(float(cls_report_dict[lbl]["f1-score"]), 4),
                "support": int(cls_report_dict[lbl]["support"]),
            }
            for lbl in labels
        },
        "confusion_matrix": {
            "labels": labels,
            "matrix": cm.tolist(),
        },
        "source_breakdown": source_breakdown,
        "control_probes": probe_results,
        "extra_checks": {
            "long_text_check": {
                "char_length": len(long_text),
                "chunks_processed": long_res["chunks_processed"],
                "predicted_emotion": long_res["predicted_emotion"],
                "confidence": long_res["confidence"],
            },
            "neutral_check": neutral_res,
        },
    }

    (RESULTS_DIR / "test_results.json").write_text(
        json.dumps(results_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report_lines = [
        "=== ERAsist BAĞIMSIZ TEST SONUÇLARI ===",
        f"Test örnek sayısı : {len(test_df):,}",
        f"Accuracy          : {acc:.4f}",
        f"Macro-F1          : {macro_f1:.4f}",
        f"Weighted-F1       : {weighted_f1:.4f}",
        f"Macro Precision   : {macro_prec:.4f}",
        f"Macro Recall      : {macro_rec:.4f}",
        f"Düşük güven oranı : {low_conf_count}/{len(test_df)} ({low_conf_count/len(test_df):.2%})",
        "",
        "=== SINIF BAZINDA METRİKLER ===",
        cls_report_text,
        "=== KARIŞIKLIK MATRİSİ (Satır=Gerçek, Sütun=Tahmin) ===",
        pd.DataFrame(cm, index=labels, columns=labels).to_string(),
        "",
        "=== KAYNAK BAZINDA TEST KIRILIMI ===",
        json.dumps(source_breakdown, ensure_ascii=False, indent=2),
        "",
        "=== KONTROL CÜMLELERİ TESTİ (Eğitim verisinde YOK) ===",
    ]
    for r in probe_results:
        top3 = ", ".join(f"{k}:{v:.2%}" for k, v in list(r["all_scores"].items())[:3])
        report_lines.append(
            f"- \"{r['text']}\" -> {r['predicted_emotion']} (güven={r['confidence']:.2%}, "
            f"düşük_güven={r['is_low_confidence']}) | İlk 3: [{top3}]"
        )
    report_lines.extend(
        [
            "",
            "=== EK KONTROLLER ===",
            f"- Uzun metin testi ({len(long_text)} karakter, {long_res['chunks_processed']} parça): "
            f"{long_res['predicted_emotion']} ({long_res['confidence']:.2%})",
            f"- Nötr cümle testi (\"{neutral_res['text']}\"): "
            f"{neutral_res['predicted_emotion']} ({neutral_res['confidence']:.2%})",
        ]
    )

    report_str = "\n".join(report_lines)
    (RESULTS_DIR / "test_report.txt").write_text(report_str, encoding="utf-8")
    print(report_str)
    print(f"\nSonuçlar kaydedildi -> {RESULTS_DIR / 'test_results.json'}, {cm_path}")


if __name__ == "__main__":
    main()
