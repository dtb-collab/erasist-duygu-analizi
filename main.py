"""
ERAsist Ana Uygulama Girişi ve Duygu Sınıflandırma Entegrasyonu

Bu dosya ERAsist uygulaması için metin veya ses tanıma (ASR) transkriptlerini
bağımsız `emotion_classifier` modülü üzerinden analiz eder.

Doğrudan Python API kullanımı:
    from main import analyze_emotion, process_transcript
    sonuc = analyze_emotion("Bugün çok mutluyum")
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from emotion_classifier import analyze_emotion, get_classifier


def process_transcript(transcript: str) -> dict[str, Any]:
    """
    Ses tanıma (ASR) sisteminden veya kullanıcı arayüzünden gelen metni
    BERTurk tabanlı duygu sınıflandırıcıya gönderir.
    """
    result = analyze_emotion(transcript)
    return {
        "predicted_emotion": result["predicted_emotion"],
        "confidence": result["confidence"],
        "all_scores": result["all_scores"],
        "is_low_confidence": result["is_low_confidence"],
        "warning": result["warning"],
        "chunks_processed": result["chunks_processed"],
    }


def format_prediction(result: dict[str, Any]) -> str:
    top3 = ", ".join(
        f"{duygu}: {skor:.1%}" for duygu, skor in list(result["all_scores"].items())[:3]
    )
    lines = [
        f"Tahmin Edilen Duygu : {result['predicted_emotion']} (Güven: {result['confidence']:.2%})",
        f"En Yüksek 3 Skor     : {top3}",
    ]
    if result.get("is_low_confidence") and result.get("warning"):
        lines.append(f"Uyarı                : {result['warning']}")
    return "\n".join(lines)


def interactive_loop() -> None:
    clf = get_classifier()
    print(f"ERAsist Türkçe Duygu Analizi Hazır | Cihaz: {clf.device}")
    print(f"Desteklenen sınıflar ({len(clf.labels)}): {', '.join(clf.labels)}")
    print("Çıkmak için 'q' yazın.\n")

    while True:
        try:
            text = input("Duygu analizi için cümle veya transkript yaz (çıkmak için 'q'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nÇıkılıyor...")
            break
        if text.lower() == "q":
            break
        if not text:
            print("Uyarı: Boş metin girildi.\n")
            continue
        res = process_transcript(text)
        print(format_prediction(res))
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="ERAsist Türkçe Duygu Sınıflandırma")
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Etkileşimli mod yerine tek bir metin veya transkripti analiz et.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Çıktıyı JSON biçiminde yazdır.",
    )
    args = parser.parse_args()

    if args.text is not None:
        res = process_transcript(args.text)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(format_prediction(res))
        return

    interactive_loop()


if __name__ == "__main__":
    main()
