"""
ERAsist Türkçe Duygu Sınıflandırma Modülü

Eğitilmiş BERTurk (dbmdz/bert-base-turkish-cased) modelini yükleyerek
Türkçe metinler ve ses tanıma transkriptleri için duygu analizi yapar.

Kullanım:
    from emotion_classifier import analyze_emotion
    sonuc = analyze_emotion("Bugün çok mutluyum")
    # -> {"predicted_emotion": "Mutluluk", "confidence": ..., "all_scores": {...}, ...}
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = PROJECT_DIR / "models" / "erasist-emotion-berturk"
MULTI_SPACE_RE = re.compile(r"\s+")

_CLASSIFIER_LOCK = threading.Lock()
_DEFAULT_CLASSIFIER: TurkishEmotionClassifier | None = None
# Duyguları anlamakta zorlanan kullanıcılar için her duygunun sosyal anlamını,
# önerilen tepkiyi ve arayüz ton seviyesini eşleştiren rehber sözlüğü.
SOCIAL_GUIDANCE_MAP: dict[str, dict[str, str]] = {
    "mutluluk": {
        "meaning": "Karşı taraf memnun, neşeli veya olumlu bir ruh halinde.",
        "suggested_response": "Enerjisine eşlik edebilir, 'Harika, senin adına sevindim' gibi olumlu bir yanıt verebilirsin.",
        "tone_level": "positive",
    },
    "sevinç": {
        "meaning": "Karşı taraf heyecanlı ve mutlu bir gelişme paylaşıyor.",
        "suggested_response": "Tebrik edebilir veya konuyu devam ettirecek açık uçlu bir soru sorabilirsin.",
        "tone_level": "positive",
    },
    "üzüntü": {
        "meaning": "Karşı taraf kırılmış, hayal kırıklığına uğramış veya morali bozuk.",
        "suggested_response": "Hemen çözüm önermek yerine 'Seni anlıyorum, zor bir durum' diyerek empati kurman daha iyi olur.",
        "tone_level": "support_needed",
    },
    "öfke": {
        "meaning": "Karşı taraf gergin, sinirli veya sabrı taşmış durumda.",
        "suggested_response": "Savunmaya geçmeden sakin kal, kısa ve net konuş. Tartışmayı uzatmamak en güvenlisidir.",
        "tone_level": "high_alert",
    },
    "kızgınlık": {
        "meaning": "Karşı taraf bir durumdan rahatsız ve tepkili.",
        "suggested_response": "Ses tonunu veya mesaj dilini yumuşat, 'Ne demek istediğini anladım' diyerek tansiyonu düşür.",
        "tone_level": "high_alert",
    },
    "korku": {
        "meaning": "Karşı taraf endişeli, tedirgin veya güvende hissetmiyor.",
        "suggested_response": "Güven verici ve sakinleştirici bir dil kullan; belirsizlikleri netleştir.",
        "tone_level": "support_needed",
    },
    "kaygı": {
        "meaning": "Karşı taraf stresli ve olası olumsuz sonuçlardan endişe duyuyor.",
        "suggested_response": "Adım adım ve net bilgi vererek rahatlamasına yardımcı olabilirsin.",
        "tone_level": "support_needed",
    },
    "şaşkınlık": {
        "meaning": "Karşı taraf beklemediği bir bilgiyle karşılaştı, durumu anlamaya çalışıyor.",
        "suggested_response": "Kısa bir açıklama ekleyerek konuyu netleştirmen faydalı olur.",
        "tone_level": "neutral",
    },
    "iğrenme": {
        "meaning": "Karşı taraf durumdan veya konudan ciddi şekilde hoşnutsuz.",
        "suggested_response": "Konuyu değiştirmek veya daha fazla üstelememek en doğru yaklaşım olur.",
        "tone_level": "caution",
    },
    "nötr": {
        "meaning": "Cümlede belirgin bir duygu yükü yok; normal bilgi alışverişi yapılıyor.",
        "suggested_response": "Doğrudan, sade ve konu odaklı cevap verebilirsin.",
        "tone_level": "neutral",
    },
}

DEFAULT_GUIDANCE: dict[str, str] = {
    "meaning": "Karşı taraf belirli bir duygusal tepki veriyor.",
    "suggested_response": "Sakin ve net bir dille karşılık verebilir, emin değilsen sorarak netleştirebilirsin.",
    "tone_level": "neutral",
}

class TurkishEmotionClassifier:
    """Eğitilmiş BERTurk modelini kullanarak Türkçe duygu sınıflandırması yapar."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        low_confidence_threshold: float | None = None,
        device: str | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Eğitilmiş model klasörü bulunamadı: {self.model_dir}. "
                "Önce `python train_model.py` çalıştırarak modeli eğitin."
            )

        config_file = self.model_dir / "emotion_config.json"
        if config_file.exists():
            meta = json.loads(config_file.read_text(encoding="utf-8"))
        else:
            meta = {}

        self.low_confidence_threshold = (
            float(low_confidence_threshold)
            if low_confidence_threshold is not None
            else float(meta.get("low_confidence_threshold", 0.55))
        )

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
        self.model.to(self.device)
        self.model.eval()

        # Model etiketleri ile tokenizer/config tutarlılığını doğrula
        raw_id2label = self.model.config.id2label
        self.id2label: dict[int, str] = {int(k): str(v) for k, v in raw_id2label.items()}
        self.labels: list[str] = [self.id2label[i] for i in range(self.model.config.num_labels)]

        if "labels" in meta and list(meta["labels"]) != self.labels:
            raise ValueError(
                f"Model etiketleri emotion_config.json ile uyuşmuyor: "
                f"{self.labels} != {meta['labels']}"
            )

        self.model_max_length = min(
            int(getattr(self.model.config, "max_position_embeddings", 512)),
            int(getattr(self.tokenizer, "model_max_length", 512)),
        )
        if self.model_max_length > 512:
            self.model_max_length = 512

    @staticmethod
    def _clean_input(text: Any) -> str:
        if text is None:
            return ""
        return MULTI_SPACE_RE.sub(" ", str(text)).strip()
# Mevcut JSON yapısını bozmadan ikincil duygu farkını (ironi/karmaşıklık ihtimali)
# hesaplar ve tespit edilen duyguya uygun sosyal iletişim önerisini sonuca ekler.
    @staticmethod
    def _get_social_guidance(
        emotion: str,
        is_low_conf: bool,
        is_mixed: bool,
        secondary_emotion: str | None,
    ) -> dict[str, str]:
        base = SOCIAL_GUIDANCE_MAP.get(emotion.strip().lower(), DEFAULT_GUIDANCE).copy()

        if is_mixed and secondary_emotion:
            base["meaning"] += (
                f" Ancak cümlede '{secondary_emotion}' tonu da hissediliyor (alaycı veya karmaşık olabilir)."
            )
            base["suggested_response"] = (
                "Cümle birden fazla anlama çekilebilir. Yanlış anlamamak için "
                "'Tam olarak ne hissettiğini biraz daha açar mısın?' diye sorabilirsin."
            )
            base["tone_level"] = "ambiguous"
        elif is_low_conf:
            base["suggested_response"] += " (Not: Ton tam net değil, emin değilsen sorarak netleştir.)"

        return base

    def _build_result_dict(
        self,
        text: str,
        probs_list: list[float],
        chunks_used: int,
    ) -> dict[str, Any]:
        sorted_indices = sorted(
            range(len(probs_list)),
            key=lambda idx: probs_list[idx],
            reverse=True,
        )
        best_idx = sorted_indices[0]
        predicted_emotion = self.id2label[best_idx]
        confidence = round(float(probs_list[best_idx]), 4)
        is_low_conf = confidence < self.low_confidence_threshold

        secondary_emotion: str | None = None
        secondary_confidence = 0.0
        is_mixed_emotion = False

        if len(sorted_indices) > 1:
            sec_idx = sorted_indices[1]
            secondary_emotion = self.id2label[sec_idx]
            secondary_confidence = round(float(probs_list[sec_idx]), 4)
            if (confidence - secondary_confidence) < 0.15 and secondary_confidence >= 0.25:
                is_mixed_emotion = True

        all_scores = {
            self.id2label[i]: round(float(probs_list[i]), 4)
            for i in sorted_indices
        }

        warning_msg: str | None = None
        if is_mixed_emotion and secondary_emotion:
            warning_msg = (
                f"Karışık veya alaycı ton ihtimali: '{predicted_emotion}' ({confidence:.0%}) "
                f"ile '{secondary_emotion}' ({secondary_confidence:.0%}) birbirine çok yakın."
            )
        elif is_low_conf:
            warning_msg = (
                f"Düşük güven skoru ({confidence:.2%} < {self.low_confidence_threshold:.0%}): "
                "cümle birden fazla duygu barındırıyor veya belirsiz olabilir."
            )

        social_guidance = self._get_social_guidance(
            emotion=predicted_emotion,
            is_low_conf=is_low_conf,
            is_mixed=is_mixed_emotion,
            secondary_emotion=secondary_emotion,
        )

        return {
            "text": text,
            "predicted_emotion": predicted_emotion,
            "confidence": confidence,
            "is_low_confidence": is_low_conf,
            "low_confidence_threshold": self.low_confidence_threshold,
            "warning": warning_msg,
            "all_scores": all_scores,
            "chunks_processed": chunks_used,
            "secondary_emotion": secondary_emotion,
            "secondary_confidence": secondary_confidence,
            "is_mixed_emotion": is_mixed_emotion,
            "social_guidance": social_guidance,
        }
###
    def _predict_single_probs(self, text: str) -> tuple[torch.Tensor, int]:
        """
        Kısa veya uzun metni (512 token sınırını aşan durumlarda kayan pencere ile)
        işleyerek sınıf olasılık dağılımını ve işlenen parça sayısını döndürür.
        """
        # Kayan pencere parçalama için tam token listesini uyarı üretmeden al
        orig_max_len = self.tokenizer.model_max_length
        try:
            self.tokenizer.model_max_length = 1_000_000
            token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        finally:
            self.tokenizer.model_max_length = orig_max_len
        max_content_tokens = self.model_max_length - 2  # [CLS] ve [SEP] için yer

        if len(token_ids) <= max_content_tokens:
            encoded = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.model_max_length,
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.inference_mode():
                logits = self.model(**encoded).logits
                probs = F.softmax(logits, dim=-1).squeeze(0).detach().cpu()
            return probs, 1

        # Uzun metinler için örtüşen kayan pencere (sliding window)
        chunk_size = min(448, max_content_tokens)
        stride = 64
        step = max(1, chunk_size - stride)

        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        chunks: list[list[int]] = []
        weights: list[float] = []
        for start in range(0, len(token_ids), step):
            window = token_ids[start : start + chunk_size]
            if not window:
                break
            seq = [cls_id] + window + [sep_id]
            chunks.append(seq)
            weights.append(float(len(window)))
            if start + chunk_size >= len(token_ids):
                break

        max_seq_len = max(len(c) for c in chunks)
        input_ids_batch = []
        attention_mask_batch = []
        for c in chunks:
            pad_len = max_seq_len - len(c)
            input_ids_batch.append(c + [pad_id] * pad_len)
            attention_mask_batch.append([1] * len(c) + [0] * pad_len)

        chunk_probs_list: list[torch.Tensor] = []
        sub_batch_size = 16
        with torch.inference_mode():
            for i in range(0, len(chunks), sub_batch_size):
                inp = torch.tensor(input_ids_batch[i : i + sub_batch_size], dtype=torch.long, device=self.device)
                att = torch.tensor(attention_mask_batch[i : i + sub_batch_size], dtype=torch.long, device=self.device)
                logits = self.model(input_ids=inp, attention_mask=att).logits
                chunk_probs_list.append(F.softmax(logits, dim=-1).detach().cpu())

        chunk_probs = torch.cat(chunk_probs_list, dim=0)
        w_tensor = torch.tensor(weights, dtype=chunk_probs.dtype).unsqueeze(1)
        weighted_probs = (chunk_probs * w_tensor).sum(dim=0) / w_tensor.sum()
        return weighted_probs, len(chunks)

    def analyze(self, text: str) -> dict[str, Any]:
        """Tek bir Türkçe metin için duygu analizi sonucu döndürür."""
        cleaned = self._clean_input(text)
        if not cleaned:
            empty_scores = {lbl: 0.0 for lbl in self.labels}
            if "Nötr" in empty_scores:
                empty_scores["Nötr"] = 1.0
                pred = "Nötr"
            else:
                pred = self.labels[0]
            return {
                "text": "",
                "predicted_emotion": pred,
                "confidence": 0.0,
                "is_low_confidence": True,
                "low_confidence_threshold": self.low_confidence_threshold,
                "warning": "Boş veya geçersiz metin girildi.",
                "all_scores": empty_scores,
                "chunks_processed": 0,
            }

        probs, chunks_used = self._predict_single_probs(cleaned)
        # Tekli ve toplu analiz çıktılarının aynı standart sosyal rehberlik alanlarıyla dönmesini sağlar.
        return self._build_result_dict(cleaned, probs.tolist(), chunks_used)
        best_idx = int(torch.argmax(probs).item())
        predicted_emotion = self.id2label[best_idx]
        confidence = round(float(probs_list[best_idx]), 4)
        is_low_conf = confidence < self.low_confidence_threshold

        all_scores = {
            self.id2label[i]: round(float(probs_list[i]), 4)
            for i in sorted(range(len(probs_list)), key=lambda idx: probs_list[idx], reverse=True)
        }

        return {
            "text": cleaned,
            "predicted_emotion": predicted_emotion,
            "confidence": confidence,
            "is_low_confidence": is_low_conf,
            "low_confidence_threshold": self.low_confidence_threshold,
            "warning": (
                f"Düşük güven skoru ({confidence:.2%} < {self.low_confidence_threshold:.0%}): "
                "cümle birden fazla duygu barındırıyor veya belirsiz olabilir."
                if is_low_conf
                else None
            ),
            "all_scores": all_scores,
            "chunks_processed": chunks_used,
        }

    def analyze_batch(self, texts: list[str], batch_size: int = 64) -> list[dict[str, Any]]:
        """Çoklu metin listesi üzerinde hızlı toplu çıkarım yapar."""
        results: list[dict[str, Any]] = []
        cleaned_texts = [self._clean_input(t) for t in texts]

        for start in range(0, len(cleaned_texts), batch_size):
            batch = cleaned_texts[start : start + batch_size]
            # Uzun veya boş metinleri tekil güvenli yoldan geçir
            needs_individual = [
                (not t) or (len(t) > 1200) for t in batch
            ]
            if any(needs_individual):
                for t in batch:
                    results.append(self.analyze(t))
                continue

            encoded = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.model_max_length,
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.inference_mode():
                logits = self.model(**encoded).logits
                probs_batch = F.softmax(logits, dim=-1).detach().cpu()

            for text_item, probs in zip(batch, probs_batch):
                # Tekli ve toplu analiz çıktılarının aynı standart sosyal rehberlik alanlarıyla dönmesini sağlar.
                results.append(self._build_result_dict(text_item, probs.tolist(), 1))
                return results
                best_idx = int(torch.argmax(probs).item())
                pred = self.id2label[best_idx]
                conf = round(float(probs_list[best_idx]), 4)
                is_low_conf = conf < self.low_confidence_threshold
                all_scores = {
                    self.id2label[i]: round(float(probs_list[i]), 4)
                    for i in sorted(range(len(probs_list)), key=lambda idx: probs_list[idx], reverse=True)
                }
                results.append(
                    {
                        "text": text_item,
                        "predicted_emotion": pred,
                        "confidence": conf,
                        "is_low_confidence": is_low_conf,
                        "low_confidence_threshold": self.low_confidence_threshold,
                        "warning": (
                            f"Düşük güven skoru ({conf:.2%} < {self.low_confidence_threshold:.0%})."
                            if is_low_conf
                            else None
                        ),
                        "all_scores": all_scores,
                        "chunks_processed": 1,
                    }
                )
        return results


def get_classifier(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    low_confidence_threshold: float | None = None,
) -> TurkishEmotionClassifier:
    """Varsayılan sınıflandırıcı örneğini tek sefer yükleyip önbellekte tutar."""
    global _DEFAULT_CLASSIFIER
    if _DEFAULT_CLASSIFIER is not None and Path(model_dir) == _DEFAULT_CLASSIFIER.model_dir:
        return _DEFAULT_CLASSIFIER
    with _CLASSIFIER_LOCK:
        if _DEFAULT_CLASSIFIER is None or Path(model_dir) != _DEFAULT_CLASSIFIER.model_dir:
            _DEFAULT_CLASSIFIER = TurkishEmotionClassifier(
                model_dir=model_dir,
                low_confidence_threshold=low_confidence_threshold,
            )
        return _DEFAULT_CLASSIFIER


def analyze_emotion(
    text: str,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    low_confidence_threshold: float | None = None,
) -> dict[str, Any]:
    """
    ERAsist uygulamasının doğrudan çağırabileceği ana duygu analizi fonksiyonu.

    Döndürülen sözlük anahtarları:
        - predicted_emotion (str)
        - confidence (float)
        - all_scores (dict[str, float])
        - is_low_confidence (bool)
        - warning (str | None)
        - chunks_processed (int)
    """
    clf = get_classifier(
        model_dir=model_dir,
        low_confidence_threshold=low_confidence_threshold,
    )
    return clf.analyze(text)
# Kullanıcının göndereceği taslak mesajı önceden analiz ederek istemeden sert/kızgın
# anlaşılabilecek ifadeler için önleyici ton kontrolü ve yumuşatma önerisi sunar.
def check_outgoing_tone(
    draft_text: str,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> dict[str, Any]:
    """
    Kullanıcının göndereceği taslak mesajı analiz eder; istemeden sert/kızgın
    anlaşılabilecek ifadeler için önceden uyarı ve yumuşatma önerisi verir.
    """
    analysis = analyze_emotion(draft_text, model_dir=model_dir)
    emotion_lower = analysis["predicted_emotion"].strip().lower()
    risky_tones = {"öfke", "kızgınlık", "iğrenme"}

    is_harsh = emotion_lower in risky_tones and analysis["confidence"] >= 0.50
    return {
        "draft_text": analysis["text"],
        "detected_tone": analysis["predicted_emotion"],
        "confidence": analysis["confidence"],
        "might_sound_harsh": is_harsh,
        "advice": (
            "Bu mesaj karşı tarafa biraz sert veya kızgınmışsın gibi görünebilir. "
            "Niyetin bu değilse başına 'Rica etsem' veya 'Müsaitsen' gibi yumuşatıcı bir ifade ekleyebilirsin."
            if is_harsh
            else "Mesajının tonu gayet anlaşılır ve uygun görünüyor."
        ),
    }
if __name__ == "__main__":
    ornek = "Bugün kendimi çok mutlu hissediyorum."
    print(json.dumps(analyze_emotion(ornek), ensure_ascii=False, indent=2))
