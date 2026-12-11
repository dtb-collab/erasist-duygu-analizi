"""
ERAsist Türkçe Duygu Veri Seti İndirme Betiği

Bu betik aşağıdaki veri setlerini yalnızca metin ve etiket sütunlarıyla indirir:
1. atasoglu/turkish-emotional-speech-100h (Apache-2.0, SENTETİK ses + metin;
   17 GB'lık ses sütunu indirilmeden yalnızca metin/etiket sütunları çekilir).
2. nihalenc/turkish-8class-emotion-dataset (8 sınıf: mutluluk, uzuntu, ofke,
   korku, igrenme, saskinlik, minnet, pismanlik).

Özellikler:
- Parça (shard) bazlı atomik kaydetme ve doğrulama: bağlantı kesilirse veya dosya
  bozulursa yalnızca eksik/bozuk parçalar yeniden indirilir.
- Veri setleri zaten eksiksiz indirilmişse tekrar indirmez (--force ile zorlanabilir).
- Tüm kaynak bilgileri ve lisans/sentetik uyarıları data/raw/sources_manifest.json
  dosyasına kaydedilir.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Windows konsolunda Türkçe karakterlerin bozulmaması için UTF-8 zorunlu kılınır
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
ATASOGLU_SHARDS_DIR = RAW_DIR / "atasoglu_shards"
ATASOGLU_MERGED_PATH = RAW_DIR / "atasoglu_text_only.parquet"
NIHALENC_PARQUET_PATH = RAW_DIR / "nihalenc_8class.parquet"
MANIFEST_PATH = RAW_DIR / "sources_manifest.json"

ATASOGLU_REPO = "atasoglu/turkish-emotional-speech-100h"
NIHALENC_REPO = "nihalenc/turkish-8class-emotion-dataset"

ATASOGLU_TEXT_COLUMNS = [
    "id",
    "text",
    "text_spoken",
    "emotion",
    "text_label_llm",
    "style",
    "code_switch",
    "text_reuse",
    "text_llm",
]


def is_valid_parquet(path: Path) -> bool:
    """Parquet dosyasının mevcut ve okunabilir olup olmadığını doğrular."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        meta = pq.read_metadata(path)
        return meta.num_rows > 0
    except Exception:
        return False


def download_atasoglu_shard(
    shard_rel_path: str,
    shard_index: int,
    total_shards: int,
    force: bool = False,
    max_retries: int = 5,
) -> Path:
    """Tek bir parquet parçasını ses sütunu olmadan indirip atomik olarak kaydeder."""
    shard_name = Path(shard_rel_path).name
    out_path = ATASOGLU_SHARDS_DIR / shard_name
    tmp_path = ATASOGLU_SHARDS_DIR / f"{shard_name}.tmp"

    if not force and is_valid_parquet(out_path):
        return out_path

    if tmp_path.exists():
        tmp_path.unlink(missing_ok=True)

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            ds = load_dataset(
                ATASOGLU_REPO,
                data_files={"train": shard_rel_path},
                split="train",
                streaming=True,
                columns=ATASOGLU_TEXT_COLUMNS,
            )
            rows = list(ds)
            if not rows:
                raise ValueError(f"Boş shard döndü: {shard_rel_path}")
            df = pd.DataFrame(rows)
            table = pa.Table.from_pandas(df, preserve_index=False)
            pq.write_table(table, tmp_path, compression="snappy")
            if not is_valid_parquet(tmp_path):
                raise IOError(f"Yazılan parquet doğrulanamadı: {tmp_path}")
            os.replace(tmp_path, out_path)
            print(
                f"[atasoglu] Parça {shard_index + 1}/{total_shards} indirildi "
                f"({len(df)} kayıt): {shard_name}",
                flush=True,
            )
            return out_path
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            wait_sec = min(30, 2 ** attempt)
            print(
                f"[atasoglu] Uyarı ({shard_name}, deneme {attempt}/{max_retries}): "
                f"{exc}. {wait_sec}s sonra yeniden denenecek...",
                flush=True,
            )
            time.sleep(wait_sec)

    raise RuntimeError(
        f"Parça indirilemedi ({shard_rel_path}): {last_err}"
    ) from last_err


def download_atasoglu(force: bool = False, workers: int = 4) -> dict[str, Any]:
    """atasoglu/turkish-emotional-speech-100h veri setinin metin sütunlarını indirir."""
    ATASOGLU_SHARDS_DIR.mkdir(parents=True, exist_ok=True)

    if not force and is_valid_parquet(ATASOGLU_MERGED_PATH):
        meta = pq.read_metadata(ATASOGLU_MERGED_PATH)
        print(
            f"[atasoglu] Birleştirilmiş veri seti zaten mevcut ({meta.num_rows} kayıt): "
            f"{ATASOGLU_MERGED_PATH}"
        )
        return {
            "dataset": ATASOGLU_REPO,
            "license": "apache-2.0",
            "synthetic": True,
            "note": (
                "Tamamen sentetik (LLM üretimi metin + VoxCPM2/Ahenk TTS sesi) veri setidir. "
                "Yalnızca metin ve duygu sütunları çekilmiştir; ses dosyaları indirilmemiştir."
            ),
            "raw_rows": int(meta.num_rows),
            "path": str(ATASOGLU_MERGED_PATH),
        }

    api = HfApi()
    repo_files = api.list_repo_files(repo_id=ATASOGLU_REPO, repo_type="dataset")
    shard_paths = sorted(
        f for f in repo_files if f.startswith("data/train-") and f.endswith(".parquet")
    )
    if not shard_paths:
        raise RuntimeError(f"{ATASOGLU_REPO} deposunda parquet parçası bulunamadı.")

    print(
        f"[atasoglu] Toplam {len(shard_paths)} parça bulundu. "
        "Ses sütunu hariç yalnızca metin sütunları indiriliyor..."
    )

    pending = []
    for idx, rel_path in enumerate(shard_paths):
        out_path = ATASOGLU_SHARDS_DIR / Path(rel_path).name
        if not force and is_valid_parquet(out_path):
            continue
        pending.append((rel_path, idx))

    already_ok = len(shard_paths) - len(pending)
    if already_ok:
        print(f"[atasoglu] {already_ok}/{len(shard_paths)} parça önbellekte mevcut, atlanıyor.")

    if pending:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    download_atasoglu_shard,
                    rel_path,
                    idx,
                    len(shard_paths),
                    force,
                ): rel_path
                for rel_path, idx in pending
            }
            for fut in as_completed(futures):
                fut.result()

    # Tüm parçaları sırayla birleştir
    tables = []
    for rel_path in shard_paths:
        shard_file = ATASOGLU_SHARDS_DIR / Path(rel_path).name
        if not is_valid_parquet(shard_file):
            raise RuntimeError(f"Bozuk veya eksik parça: {shard_file}")
        tables.append(pq.read_table(shard_file))

    merged_table = pa.concat_tables(tables)
    tmp_merged = ATASOGLU_MERGED_PATH.with_suffix(".parquet.tmp")
    pq.write_table(merged_table, tmp_merged, compression="snappy")
    os.replace(tmp_merged, ATASOGLU_MERGED_PATH)
    print(
        f"[atasoglu] Tamamlandı! Toplam {merged_table.num_rows} kayıt "
        f"kaydedildi -> {ATASOGLU_MERGED_PATH}"
    )

    return {
        "dataset": ATASOGLU_REPO,
        "license": "apache-2.0",
        "synthetic": True,
        "note": (
            "Tamamen sentetik (LLM üretimi metin + VoxCPM2/Ahenk TTS sesi) veri setidir. "
            "Yalnızca metin ve duygu sütunları çekilmiştir; ses dosyaları indirilmemiştir."
        ),
        "raw_rows": int(merged_table.num_rows),
        "path": str(ATASOGLU_MERGED_PATH),
    }


def download_nihalenc(force: bool = False) -> dict[str, Any]:
    """nihalenc/turkish-8class-emotion-dataset veri setini indirir."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if not force and is_valid_parquet(NIHALENC_PARQUET_PATH):
        meta = pq.read_metadata(NIHALENC_PARQUET_PATH)
        print(
            f"[nihalenc] Veri seti zaten mevcut ({meta.num_rows} kayıt): "
            f"{NIHALENC_PARQUET_PATH}"
        )
        return {
            "dataset": NIHALENC_REPO,
            "license": "unspecified-on-hf",
            "synthetic": False,
            "note": (
                "8 sınıflı Türkçe duygu veri seti (mutluluk, uzuntu, ofke, korku, "
                "igrenme, saskinlik, minnet, pismanlik)."
            ),
            "raw_rows": int(meta.num_rows),
            "path": str(NIHALENC_PARQUET_PATH),
        }

    print(f"[nihalenc] {NIHALENC_REPO} indiriliyor...")
    csv_local = hf_hub_download(
        repo_id=NIHALENC_REPO,
        filename="turkish-8class-emotion-dataset.csv",
        repo_type="dataset",
        force_download=force,
    )
    ds = load_dataset(
        "csv",
        data_files={"train": csv_local},
        split="train",
        delimiter=";",
        encoding="utf-8-sig",
    )
    df = ds.to_pandas()
    expected_cols = [
        "text",
        "igrenme",
        "korku",
        "minnet",
        "pismanlik",
        "mutluluk",
        "ofke",
        "saskinlik",
        "uzuntu",
    ]
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"nihalenc veri setinde eksik sütunlar: {missing_cols}")

    tmp_path = NIHALENC_PARQUET_PATH.with_suffix(".parquet.tmp")
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, tmp_path, compression="snappy")
    os.replace(tmp_path, NIHALENC_PARQUET_PATH)
    print(
        f"[nihalenc] Tamamlandı! Toplam {len(df)} kayıt "
        f"kaydedildi -> {NIHALENC_PARQUET_PATH}"
    )

    return {
        "dataset": NIHALENC_REPO,
        "license": "unspecified-on-hf",
        "synthetic": False,
        "note": (
            "8 sınıflı Türkçe duygu veri seti (mutluluk, uzuntu, ofke, korku, "
            "igrenme, saskinlik, minnet, pismanlik)."
        ),
        "raw_rows": int(len(df)),
        "path": str(NIHALENC_PARQUET_PATH),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Türkçe duygu veri setlerini indir.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Önbellekte mevcut olsa bile tüm veri setlerini yeniden indir.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="atasoglu parçaları için paralel indirme iş parçacığı sayısı.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    atasoglu_info = download_atasoglu(force=args.force, workers=args.workers)
    nihalenc_info = download_nihalenc(force=args.force)

    manifest = {
        "sources": [atasoglu_info, nihalenc_info],
        "total_raw_rows": atasoglu_info["raw_rows"] + nihalenc_info["raw_rows"],
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nKaynak özeti kaydedildi -> {MANIFEST_PATH}")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
