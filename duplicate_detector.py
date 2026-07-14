# -*- coding: utf-8 -*-
"""
Created on Wed Jul 15 07:19:10 2026

@author: zzulk
"""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image, UnidentifiedImageError

from config import CLASS_NAMES, DATASET_DIR, RESULT_DIR


VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}

# Lebih kecil = lebih ketat.
# 0 bermaksud imej perceptually sama.
# 1–4 biasanya near-duplicate yang sangat serupa.
PHASH_THRESHOLD = 4


def collect_images() -> list[dict]:
    records = []

    for class_name in CLASS_NAMES:
        class_folder = DATASET_DIR / class_name

        if not class_folder.exists():
            print(f"WARNING: Folder tidak dijumpai: {class_folder}")
            continue

        image_files = sorted(
            path
            for path in class_folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in VALID_EXTENSIONS
        )

        for image_path in image_files:
            records.append(
                {
                    "class_name": class_name,
                    "path": image_path,
                }
            )

    return records


def calculate_sha256(image_path: Path) -> str:
    sha256 = hashlib.sha256()

    with image_path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def calculate_phash(image_path: Path) -> imagehash.ImageHash:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        return imagehash.phash(image)


def detect_exact_duplicates(records: list[dict]) -> list[list[dict]]:
    groups = defaultdict(list)

    for record in records:
        try:
            file_hash = calculate_sha256(record["path"])
            groups[file_hash].append(record)

        except OSError as error:
            print(f"Gagal membaca {record['path']}: {error}")

    return [
        group
        for group in groups.values()
        if len(group) > 1
    ]


def calculate_all_phashes(records: list[dict]) -> list[dict]:
    hashed_records = []

    for index, record in enumerate(records, start=1):
        try:
            perceptual_hash = calculate_phash(record["path"])

            hashed_records.append(
                {
                    "class_name": record["class_name"],
                    "path": record["path"],
                    "phash": perceptual_hash,
                }
            )

            print(
                f"\rCalculating pHash: {index}/{len(records)}",
                end="",
            )

        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
        ) as error:
            print(
                f"\nGagal memproses {record['path']}: {error}"
            )

    print()

    return hashed_records


def detect_near_duplicates(
    records: list[dict],
    threshold: int,
) -> list[dict]:
    matches = []

    total_records = len(records)

    for first_index in range(total_records):
        first_record = records[first_index]

        for second_index in range(
            first_index + 1,
            total_records,
        ):
            second_record = records[second_index]

            distance = (
                first_record["phash"]
                - second_record["phash"]
            )

            if distance <= threshold:
                matches.append(
                    {
                        "class_1": first_record["class_name"],
                        "image_1": str(first_record["path"]),
                        "class_2": second_record["class_name"],
                        "image_2": str(second_record["path"]),
                        "phash_distance": distance,
                        "same_class": (
                            first_record["class_name"]
                            == second_record["class_name"]
                        ),
                    }
                )

    return matches


def print_exact_duplicates(
    duplicate_groups: list[list[dict]],
) -> None:
    print("\n" + "=" * 70)
    print("EXACT DUPLICATES")
    print("=" * 70)

    if not duplicate_groups:
        print("Tiada exact duplicate ditemui.")
        return

    for group_number, group in enumerate(
        duplicate_groups,
        start=1,
    ):
        print(f"\nDuplicate group {group_number}")

        for record in group:
            print(
                f"- [{record['class_name']}] "
                f"{record['path'].name}"
            )


def print_near_duplicates(matches: list[dict]) -> None:
    print("\n" + "=" * 70)
    print(
        f"NEAR-DUPLICATES "
        f"(pHash distance <= {PHASH_THRESHOLD})"
    )
    print("=" * 70)

    if not matches:
        print("Tiada near-duplicate ditemui.")
        return

    same_class_count = sum(
        1 for match in matches
        if match["same_class"]
    )

    cross_class_count = len(matches) - same_class_count

    print(f"Jumlah pasangan       : {len(matches)}")
    print(f"Dalam kelas sama      : {same_class_count}")
    print(f"Antara kelas berlainan: {cross_class_count}")

    for number, match in enumerate(matches, start=1):
        relation = (
            "SAME CLASS"
            if match["same_class"]
            else "CROSS CLASS"
        )

        print(f"\nPair {number} | {relation}")
        print(
            f"1. [{match['class_1']}] "
            f"{Path(match['image_1']).name}"
        )
        print(
            f"2. [{match['class_2']}] "
            f"{Path(match['image_2']).name}"
        )
        print(
            f"pHash distance: "
            f"{match['phash_distance']}"
        )


def save_near_duplicate_report(
    matches: list[dict],
) -> Path:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = (
        RESULT_DIR / "near_duplicate_report.csv"
    )

    with report_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        fieldnames = [
            "class_1",
            "image_1",
            "class_2",
            "image_2",
            "phash_distance",
            "same_class",
        ]

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(matches)

    return report_path


def main() -> None:
    print("=" * 70)
    print("POLYMER FAILURE DUPLICATE AUDIT")
    print("=" * 70)

    records = collect_images()

    print(f"Jumlah imej: {len(records)}")

    if not records:
        raise RuntimeError(
            "Tiada imej ditemui dalam dataset."
        )

    exact_duplicates = detect_exact_duplicates(records)
    print_exact_duplicates(exact_duplicates)

    print("\nMengira perceptual hashes...")
    hashed_records = calculate_all_phashes(records)

    near_duplicates = detect_near_duplicates(
        records=hashed_records,
        threshold=PHASH_THRESHOLD,
    )

    print_near_duplicates(near_duplicates)

    report_path = save_near_duplicate_report(
        near_duplicates
    )

    print("\n" + "=" * 70)
    print("AUDIT COMPLETED")
    print("=" * 70)
    print(
        "Laporan disimpan di:\n"
        f"{report_path}"
    )

    print(
        "\nPENTING: Jangan terus padam imej secara "
        "automatik. Semak pasangan imej dalam laporan "
        "terlebih dahulu."
    )


if __name__ == "__main__":
    main()