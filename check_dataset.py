# -*- coding: utf-8 -*-
"""
Created on Wed Jul 15 06:51:48 2026

@author: zzulk
"""

from pathlib import Path
from collections import Counter
from statistics import mean

from PIL import Image, UnidentifiedImageError
import matplotlib.pyplot as plt

from config import DATASET_DIR, CLASS_NAMES


VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}


def get_image_files(class_folder: Path) -> list[Path]:
    """Return all valid image files inside a class folder."""
    return sorted(
        file_path
        for file_path in class_folder.iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() in VALID_EXTENSIONS
    )


def check_single_image(image_path: Path) -> tuple[int, int, str]:
    """
    Verify an image and return its width, height and mode.

    Raises an exception if the image is corrupted or unreadable.
    """
    with Image.open(image_path) as image:
        image.verify()

    with Image.open(image_path) as image:
        width, height = image.size
        image_mode = image.mode

    return width, height, image_mode


def print_dataset_summary(
    class_counts: Counter,
    corrupted_images: list[dict],
    image_records: list[dict],
) -> None:
    """Print a complete dataset summary."""
    print("\n" + "=" * 65)
    print("POLYMER FAILURE DATASET SUMMARY")
    print("=" * 65)

    for class_name in CLASS_NAMES:
        count = class_counts.get(class_name, 0)
        print(f"{class_name:<25}: {count:>3} images")

    total_images = sum(class_counts.values())

    print("-" * 65)
    print(f"Number of classes          : {len(CLASS_NAMES)}")
    print(f"Total valid image files    : {total_images}")
    print(f"Corrupted/unreadable files : {len(corrupted_images)}")
    print("=" * 65)

    if image_records:
        widths = [record["width"] for record in image_records]
        heights = [record["height"] for record in image_records]

        print("\nIMAGE DIMENSION SUMMARY")
        print("-" * 65)
        print(f"Minimum width   : {min(widths)} pixels")
        print(f"Maximum width   : {max(widths)} pixels")
        print(f"Average width   : {mean(widths):.2f} pixels")
        print(f"Minimum height  : {min(heights)} pixels")
        print(f"Maximum height  : {max(heights)} pixels")
        print(f"Average height  : {mean(heights):.2f} pixels")

        image_modes = Counter(
            record["mode"]
            for record in image_records
        )

        print("\nIMAGE MODES")
        print("-" * 65)

        for mode, count in image_modes.items():
            print(f"{mode:<15}: {count}")

    if corrupted_images:
        print("\nCORRUPTED OR UNREADABLE IMAGES")
        print("-" * 65)

        for item in corrupted_images:
            print(
                f"{item['class_name']}/"
                f"{item['filename']}"
            )
            print(f"Error: {item['error']}\n")
    else:
        print("\nNo corrupted images found.")


def plot_class_distribution(class_counts: Counter) -> None:
    """Display a bar chart showing image count per class."""
    class_names = CLASS_NAMES
    counts = [
        class_counts.get(class_name, 0)
        for class_name in class_names
    ]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(class_names, counts)

    plt.title("Number of Images per Polymer Failure Class")
    plt.xlabel("Failure Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=20)

    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            str(count),
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.show()


def display_sample_images(
    image_records: list[dict],
    samples_per_class: int = 3,
) -> None:
    """Display several sample images from each class."""
    records_by_class = {
        class_name: []
        for class_name in CLASS_NAMES
    }

    for record in image_records:
        records_by_class[record["class_name"]].append(record)

    number_of_classes = len(CLASS_NAMES)

    plt.figure(
        figsize=(samples_per_class * 4, number_of_classes * 3)
    )

    plot_index = 1

    for class_name in CLASS_NAMES:
        class_records = records_by_class[class_name]
        selected_records = class_records[:samples_per_class]

        for column_index in range(samples_per_class):
            plt.subplot(
                number_of_classes,
                samples_per_class,
                plot_index,
            )

            if column_index < len(selected_records):
                record = selected_records[column_index]

                with Image.open(record["path"]) as image:
                    image = image.convert("RGB")
                    plt.imshow(image)

                plt.title(class_name)
            else:
                plt.text(
                    0.5,
                    0.5,
                    "No image",
                    ha="center",
                    va="center",
                )

            plt.axis("off")
            plot_index += 1

    plt.tight_layout()
    plt.show()


def main() -> None:
    print("=" * 65)
    print("CHECKING POLYMER FAILURE DATASET")
    print("=" * 65)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            "Dataset folder was not found:\n"
            f"{DATASET_DIR}"
        )

    class_counts = Counter()
    corrupted_images = []
    image_records = []

    for class_name in CLASS_NAMES:
        class_folder = DATASET_DIR / class_name

        if not class_folder.exists():
            print(
                f"WARNING: Folder not found: "
                f"{class_folder}"
            )
            class_counts[class_name] = 0
            continue

        image_files = get_image_files(class_folder)
        class_counts[class_name] = len(image_files)

        print(
            f"Checking {class_name:<20} "
            f"({len(image_files)} files)"
        )

        for image_path in image_files:
            try:
                width, height, image_mode = check_single_image(
                    image_path
                )

                image_records.append(
                    {
                        "class_name": class_name,
                        "filename": image_path.name,
                        "path": image_path,
                        "width": width,
                        "height": height,
                        "mode": image_mode,
                    }
                )

            except (
                UnidentifiedImageError,
                OSError,
                ValueError,
            ) as error:
                corrupted_images.append(
                    {
                        "class_name": class_name,
                        "filename": image_path.name,
                        "error": str(error),
                    }
                )

    print_dataset_summary(
        class_counts=class_counts,
        corrupted_images=corrupted_images,
        image_records=image_records,
    )

    plot_class_distribution(class_counts)

    if image_records:
        display_sample_images(
            image_records=image_records,
            samples_per_class=3,
        )


if __name__ == "__main__":
    main()