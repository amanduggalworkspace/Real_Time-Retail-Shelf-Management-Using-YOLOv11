from pathlib import Path
import random
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent
FREIBURG = ROOT / "dataset" / "processed" / "freiburg_cls"
EMPTY = ROOT / "dataset" / "raw" / "empty_shelf"
OUT = ROOT / "dataset" / "synthetic_product_detection"
random.seed(42)
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SIZE = (640, 640)

def imgs(folder):
    return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS] if folder.exists() else []

def product_classes(split):
    base = FREIBURG / split
    classes = {p.name: imgs(p) for p in sorted(base.iterdir()) if p.is_dir()}
    return {k: v for k, v in classes.items() if v}

def main():
    for p in (FREIBURG, EMPTY):
        if not p.exists():
            raise FileNotFoundError(f"Dataset folder missing: {p}")

    all_names = None
    for split, count in (("train", 1200), ("val", 200), ("test", 200)):
        classes = product_classes(split)
        names = list(classes)
        if not names:
            raise RuntimeError(f"No Freiburg class folders found in {FREIBURG / split}")
        if all_names is None:
            all_names = names
        elif names != all_names:
            raise RuntimeError("Freiburg class folders differ between splits.")

        empty_split = "valid" if split == "val" else split
        bg_dir = EMPTY / empty_split / "images"
        label_dir = EMPTY / empty_split / "labels"
        backgrounds = imgs(bg_dir)
        if not backgrounds:
            raise RuntimeError(f"No shelf background images found in {bg_dir}")

        out_img = OUT / split / "images"
        out_lab = OUT / split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lab.mkdir(parents=True, exist_ok=True)
        for p in out_img.glob("*"):
            if p.is_file(): p.unlink()
        for p in out_lab.glob("*.txt"):
            p.unlink()

        for i in range(count):
            bg = random.choice(backgrounds)
            canvas = Image.open(bg).convert("RGB").resize(SIZE)
            rows = []
            # Carry existing empty-region annotations forward as class ID = number of product classes.
            old_label = label_dir / (bg.stem + ".txt")
            if old_label.exists():
                for line in old_label.read_text(encoding="utf-8", errors="ignore").splitlines():
                    a = line.split()
                    if len(a) == 5:
                        try:
                            vals = [float(x) for x in a[1:]]
                            rows.append((len(names), *vals))
                        except ValueError:
                            pass

            for _ in range(random.randint(3, 7)):
                cname = random.choice(names)
                product_path = random.choice(classes[cname])
                try:
                    product = Image.open(product_path).convert("RGB")
                except Exception:
                    continue
                product.thumbnail((random.randint(75, 145), random.randint(75, 145)))
                if product.width < 15 or product.height < 15:
                    continue
                x = random.randint(0, SIZE[0] - product.width)
                y = random.randint(0, SIZE[1] - product.height)
                canvas.paste(product, (x, y))
                rows.append((names.index(cname),
                             (x + product.width / 2) / SIZE[0],
                             (y + product.height / 2) / SIZE[1],
                             product.width / SIZE[0],
                             product.height / SIZE[1]))

            stem = f"{split}_{i:05d}"
            canvas.save(out_img / f"{stem}.jpg", quality=92)
            with (out_lab / f"{stem}.txt").open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(str(row[0]) + " " + " ".join(f"{v:.6f}" for v in row[1:]) + "\n")

    names = all_names + ["empty_shelf_region"]
    config = {"path": str(OUT.resolve()).replace("\\", "/"),
              "train": "train/images", "val": "val/images", "test": "test/images",
              "nc": len(names), "names": names}
    with (OUT / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    print("Synthetic detection dataset created:", OUT)
    print("Images: train=1200, val=200, test=200")
    print("IMPORTANT: synthetic data only; real shelf performance is not guaranteed.")
    print("Stockout folder was not used because its label class meaning is unverified.")

if __name__ == "__main__":
    main()
