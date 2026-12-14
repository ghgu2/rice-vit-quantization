"""Воспроизводимое сравнение FP32 и динамического INT8 для ViT на CPU."""

import argparse
import csv
import hashlib
import json
import math
import platform
import resource
import sys
import time
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from statistics import median
from zipfile import ZipFile


BASMATI = "Basmati"
CLASSES = ("Arborio", BASMATI, "Ipsala", "Jasmine", "Karacadag")
SEED = "vit-rice-dz2-42"
SAMPLE_FIELDS = ("image", "label", "mixed_pos", "clean_pos")
PREDICTION_FIELDS = ("scenario", "repeat", "position", "image", "label", "prediction")
TIMING_FIELDS = ("scenario", "repeat", "batch_index", "images", "forward_ms")
MODEL_REVISION = "92b32152ceba338cd8f4ddbb329aa2b8c80fd404"
DATA_REVISION = "9dc8ac708559cad11d90f8a1feadf7f09922ddbb"
FILES = {"fp32": "vit-fp32.pt", "int8": "vit-int8.pt"}


def rank(value, stage):
    return hashlib.sha256(f"{SEED}/{stage}/{value}".encode()).digest()


def build_manifest(members):
    """Выбираем по хешу пути и фиксированному seed, независимо от порядка ZIP."""
    groups = defaultdict(list)
    for member in members:
        path = PurePosixPath(member)
        if path.suffix.lower() == ".jpg" and path.parent.name in CLASSES:
            groups[path.parent.name].append(member)

    selected = {}
    for label in CLASSES:
        count = 100 if label == BASMATI else 25
        candidates = sorted(set(groups[label]), key=lambda image: (rank(image, "select"), image))
        if len(candidates) < count:
            raise ValueError(f"{label}: найдено {len(candidates)} снимков, нужно {count}")
        selected[label] = candidates[:count]

    # Пятая примесь выбирается по тому же правилу из оставшихся чужих снимков.
    other = [label for label in CLASSES if label != BASMATI]
    extra = min((image for label in other for image in selected[label][1:]),
                key=lambda image: (rank(image, "extra"), image))
    mixed = selected[BASMATI][:95] + [selected[label][0] for label in other] + [extra]
    mixed = sorted(mixed, key=lambda image: (rank(image, "mixed"), image))
    clean = sorted(selected[BASMATI], key=lambda image: (rank(image, "clean"), image))
    mixed_positions = {image: i for i, image in enumerate(mixed, start=1)}
    clean_positions = {image: i for i, image in enumerate(clean, start=1)}
    rows = [
        {"image": image, "label": label, "mixed_pos": mixed_positions.get(image, ""),
         "clean_pos": clean_positions.get(image, "")}
        for label in CLASSES for image in selected[label]
    ]
    return sorted(rows, key=lambda row: (rank(row["image"], "quality"), row["image"]))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sample(args):
    image_dir = args.work / "images"
    with ZipFile(args.archive) as archive:
        manifest = build_manifest(archive.namelist())
        for row in manifest:
            member = row["image"]
            target = image_dir / PurePosixPath(member).parent.name / PurePosixPath(member).name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "sample.csv", SAMPLE_FIELDS, manifest)
    print(f"Выбрано {len(manifest)} снимков: {dict(Counter(row['label'] for row in manifest))}", flush=True)


def quality_metrics(labels, predictions):
    pairs = list(zip(labels, predictions, strict=True))
    return {
        "images": len(pairs),
        "correct": sum(label == prediction for label, prediction in pairs),
        "adulterants": sum(label != BASMATI for label, _ in pairs),
        "missed_adulterants": sum(label != BASMATI and prediction == BASMATI for label, prediction in pairs),
        "basmati": sum(label == BASMATI for label, _ in pairs),
        "false_rejects": sum(label == BASMATI and prediction != BASMATI for label, prediction in pairs),
    }


def configure_torch(threads):
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    return torch


def use_qnnpack(torch):
    if "qnnpack" not in torch.backends.quantized.supported_engines:
        raise RuntimeError("Эта сборка PyTorch не предоставляет QNNPACK")
    torch.backends.quantized.engine = "qnnpack"


def export(args):
    torch = configure_torch(args.threads)
    from transformers import ViTForImageClassification

    class Logits(torch.nn.Module):
        """Тензор на входе и тензор логитов на выходе для обоих вариантов."""

        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, pixels):
            return self.model(pixel_values=pixels, return_dict=False)[0]

    use_qnnpack(torch)
    model = ViTForImageClassification.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True, attn_implementation="sdpa"
    ).to(device="cpu", dtype=torch.float32).eval()
    count_parameters = sum(parameter.numel() for parameter in model.parameters())
    linear = {name for name, layer in model.named_modules() if isinstance(layer, torch.nn.Linear)}
    torch.manual_seed(42)
    example = torch.rand(4, 3, 224, 224).mul_(2).sub_(1)
    args.work.mkdir(parents=True, exist_ok=True)
    variant = Logits(model).eval()
    stats = {}
    for precision, filename in FILES.items():
        if precision == "int8":
            # PTQ заменяет Linear в attention, MLP и выходной голове. Веса
            # переводятся в qint8 один раз. Входные активации квантованный
            # оператор квантует при каждом вызове и возвращает FP32.
            # Калибровочный набор и обновление параметров не нужны.
            torch.ao.quantization.quantize_dynamic(
                variant, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
            )
            packed = {
                name.removeprefix("model."): layer for name, layer in variant.named_modules()
                if isinstance(layer, torch.ao.nn.quantized.dynamic.Linear)
            }
            if set(packed) != linear:
                raise RuntimeError("Квантованы не все исходные Linear")
            stats.update({
                "quantized_linear_names": sorted(packed),
                "quantized_weight_elements": sum(layer.weight().numel() for layer in packed.values()),
                "quantized_weight_qscheme": sorted({str(layer.weight().qscheme()) for layer in packed.values()}),
            })

        # Экспортируем обе версии одинаково. Дополнительная проверка при
        # загрузке проверяет, что трасса поддерживает и batch=1, и batch=4.
        with torch.no_grad():
            traced = torch.jit.trace(variant, example[:1], check_trace=False)
            path = args.work / filename
            torch.jit.save(traced, str(path))
            loaded = torch.jit.load(str(path), map_location="cpu").eval()
            for size in (1, 4):
                torch.testing.assert_close(loaded(example[:size]), variant(example[:size]))
            del traced, loaded
        print(f"{precision}: {path.stat().st_size / 2**20:.2f} МиБ", flush=True)

    write_json(args.work / "models.json", {
        "model_revision": MODEL_REVISION,
        "data_revision": DATA_REVISION,
        "id2label": model.config.id2label,
        "parameter_count_fp32": count_parameters,
        "linear_count_fp32": len(linear),
        **stats,
    })


def load_pixels(work, rows, torch):
    import numpy as np
    from PIL import Image

    pixels = []
    for row in rows:
        path = work / "images" / row["label"] / PurePosixPath(row["image"]).name
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            # Повторяем RGB → Resize → ToTensor → Normalize из ноутбука автора.
            array = np.asarray(rgb, dtype=np.float32)
        pixels.append(torch.from_numpy(array).permute(2, 0, 1))
    return torch.stack(pixels).contiguous().div_(255).sub_(0.5).div_(0.5)


def ordered_party(manifest, key):
    return sorted((row for row in manifest if row[key]), key=lambda row: int(row[key]))


def summarize_run(args, model, torch, samples, labels, scenario, repeat):
    batches = []
    predictions = []
    run_start = time.perf_counter_ns()
    for start in range(0, len(samples), args.batch):
        rows = samples[start:start + args.batch]
        pixels = load_pixels(args.work, rows, torch)
        before_forward = time.perf_counter_ns()
        logits = model(pixels)
        after_forward = time.perf_counter_ns()
        classes = logits.argmax(dim=1).tolist()
        batches.append({"scenario": scenario, "repeat": repeat, "batch_index": len(batches) + 1,
                        "images": len(rows), "forward_ms": (after_forward - before_forward) / 1e6})
        for offset, (row, predicted) in enumerate(zip(rows, classes, strict=True), start=1):
            predictions.append({"scenario": scenario, "repeat": repeat, "position": start + offset,
                                "image": row["image"], "label": row["label"], "prediction": labels[predicted]})
    elapsed = (time.perf_counter_ns() - run_start) / 1e9
    metrics = quality_metrics([row["label"] for row in predictions], [row["prediction"] for row in predictions])
    summary = {"scenario": scenario, "repeat": repeat, "end_to_end_s": elapsed,
               "forward_s": sum(row["forward_ms"] for row in batches) / 1000, **metrics}
    print(f"{args.precision} b{args.batch} {scenario} #{repeat}: {elapsed:.3f} с, "
          f"{metrics['correct']}/{metrics['images']} верно", flush=True)
    return summary, batches, predictions


def measure(args):
    # Каждая конфигурация запускается отдельным процессом. ru_maxrss
    # включает импорты, загрузку, прогрев и работу именно этого процесса.
    torch = configure_torch(args.threads)
    if args.precision == "int8":
        use_qnnpack(torch)
    metadata = json.loads((args.work / "models.json").read_text(encoding="utf-8"))
    labels = {int(index): label for index, label in metadata["id2label"].items()}
    with (args.manifest / "sample.csv").open(encoding="utf-8", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    mixed = ordered_party(manifest, "mixed_pos")
    clean = ordered_party(manifest, "clean_pos")

    path = args.work / FILES[args.precision]
    start = time.perf_counter_ns()
    model = torch.jit.load(str(path), map_location="cpu").eval()
    load_s = (time.perf_counter_ns() - start) / 1e9
    summaries, batch_times, predictions = [], [], []
    experiments = [("mixed", repeat, mixed) for repeat in range(1, args.repeats + 1)]
    experiments += [("clean", 1, clean), ("quality", 1, manifest)]
    with torch.inference_mode():
        warmup = load_pixels(args.work, mixed[:args.batch], torch)
        for _ in range(args.warmup):
            model(warmup)
        del warmup
        for scenario, repeat, samples in experiments:
            summary, batches, labels_out = summarize_run(args, model, torch, samples, labels, scenario, repeat)
            summaries.append(summary)
            batch_times.extend(batches)
            predictions.extend(labels_out)

    # Darwin выдаёт ru_maxrss в байтах, Linux в КиБ.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    mixed_runs = [row for row in summaries if row["scenario"] == "mixed"]
    request_times = sorted(row["forward_ms"] for row in batch_times if row["scenario"] == "mixed")
    p95 = request_times[math.ceil(0.95 * len(request_times)) - 1]
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "predictions.csv", PREDICTION_FIELDS, predictions)
    write_csv(args.output / "batch_times.csv", TIMING_FIELDS, batch_times)
    write_json(args.output / "results.json", {
        **metadata,
        "precision": args.precision, "batch": args.batch, "threads": args.threads,
        "interop_threads": torch.get_num_interop_threads(), "warmup_batches": args.warmup,
        "mixed_repeats": args.repeats, "seed": SEED, "execution": "TorchScript CPU",
        "quantized_engine": torch.backends.quantized.engine if args.precision == "int8" else None,
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        **{name: version(name) for name in ("torch", "transformers", "numpy", "Pillow")}},
        "model_bytes": path.stat().st_size, "peak_rss_bytes": peak_bytes, "model_load_s": load_s,
        "mixed_median_forward_s": median(row["forward_s"] for row in mixed_runs),
        "mixed_median_end_to_end_s": median(row["end_to_end_s"] for row in mixed_runs),
        "mixed_p95_forward_batch_ms": p95,
        "runs": summaries,
    })


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("ожидается положительное целое число")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("sample", help="извлечь фотографии и сохранить их манифест")
    data.add_argument("--archive", type=Path, required=True)
    data.add_argument("--work", type=Path, required=True)
    data.add_argument("--output", type=Path, required=True)
    data.set_defaults(run=sample)
    models = sub.add_parser("export", help="создать FP32 и INT8 артефакты")
    models.add_argument("--model", type=Path, required=True)
    models.add_argument("--work", type=Path, required=True)
    models.add_argument("--threads", type=positive_int, default=4)
    models.set_defaults(run=export)
    run = sub.add_parser("measure", help="измерить одну конфигурацию")
    run.add_argument("--work", type=Path, required=True)
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--precision", choices=tuple(FILES), required=True)
    run.add_argument("--batch", type=positive_int, choices=(1, 4), required=True)
    run.add_argument("--threads", type=positive_int, default=4)
    run.add_argument("--warmup", type=positive_int, default=5)
    run.add_argument("--repeats", type=positive_int, default=3)
    run.set_defaults(run=measure)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
