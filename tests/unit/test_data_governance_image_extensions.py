from __future__ import annotations

from types import SimpleNamespace

import numpy as np


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class EmptyBoxes:
    def __len__(self) -> int:
        return 0

    def __iter__(self):
        return iter(())


def _write_raw_image(path) -> None:
    path.write_bytes(b"raw-one")


def test_active_sampler_discovers_configured_extensions_for_candidates_and_labeled(
    monkeypatch, tmp_path
) -> None:
    from yolov8.data import active_sampler as module

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")
    monkeypatch.setattr(module.cv2, "imread", lambda path: np.zeros((8, 8, 3), dtype=np.uint8))

    images = tmp_path / "images"
    labeled = tmp_path / "labeled"
    images.mkdir()
    labeled.mkdir()
    candidate = images / "candidate.RAWIMG"
    labeled_image = labeled / "labeled.RAWIMG"
    _write_raw_image(candidate)
    _write_raw_image(labeled_image)

    class Model:
        def predict(self, image_path, **_kwargs):
            assert image_path == str(candidate)
            return [SimpleNamespace(boxes=EmptyBoxes())]

    sampler = module.ActiveSampler(
        str(images),
        cfg=DictConfig(),
        model=Model(),
    )

    uncertainty = sampler.uncertainty_sampling(budget=1)
    diversity = sampler.diversity_sampling(labeled_images_dir=str(labeled), budget=1)

    assert uncertainty["sampled_paths"] == [str(candidate)]
    assert diversity["sampled_paths"] == [str(candidate)]


def test_pseudo_labeler_scans_configured_extensions_recursively(monkeypatch, tmp_path) -> None:
    from yolov8.data import pseudo_labeler as module

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")
    monkeypatch.setattr(module.cv2, "imread", lambda path: np.zeros((16, 16, 3), dtype=np.uint8))

    calls: list[np.ndarray] = []

    class Model:
        def __call__(self, image, **_kwargs):
            calls.append(image)
            return [SimpleNamespace(boxes=EmptyBoxes())]

    unlabeled = tmp_path / "unlabeled"
    nested = unlabeled / "nested"
    nested.mkdir(parents=True)
    _write_raw_image(nested / "sample.RAWIMG")

    labeler = object.__new__(module.PseudoLabeler)
    labeler.model = Model()

    result = labeler.generate_yolo_labels(str(unlabeled), str(tmp_path / "labels"))

    assert len(calls) == 1
    assert result["empty_or_filtered"] == 1


def test_label_cleaner_audits_configured_extensions_recursively(monkeypatch, tmp_path) -> None:
    from yolov8.data import label_cleaner as module

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")
    monkeypatch.setattr(module.cv2, "imread", lambda path: np.zeros((16, 16, 3), dtype=np.uint8))

    calls: list[np.ndarray] = []

    class Model:
        def __call__(self, image, **_kwargs):
            calls.append(image)
            return [SimpleNamespace(boxes=EmptyBoxes())]

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    nested = images / "nested"
    nested.mkdir(parents=True)
    labels.mkdir()
    _write_raw_image(nested / "sample.RAWIMG")
    (labels / "sample.txt").write_text("", encoding="utf-8")

    cleaner = module.LabelCleaner(model=Model())

    result = cleaner.audit_dataset(str(images), str(labels))

    assert len(calls) == 1
    assert result["findings_by_file"] == {}


def test_embedding_visualizer_runs_configured_extension_images(monkeypatch, tmp_path) -> None:
    from yolov8.data import embedding_visualizer as module
    from yolov8.data.embedding_features import EmbeddingExtractionResult

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")

    seen_paths: list[list[str]] = []

    def fake_extract(_self, paths, _should_cancel=None):
        seen_paths.append(paths)
        return EmbeddingExtractionResult(
            image_paths=paths,
            features=np.ones((1, 3), dtype=np.float32),
            backend="test",
            failed_count=0,
            failures=[],
            warnings=[],
        )

    monkeypatch.setattr(module.EmbeddingFeatureExtractor, "extract", fake_extract)
    monkeypatch.setattr(
        module,
        "reduce_embeddings",
        lambda *_args, **_kwargs: module.ReductionResult(
            embeddings=np.zeros((1, 2), dtype=np.float32),
            method="pca",
            warnings=[],
        ),
    )
    monkeypatch.setattr(
        module,
        "analyze_outliers",
        lambda *_args, **_kwargs: module.OutlierResult(
            mask=np.array([False]),
            method="none",
            warnings=[],
        ),
    )

    images = tmp_path / "images"
    images.mkdir()
    image = images / "sample.RAWIMG"
    _write_raw_image(image)

    result = module.EmbeddingVisualizer(str(images), cfg=None).run(method="pca")

    assert seen_paths == [[str(image)]]
    assert result["image_paths"] == [str(image)]


def test_deduplicator_reads_configured_extension_images(monkeypatch, tmp_path) -> None:
    from yolov8.data import deduplicator as module

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")
    seen_paths: list[str] = []

    def fake_imread(path):
        seen_paths.append(path)
        return np.zeros((16, 16, 3), dtype=np.uint8)

    monkeypatch.setattr(module.cv2, "imread", fake_imread)

    images = tmp_path / "images"
    images.mkdir()
    image = images / "sample.RAWIMG"
    _write_raw_image(image)

    deduplicator = module.Deduplicator(
        str(images),
        cfg=DictConfig({"data.deduplicate.phash_threshold": 0, "data.deduplicate.cosine_threshold": 0.99}),
    )

    result = deduplicator.find_duplicates()

    assert seen_paths == [str(image)]
    assert result["duplicate_groups"] == []


def test_dataset_version_hash_tracks_configured_extension_content(monkeypatch, tmp_path) -> None:
    from yolov8.data.dataset_versioning import DatasetVersionManager

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    image = images / "sample.RAWIMG"
    image.write_bytes(b"raw-one")
    (labels / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    manager = object.__new__(DatasetVersionManager)

    first_hash = manager._calculate_dataset_hash(str(images), str(labels))
    image.write_bytes(b"raw-two")
    second_hash = manager._calculate_dataset_hash(str(images), str(labels))

    assert first_hash != second_hash


def test_dataset_version_creates_new_version_when_classes_file_changes(monkeypatch, tmp_path) -> None:
    from yolov8.data.dataset_versioning import DatasetVersionManager

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "sample.RAWIMG").write_bytes(b"raw")
    (labels / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    classes = tmp_path / "classes.txt"
    classes.write_text("cat\n", encoding="utf-8")

    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )
    first = manager.create_version(
        "classes-v1",
        images_dir=str(images),
        labels_dir=str(labels),
        classes_file=str(classes),
        create_snapshot=False,
    )

    classes.write_text("dog\n", encoding="utf-8")
    second = manager.create_version(
        "classes-v2",
        images_dir=str(images),
        labels_dir=str(labels),
        classes_file=str(classes),
        create_snapshot=False,
    )

    assert second.version_id != first.version_id
    assert first.classes == ["cat"]
    assert second.classes == ["dog"]
    assert second.dataset_hash != first.dataset_hash


def test_dataset_version_hash_uses_recursive_paths_and_content_once(monkeypatch, tmp_path) -> None:
    import hashlib

    from yolov8.data.dataset_versioning import DatasetVersionManager
    from yolov8.utils.data.image_extensions import iter_image_files

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    nested_images = images / "nested"
    nested_labels = labels / "nested"
    nested_images.mkdir(parents=True)
    nested_labels.mkdir(parents=True)
    (images / "root.RAWIMG").write_bytes(b"image-root")
    (nested_images / "nested.RAWIMG").write_bytes(b"image-nested")
    (labels / "root.txt").write_text("root-label\n", encoding="utf-8")
    (nested_labels / "nested.txt").write_text("nested-label\n", encoding="utf-8")

    manager = object.__new__(DatasetVersionManager)

    expected = hashlib.sha256()
    for image_path in iter_image_files(images, recursive=True):
        expected.update(image_path.relative_to(images).as_posix().encode("utf-8", errors="ignore"))
        expected.update(image_path.read_bytes())
    for label_path in sorted(labels.rglob("*.txt"), key=lambda p: p.relative_to(labels).as_posix()):
        expected.update(label_path.relative_to(labels).as_posix().encode("utf-8", errors="ignore"))
        expected.update(label_path.read_bytes())

    actual = manager._calculate_dataset_hash(str(images), str(labels))
    assert actual == expected.hexdigest()
    assert len(actual) == 64


def test_dataset_version_metadata_counts_configured_extension_images(monkeypatch, tmp_path) -> None:
    from yolov8.data.dataset_versioning import DatasetVersionManager

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "root.RAWIMG").write_bytes(b"root")
    (images / "notes.txt").write_text("not an image", encoding="utf-8")
    (labels / "root.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    for split in ("train", "val", "test"):
        split_dir = images / split
        split_dir.mkdir()
        (split_dir / f"{split}.RAWIMG").write_bytes(split.encode("utf-8"))
        label_split_dir = labels / split
        label_split_dir.mkdir()
        (label_split_dir / f"{split}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )

    version = manager.create_version(
        "configured-extension-counts",
        images_dir=str(images),
        labels_dir=str(labels),
        create_snapshot=False,
    )

    assert version.images_count == 4
    assert version.labels_count == 4
    assert version.train_count == 1
    assert version.val_count == 1
    assert version.test_count == 1


def test_dataset_version_snapshot_contains_only_tracked_files(monkeypatch, tmp_path) -> None:
    from pathlib import Path

    from yolov8.data.dataset_versioning import DatasetVersionManager

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    (images / "nested").mkdir(parents=True)
    (labels / "nested").mkdir(parents=True)
    (images / "root.RAWIMG").write_bytes(b"image-root")
    (images / "nested" / "nested.RAWIMG").write_bytes(b"image-nested")
    (images / "notes.txt").write_text("not tracked as an image", encoding="utf-8")
    (images / "preview.jpg").write_bytes(b"disabled-extension")
    (labels / "root.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (labels / "nested" / "nested.txt").write_text("0 0.4 0.4 0.1 0.1\n", encoding="utf-8")
    (labels / "cache.json").write_text("{}", encoding="utf-8")
    classes = tmp_path / "classes.txt"
    classes.write_text("object\n", encoding="utf-8")

    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )

    version = manager.create_version(
        "filtered-snapshot",
        images_dir=str(images),
        labels_dir=str(labels),
        classes_file=str(classes),
        create_snapshot=True,
    )
    snapshot_path = Path(version.snapshot_path)

    assert (snapshot_path / "images" / "root.RAWIMG").read_bytes() == b"image-root"
    assert (snapshot_path / "images" / "nested" / "nested.RAWIMG").read_bytes() == b"image-nested"
    assert not (snapshot_path / "images" / "notes.txt").exists()
    assert not (snapshot_path / "images" / "preview.jpg").exists()
    assert (snapshot_path / "labels" / "root.txt").exists()
    assert (snapshot_path / "labels" / "nested" / "nested.txt").exists()
    assert not (snapshot_path / "labels" / "cache.json").exists()
    assert (snapshot_path / "classes.txt").read_text(encoding="utf-8") == "object\n"


def test_dataset_version_rollback_restores_only_snapshot_state(monkeypatch, tmp_path) -> None:
    from yolov8.data.dataset_versioning import DatasetVersionManager

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")

    source_images = tmp_path / "source_images"
    source_labels = tmp_path / "source_labels"
    source_images.mkdir()
    source_labels.mkdir()
    (source_images / "tracked.RAWIMG").write_bytes(b"tracked-image")
    (source_images / "notes.txt").write_text("source noise", encoding="utf-8")
    (source_labels / "tracked.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (source_labels / "cache.json").write_text("{}", encoding="utf-8")

    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )
    version = manager.create_version(
        "no-classes",
        images_dir=str(source_images),
        labels_dir=str(source_labels),
        create_snapshot=True,
    )

    target_images = tmp_path / "target_images"
    target_labels = tmp_path / "target_labels"
    target_images.mkdir()
    target_labels.mkdir()
    (target_images / "old.RAWIMG").write_bytes(b"old-image")
    (target_images / "notes.txt").write_text("old noise", encoding="utf-8")
    (target_labels / "old.txt").write_text("old-label\n", encoding="utf-8")
    (target_labels / "cache.json").write_text("old cache", encoding="utf-8")
    (target_labels.parent / "classes.txt").write_text("stale-class\n", encoding="utf-8")

    assert manager.rollback_to_version(
        version.version_id,
        target_images_dir=str(target_images),
        target_labels_dir=str(target_labels),
        backup_current=False,
    ) is True

    assert (target_images / "tracked.RAWIMG").read_bytes() == b"tracked-image"
    assert not (target_images / "old.RAWIMG").exists()
    assert not (target_images / "notes.txt").exists()
    assert (target_labels / "tracked.txt").read_text(encoding="utf-8") == "0 0.5 0.5 0.2 0.2\n"
    assert not (target_labels / "old.txt").exists()
    assert not (target_labels / "cache.json").exists()
    assert not (target_labels.parent / "classes.txt").exists()


def test_dataset_augmenter_counts_configured_extension_images(monkeypatch, tmp_path) -> None:
    from yolov8.data.dataset_augmenter import DatasetAugmenter

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    output_images = tmp_path / "out_images"
    output_labels = tmp_path / "out_labels"
    images.mkdir()
    labels.mkdir()
    image = images / "sample.RAWIMG"
    _write_raw_image(image)
    (labels / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    augmenter = DatasetAugmenter(
        str(images),
        str(labels),
        output_images_dir=str(output_images),
        output_labels_dir=str(output_labels),
    )

    result = augmenter.augment_dataset(num_augmentations_per_image=0, copy_original=False)

    assert result["total_images"] == 1


def test_anonymizer_batch_process_counts_configured_extension_images(monkeypatch, tmp_path) -> None:
    from yolov8.data.anonymizer import DataAnonymizer

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")
    calls: list[str] = []

    def model(path, **_kwargs):
        calls.append(path)
        return []

    images = tmp_path / "images"
    nested = images / "nested"
    nested.mkdir(parents=True)
    image = nested / "sample.RAWIMG"
    _write_raw_image(image)

    result = DataAnonymizer().batch_process(str(images), model)

    assert calls == [str(image)]
    assert result["total"] == 1


def test_auto_labeler_predicts_configured_extension_images(monkeypatch, tmp_path) -> None:
    from yolov8.utils.data import auto_labeler as module

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")
    calls: list[str] = []
    saved: list[str] = []

    class Model:
        def predict(self, path, **_kwargs):
            calls.append(path)
            return [SimpleNamespace(boxes=None)]

    def fake_save(_self, _result, output_path):
        saved.append(output_path.name)

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    image = images / "sample.RAWIMG"
    _write_raw_image(image)

    labeler = object.__new__(module.AutoLabeler)
    labeler.model = Model()
    labeler.device = "cpu"
    monkeypatch.setattr(module.AutoLabeler, "_save_yolo_labels", fake_save)

    labeler.run_on_folder(str(images), str(labels))

    assert calls == [str(image)]
    assert saved == ["sample.txt"]


def test_asset_deduplicator_uses_configured_extensions_for_data_duplicates(monkeypatch, tmp_path) -> None:
    from yolov8.utils.data.asset_deduplicator import AssetDeduplicator

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")

    images = tmp_path / "images"
    images.mkdir()
    (images / "a.rawimg").write_bytes(b"same-bytes")
    (images / "b.rawimg").write_bytes(b"same-bytes")

    groups = AssetDeduplicator().find_data_duplicates([images])

    assert len(groups) == 1
    assert {path.name for path in groups[0].files} == {"a.rawimg", "b.rawimg"}


def test_drift_tracker_analyzes_configured_extension_images(monkeypatch, tmp_path) -> None:
    from yolov8.data.drift_tracker import DriftTracker

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")

    images = tmp_path / "images"
    nested = images / "nested"
    nested.mkdir(parents=True)
    image = nested / "sample.RAWIMG"
    _write_raw_image(image)

    tracker = DriftTracker(cfg=DictConfig())
    seen_paths: list[str] = []

    def fake_features(path):
        seen_paths.append(str(path))
        return np.ones(3, dtype=np.float32)

    monkeypatch.setattr(tracker, "_calc_hist_features", fake_features)

    distribution = tracker.analyze_distribution(str(images), max_samples=5)

    assert seen_paths == [str(image)]
    assert np.isclose(distribution.sum(), 1.0)


def test_active_learning_selector_initializes_pool_with_configured_extensions(monkeypatch, tmp_path) -> None:
    from yolov8.utils.data.active_learning import ActiveLearningSelector

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    unlabeled_image = images / "unlabeled.RAWIMG"
    labeled_image = images / "labeled.RAWIMG"
    _write_raw_image(unlabeled_image)
    _write_raw_image(labeled_image)
    (labels / "labeled.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    selector = ActiveLearningSelector(str(tmp_path / "missing.pt"))
    selector.initialize_pool(str(images), str(labels))

    assert selector.labeled_samples == [str(labeled_image)]
    assert selector.unlabeled_pool == [str(unlabeled_image)]


def test_annotation_auto_fixer_processes_configured_extension_images(monkeypatch, tmp_path) -> None:
    from yolov8.utils.data import annotation_auto_fixer as module

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")
    monkeypatch.setattr(module.cv2, "imread", lambda path: np.zeros((16, 16, 3), dtype=np.uint8))

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    image = images / "sample.RAWIMG"
    _write_raw_image(image)
    (labels / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    fixer = module.AnnotationAutoFixer(backup=False)
    result = fixer.fix_annotations(str(images), str(labels))

    assert fixer._total_files_processed == 1
    assert result.errors_found == 0


def test_annotation_auto_fixer_removes_class_ids_outside_classes_file(monkeypatch, tmp_path) -> None:
    from yolov8.utils.data import annotation_auto_fixer as module

    monkeypatch.setattr(module.cv2, "imread", lambda path: np.zeros((16, 16, 3), dtype=np.uint8))
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "sample.jpg").write_bytes(b"image")
    label_path = labels / "sample.txt"
    label_path.write_text(
        "0 0.5 0.5 0.2 0.2\n2 0.5 0.5 0.2 0.2\n-1 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )
    classes_path = tmp_path / "classes.txt"
    classes_path.write_text("person\nvehicle\n", encoding="utf-8")

    fixer = module.AnnotationAutoFixer(backup=False)
    result = fixer.fix_annotations(str(images), str(labels), classes_file=str(classes_path))

    assert result.errors_found == 2
    assert fixer.get_statistics()["total_errors_found"] == 2
    assert label_path.read_text(encoding="utf-8") == "0 0.500000 0.500000 0.200000 0.200000\n"


def test_auto_annotation_batch_annotates_configured_extension_images(monkeypatch, tmp_path) -> None:
    from yolov8.utils.data.auto_annotation import AutoAnnotation

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")

    images = tmp_path / "images"
    output = tmp_path / "labels"
    images.mkdir()
    image = images / "sample.RAWIMG"
    _write_raw_image(image)

    annotator = AutoAnnotation()
    seen_paths: list[str] = []

    def fake_annotate(image_path, **_kwargs):
        seen_paths.append(image_path)
        return {"format": "yolo"}

    monkeypatch.setattr(annotator, "annotate_image", fake_annotate)

    result = annotator.batch_annotate(str(images), str(output), output_format="yolo", batch_size=1)

    assert seen_paths == [str(image)]
    assert result["total"] == 1
    assert result["success"] == 1
