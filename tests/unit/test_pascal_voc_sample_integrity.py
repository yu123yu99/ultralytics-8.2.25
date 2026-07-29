from pathlib import Path
from xml.etree import ElementTree

from yolov8.data.voc_converter import VOCToYOLOConverter


ROOT = Path(__file__).resolve().parents[2]
SAMPLE_ROOT = ROOT / "data" / "shujuji_samples" / "train"


def test_pascal_voc_samples_reference_existing_portable_images(tmp_path: Path) -> None:
    xml_paths = sorted(SAMPLE_ROOT.rglob("*.xml"))
    assert len(xml_paths) == 5

    parsed = []
    class_names: set[str] = set()
    for xml_path in xml_paths:
        root = ElementTree.parse(xml_path).getroot()
        filename = (root.findtext("filename") or "").strip()
        image_path_text = (root.findtext("path") or "").strip()
        image_path = Path(image_path_text)

        assert filename
        assert image_path_text
        assert not image_path.is_absolute(), xml_path
        assert image_path.name == filename, xml_path
        assert (ROOT / image_path).is_file(), xml_path

        class_names.update(
            name.strip()
            for name in (node.findtext("name") or "" for node in root.findall("object"))
            if name.strip()
        )
        parsed.append((xml_path, len(root.findall("object"))))

    configured_classes = [
        line.strip()
        for line in (SAMPLE_ROOT / "labels" / "classes.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    assert configured_classes == ["4.梅花", "5.箭头"]
    assert set(configured_classes) == class_names

    converter = VOCToYOLOConverter(configured_classes)
    for index, (xml_path, expected_objects) in enumerate(parsed):
        (width, height), annotations = converter.parse_xml(str(xml_path))
        assert width > 0 and height > 0
        assert len(annotations) == expected_objects

        output_path = tmp_path / f"sample_{index}.txt"
        converter.convert(str(xml_path), str(output_path))
        lines = [line for line in output_path.read_text(encoding="utf-8").splitlines() if line]
        assert len(lines) == expected_objects
