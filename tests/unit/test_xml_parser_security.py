import pytest
from defusedxml.common import EntitiesForbidden

from yolov8.data.format_ingester import FormatIngester
from yolov8.data.voc_converter import VOCToYOLOConverter
from yolov8.simulation.runner import parse_junit_summary


_VOC_WITH_ENTITY = """<?xml version="1.0"?>
<!DOCTYPE annotation [<!ENTITY injected "vehicle">]>
<annotation>
  <size><width>100</width><height>100</height></size>
  <object>
    <name>&injected;</name>
    <bndbox><xmin>1</xmin><ymin>2</ymin><xmax>20</xmax><ymax>30</ymax></bndbox>
  </object>
</annotation>
"""


_JUNIT_WITH_ENTITY = """<?xml version="1.0"?>
<!DOCTYPE testsuite [<!ENTITY injected "1">]>
<testsuite tests="&injected;" failures="0" errors="0" skipped="0" time="0.1" />
"""


def test_voc_converter_rejects_xml_entities(tmp_path):
    xml_path = tmp_path / "malicious.xml"
    xml_path.write_text(_VOC_WITH_ENTITY, encoding="utf-8")
    converter = VOCToYOLOConverter(["vehicle"])

    with pytest.raises(EntitiesForbidden):
        converter.parse_xml(str(xml_path))


def test_format_ingester_skips_entity_xml_without_writing_labels(tmp_path):
    xml_dir = tmp_path / "xml"
    output_dir = tmp_path / "labels"
    xml_dir.mkdir()
    (xml_dir / "malicious.xml").write_text(_VOC_WITH_ENTITY, encoding="utf-8")

    result = FormatIngester().convert_voc_to_yolo(str(xml_dir), str(output_dir))

    assert result["success"] == 0
    assert list(output_dir.glob("*.txt")) == []


def test_junit_parser_rejects_xml_entities(tmp_path):
    xml_path = tmp_path / "junit.xml"
    xml_path.write_text(_JUNIT_WITH_ENTITY, encoding="utf-8")

    with pytest.raises(EntitiesForbidden):
        parse_junit_summary(xml_path)
