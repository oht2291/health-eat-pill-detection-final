"""로컬 시연 콜백의 결과 계약을 모델 없이 확인한다."""

from copy import deepcopy
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import zipfile

from PIL import Image

from app import CompleteUpload, choose_device, detect_image, draw_predictions, inference_context
from product_names import collect_product_names, read_model_codes


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (64, 64))
        self.detector = Mock()
        self.draw = Mock(return_value=self.image)

    def test_missing_image_skips_inference(self):
        preview, rows, metrics, status = detect_image(None, 0.25, self.detector, self.draw)
        self.assertIsNone(preview)
        self.assertEqual(rows, [])
        self.assertIn("업로드", status)
        self.detector.batch.assert_not_called()

    def test_threshold_is_forwarded_and_empty_results_keep_preview(self):
        self.detector.batch.return_value = [[]]
        preview, rows, metrics, status = detect_image(self.image, 0.85, self.detector, self.draw)
        self.detector.batch.assert_called_once_with([self.image], competition=False, threshold=0.85)
        self.assertIs(preview, self.image)
        self.assertEqual(rows, [])
        self.assertIn("0개", metrics)
        self.assertIn("없습니다", status)

    def test_candidates_display_code_and_score(self):
        prediction = {"code": "K-000250", "score": 0.7534, "bbox": (1, 2, 3, 4)}
        self.detector.batch.return_value = [[prediction]]
        _, rows, metrics, _ = detect_image(self.image, 0.25, self.detector, self.draw)
        self.draw.assert_called_once_with(self.image, [prediction])
        self.assertEqual(rows, [[1, "K-000250", "0.7534"]])
        self.assertIn("1개", metrics)

    def test_inference_error_clears_previous_results(self):
        self.detector.batch.side_effect = RuntimeError("internal path")
        with self.assertLogs("app", level="ERROR"):
            preview, rows, _, status = detect_image(self.image, 0.25, self.detector, self.draw)
        self.assertIsNone(preview)
        self.assertEqual(rows, [])
        self.assertIn("오류", status)
        self.assertNotIn("internal path", status)


class UploadTests(unittest.IsolatedAsyncioTestCase):
    async def test_preview_can_only_start_after_cache_move(self):
        order = []

        async def upload(scope, receive, send):
            await send({"type": "http.response.start", "status": 200})
            await send({"type": "http.response.body", "body": b"[]"})
            order.append("cache ready")

        async def send(message):
            order.append(message["type"])

        await CompleteUpload(upload)({"type": "http", "method": "POST", "path": "/gradio_api/upload"},
                                     None, send)
        self.assertEqual(order, ["cache ready", "http.response.start", "http.response.body"])


class RenderingTests(unittest.TestCase):
    def test_render_changes_preview_only(self):
        image = Image.new("RGB", (640, 480), "gray")
        rows = [{"code": "K-000250", "score": 0.7534, "bbox": (100, 150, 250, 100)}]
        original = image.tobytes()
        expected = deepcopy(rows)
        drawn = draw_predictions(image, rows)

        self.assertEqual(rows, expected)
        self.assertEqual(image.tobytes(), original)
        self.assertEqual(drawn.size, image.size)
        self.assertEqual(drawn.getpixel((100, 200)), (16, 46, 50))
        self.assertEqual(drawn.getpixel((102, 200)), (56, 245, 204))
        self.assertNotEqual(drawn.getpixel((110, 145)), image.getpixel((110, 145)))

    def test_zero_detections_keep_image_unchanged(self):
        image = Image.new("RGB", (640, 480), "gray")
        self.assertEqual(draw_predictions(image, []).tobytes(), image.tobytes())


class DeviceTests(unittest.TestCase):
    def test_selection_delegates_to_package_for_each_device(self):
        for request, actual in [("auto", "cuda:0"), ("auto", "mps"), ("auto", "cpu"),
                                ("cuda", "cuda:0"), ("mps", "mps"), ("cpu", "cpu")]:
            with self.subTest(request=request, actual=actual):
                selector = Mock(return_value=actual)
                self.assertEqual(choose_device(request, selector), actual)
                selector.assert_called_once_with(request)

    def test_unavailable_explicit_device_has_clear_error(self):
        for request in ("cuda", "mps"):
            selector = Mock(side_effect=RuntimeError("unavailable"))
            with self.assertRaisesRegex(RuntimeError, request):
                choose_device(request, selector)

    def test_fp32_context_uses_actual_device_type(self):
        for actual, kind in (("cuda:0", "cuda"), ("mps", "mps"), ("cpu", "cpu")):
            with patch("torch.autocast") as autocast:
                inference_context(actual)
                autocast.assert_called_once_with(device_type=kind, enabled=False)


class ProductNameTests(unittest.TestCase):
    def test_metadata_requires_matching_code_and_unique_name(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            team = root / "team.json"
            team.write_text(json.dumps({"categories": [
                {"id": 250, "name": "검증된 품목 A"},
                {"id": 573, "name": "기존 명칭"},
                {"id": 999999, "name": "모델 외 품목"},
            ]}, ensure_ascii=False), encoding="utf-8")
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as archive:
                for code, drug, name in [
                    ("K-000250", "K-000250", "검증된 품목 A"),
                    ("K-000573", "K-000573", "다른 명칭"),
                    ("K-001866", "K-001866", "검증된 품목 B"),
                    ("K-001900", "K-002483", "코드 불일치"),
                ]:
                    archive.writestr(f"labels/{code}/label.json", json.dumps({"images": [{
                        "dl_mapping_code": code, "drug_N": drug, "dl_name": name
                    }]}, ensure_ascii=False))
                archive.writestr("labels/K-001900/bad.json", "{")
            contents = data.getvalue()
            label_archive = root / "TL_test.tar"
            with tarfile.open(label_archive, "w") as archive:
                info = tarfile.TarInfo("labels.zip.part0")
                info.size = len(contents)
                archive.addfile(info, io.BytesIO(contents))

            result = collect_product_names({"K-000250", "K-000573", "K-001866", "K-001900"},
                                           [team, label_archive])
            self.assertEqual(result, {"K-000250": "검증된 품목 A", "K-001866": "검증된 품목 B"})

    def test_model_map_rejects_mismatched_code(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "class_map.csv"
            path.write_text("yolo_index,drug_code,source_numeric_code\n0,K-000573,250\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "클래스 매핑"):
                read_model_codes(path, {0: 250})

    def test_optional_names_preserve_codes_scores_and_missing_name(self):
        image = Image.new("RGB", (64, 64))
        detector = Mock()
        detector.batch.return_value = [[{"code": "K-000250", "score": .75},
                                        {"code": "K-000573", "score": .5}]]
        _, rows, _, _ = detect_image(image, .25, detector, Mock(return_value=image),
                                     {"K-000250": "검증된 품목 A"})
        self.assertEqual(rows, [[1, "K-000250", "검증된 품목 A", "0.7500"],
                                [2, "K-000573", "", "0.5000"]])


if __name__ == "__main__":
    unittest.main()
