"""Health Eat 발표용 로컬 Gradio 앱."""

import argparse
import logging
import os
from pathlib import Path
import sys
from time import perf_counter

if __package__:
    from .product_names import collect_product_names, default_metadata, read_model_codes
else:
    from product_names import collect_product_names, default_metadata, read_model_codes

LOGGER = logging.getLogger(__name__)
DEFAULT_THRESHOLD = 0.25
INITIAL_METRICS = "검출 —　·　추론 —"
INITIAL_STATUS = "사진을 업로드한 뒤 검출 시작을 눌러 주세요."

CSS = """
.gradio-container {width: min(100%, 1280px) !important; max-width: 1280px !important; margin: 0 auto !important;}
#intro {padding: 22px 26px; border-radius: 18px; background: #102e32; color: #f4fffa;}
#intro h1 {color: #f4fffa; letter-spacing: -.04em; margin: 0 0 5px; font-size: 40px;}
#intro p {color: #ccece0; margin: 0;}
#photo-pair {display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));}
.photo-panel {min-width: 0 !important;}
@media (max-width: 680px) {#photo-pair {grid-template-columns: minmax(0, 1fr);}}
#metrics {background: var(--background-fill-secondary); border-radius: 12px; padding: 10px 14px;}
#metrics p {font-size: 19px; font-weight: 700; margin: 0;}
#status p {margin: 0;}
#caution {border-left: 3px solid #258470; padding: 4px 12px; margin-top: 3px;}
"""


class CompleteUpload:
    """업로드 응답만 지연해 Gradio의 백그라운드 캐시 저장과 미리보기 요청을 순서대로 처리한다."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/gradio_api/upload":
            await self.app(scope, receive, send)
            return
        response = []

        async def collect(message):
            response.append(message)

        # Gradio 6.33의 업로드 응답은 경로 JSON만 담고, 파일 이동은 백그라운드 작업에서 끝납니다.
        await self.app(scope, receive, collect)
        for message in response:
            await send(message)


def detect_image(image, threshold, detector, draw, product_names=None):
    if image is None:
        return None, [], INITIAL_METRICS, INITIAL_STATUS
    try:
        # 한 장만 사진 모드에 전달해 대회용 강제 후보 생성을 끕니다.
        detector.sync()
        started = perf_counter()
        rows, = detector.batch([image], competition=False, threshold=float(threshold))
        detector.sync()
        elapsed_ms = (perf_counter() - started) * 1000
        preview = draw(image, rows)
    except Exception:
        LOGGER.exception("사진 추론 실패")
        return None, [], INITIAL_METRICS, "검출 중 오류가 발생했습니다. 이미지를 확인하고 다시 시도해 주세요."
    table = []
    for i, row in enumerate(rows, start=1):
        cells = [i, row["code"]]
        if product_names:
            cells.append(product_names.get(row["code"], ""))
        cells.append(f'{row["score"]:.4f}')
        table.append(cells)
    metrics = f"검출 {len(rows)}개　·　추론 {elapsed_ms:,.0f} ms"
    status = "검출을 완료했습니다." if rows else "현재 confidence 기준을 넘는 검출 후보가 없습니다."
    return preview, table, metrics, status


def draw_predictions(image, rows):
    """발표용 결과 이미지에만 박스와 라벨을 그린다."""
    from PIL import ImageDraw, ImageFont, ImageOps

    preview = ImageOps.exif_transpose(image).convert("RGB")
    if not rows:
        return preview

    width, height = preview.size
    scale = max(width, height)
    font = ImageFont.load_default(size=max(14, round(scale / 26)))
    stroke = max(2, round(scale / 165))
    padding = max(3, round(scale / 140))
    painter = ImageDraw.Draw(preview)
    background, accent = "#102e32", "#38f5cc"

    # 원본 좌표와 예측 점수는 읽기만 하며 박스 렌더링에 그대로 씁니다.
    for row in rows:
        x, y, w, h = row["bbox"]
        rectangle = (x, y, x + w, y + h)
        painter.rectangle(rectangle, outline=background, width=stroke * 2)
        inset = stroke // 2
        if min(w, h) > 2 * inset:
            painter.rectangle((x + inset, y + inset, x + w - inset, y + h - inset),
                              outline=accent, width=stroke)

    for row in rows:
        x, y, _, _ = row["bbox"]
        label = f'{row["code"]}  {row["score"]:.4f}'
        left, top, right, bottom = painter.textbbox((0, 0), label, font=font)
        label_width = right - left + 2 * padding
        label_height = bottom - top + 2 * padding
        label_x = round(max(0, min(x, width - label_width)))
        label_y = round(max(0, min(y - label_height, height - label_height)))
        painter.rectangle((label_x, label_y, label_x + label_width, label_y + label_height),
                          fill=background)
        painter.text((label_x + padding - left, label_y + padding - top), label,
                     font=font, fill="white")
    return preview


def choose_device(device, selector):
    try:
        return selector(device)
    except RuntimeError as error:
        raise RuntimeError(
            f"요청한 {device} 장치를 사용할 수 없습니다. 장치와 PyTorch 환경을 확인하거나 --device auto 또는 cpu를 지정해 주세요."
        ) from error


def inference_context(device):
    import torch

    return torch.autocast(device_type=device.split(":")[0], enabled=False)


def load_detector(package, device="auto"):
    import torch

    package = package.resolve()
    if not (package / "scripts/predict.py").is_file() or not (package / "models").is_dir():
        raise ValueError("--package에 scripts와 models가 있는 final_43 폴더를 지정해 주세요.")
    # 저장소의 scripts 패키지와 혼용되지 않도록 팀 패키지에서 가져옵니다.
    if "scripts" in sys.modules:
        module_file = getattr(sys.modules["scripts"], "__file__", None)
        if not module_file or not Path(module_file).resolve().is_relative_to(package):
            raise RuntimeError("다른 scripts 모듈이 이미 로드되었습니다. 새 Python 프로세스에서 실행해 주세요.")
    sys.path.insert(0, str(package))
    from scripts.predict import PillDetector, select_device

    # 서버가 요청을 받기 전에 모델 네 개를 각각 한 번 로드합니다.
    selected = choose_device(device, select_device)
    detector = PillDetector(device=selected, models=package / "models")
    torch_models = [detector.y24.model, detector.y33.model, detector.rt.model, detector.h2]
    if any(param.dtype != torch.float32 for model in torch_models for param in model.parameters()):
        raise RuntimeError("가중치가 FP32로 로드되지 않았습니다.")
    device_name = torch.cuda.get_device_name(detector.device) if detector.device.startswith("cuda") else detector.device
    LOGGER.info("43번 앙상블 로딩 완료: 요청 %s → %s / %s / FP32", device, detector.device, device_name)
    return detector, draw_predictions


def build_app(detector, draw, product_names=None):
    import gradio as gr

    def run_detection(image, threshold):
        # 실행 버튼을 누를 때마다 현재 슬라이더 값을 사용합니다.
        with inference_context(detector.device):
            return detect_image(image, threshold, detector, draw, product_names)

    def clear_result():
        return None, [], INITIAL_METRICS, INITIAL_STATUS

    def reset():
        return None, DEFAULT_THRESHOLD, *clear_result()

    # 요청을 순서대로 처리해 초기화 뒤 오래된 결과가 다시 나타나지 않게 합니다.
    ordered = {"concurrency_id": "photo-actions", "concurrency_limit": 1}
    with gr.Blocks(title="Health Eat", analytics_enabled=False, fill_width=True) as app:
        gr.Markdown(
            "# Health Eat\n경구약제 객체 검출 · 43번 앙상블 · 학습 클래스 118종",
            elem_id="intro",
        )
        with gr.Row(equal_height=True, elem_id="photo-pair"):
            image = gr.Image(
                label="입력 이미지", sources=["upload"], type="pil", format="png",
                height=350, elem_id="input-image", elem_classes=["photo-panel"], buttons=["fullscreen"],
            )
            preview = gr.Image(
                label="검출 결과 이미지", interactive=False, format="png",
                height=350, elem_id="result-image", elem_classes=["photo-panel"], buttons=["fullscreen"],
            )
        with gr.Row():
            threshold = gr.Slider(
                minimum=0, maximum=1, step=0.01, value=DEFAULT_THRESHOLD,
                label="최소 confidence", elem_id="threshold", scale=3,
            )
            with gr.Column(scale=2, min_width=235):
                with gr.Row():
                    detect = gr.Button("검출 시작", variant="primary", elem_id="detect")
                    clear = gr.Button("초기화", elem_id="reset")
        metrics = gr.Markdown(INITIAL_METRICS, elem_id="metrics")
        status = gr.Markdown(INITIAL_STATUS, elem_id="status")
        headers = ["번호", "품목 코드", "약품명", "Confidence"] if product_names else ["번호", "품목 코드", "Confidence"]
        widths = ["12%", "22%", "44%", "22%"] if product_names else ["18%", "46%", "36%"]
        table = gr.Dataframe(
            headers=headers, datatype=["number"] + ["str"] * (len(headers) - 1),
            value=[], interactive=False, label="검출 후보", elem_id="predictions",
            max_height=192, column_widths=widths, buttons=[],
        )
        gr.Markdown(
            "Confidence는 품목 일치 확률을 보장하지 않습니다. "
            "이 시연 결과는 실제 복약 판단에 사용할 수 없습니다.",
            elem_id="caution",
        )
        outputs = [preview, table, metrics, status]
        detect.click(run_detection, [image, threshold], outputs, api_name="detect",
                     api_visibility="undocumented", **ordered)
        for event in (image.upload, image.clear):
            event(clear_result, outputs=outputs, api_visibility="private", **ordered)
        clear.click(reset, outputs=[image, threshold, *outputs],
                    api_name="reset", api_visibility="undocumented", **ordered)
    return app.queue(default_concurrency_limit=1)


def launch(package, port, *, device="auto", metadata=None, background=False):
    # 외부 호출을 막고 시스템 글꼴만 사용합니다.
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import gradio as gr
    from starlette.middleware import Middleware

    detector, draw = load_detector(package, device)
    codes = read_model_codes(package / "models/class_map.csv", detector.codes)
    paths = default_metadata(package) if metadata is None else metadata
    for path in paths:
        LOGGER.info("품목명 메타데이터: %s", path.name)
    product_names = collect_product_names(codes, paths)
    app = build_app(detector, draw, product_names)
    theme = gr.themes.Soft(
        primary_hue="teal", neutral_hue="slate",
        font=["Malgun Gothic", "Segoe UI", "sans-serif"],
        font_mono=["Consolas", "monospace"],
    )
    app.launch(
        server_name="127.0.0.1", server_port=port, share=False, inbrowser=False,
        theme=theme, css=CSS, max_file_size="20mb", enable_monitoring=False,
        footer_links=[], prevent_thread_lock=background,
        app_kwargs={"middleware": [Middleware(CompleteUpload)]},
    )
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="팀 final_43 패키지 폴더")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto",
                        help="추론 장치 (auto는 CUDA → MPS → CPU 순서)")
    parser.add_argument("--metadata", type=Path, action="append",
                        help="로컬 팀 COCO JSON 또는 AI Hub 라벨 tar; 여러 번 지정 가능")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        launch(args.package, args.port, device=args.device, metadata=args.metadata)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        parser.exit(1, f"실행 오류: {error}\n")


if __name__ == "__main__":
    main()
