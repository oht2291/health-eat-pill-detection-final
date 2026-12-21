"""Gradio 선택 기능. 로컬에서만 실행한다."""
from functools import lru_cache
from .predict import PillDetector, draw


@lru_cache(maxsize=1)
def detector(device):
    return PillDetector(device=device)


def preview(image, threshold=.25, device='auto'):
    if image is None:
        return None, []
    rows = detector(device).predict(image, threshold)
    return draw(image, rows), rows


def main():
    import argparse
    import gradio as gr
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    def show(image, threshold):
        return preview(image, threshold, args.device)
    gr.Interface(fn=show, inputs=[gr.Image(type='pil', label='사진'), gr.Slider(0,1,value=.25,step=.01,label='표시할 최소 신뢰도')],
                 outputs=[gr.Image(label='탐지 후보'), gr.JSON(label='약 코드 · 신뢰도 · 좌상단 x, y, 폭, 높이')],
                 title='43번 모델로 실생활 사진 살펴보기',
                 description='학습하지 않은 물체도 높은 점수로 표시될 수 있습니다. 연구용 시연이며 복용 여부를 판단할 수 없습니다.').launch(
                     server_name='127.0.0.1', share=False)


if __name__ == '__main__':
    main()
