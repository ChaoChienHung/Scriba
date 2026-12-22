# Recognition

Turns one image into text.

- **Input**: `{"image": "<path>"}`, a path the running machine can open.
- **Output**: `{"text": "..."}`.
- **Judged by**: CER.

| Family | Description |
| --- | --- |
| [`TrOCR/`](TrOCR/README.md) | Microsoft's encoder-decoder OCR model; the main training target |
| [`Donut/`](Donut/README.md) | NAVER Clova's OCR-free document understanding model |
