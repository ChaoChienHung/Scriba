"""Read one image with a pretrained or fine-tuned TrOCR model."""
from functools import lru_cache

from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


@lru_cache(maxsize=1)
def load(name):
    return TrOCRProcessor.from_pretrained(name), VisionEncoderDecoderModel.from_pretrained(name)


def run(request, inputs, params, context):
    # "run" in the pipeline picks weights trained here; otherwise "model" names a Hugging Face model.
    processor, model = load(str(params.get('weights') or params['model']))
    image = Image.open(request['image']).convert('RGB')
    pixel_values = processor(images=image, return_tensors='pt').pixel_values
    return {'text': processor.batch_decode(model.generate(pixel_values), skip_special_tokens=True)[0]}
