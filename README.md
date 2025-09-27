## Vision-Language Model (VLM) - Image/Text to Text

This project provides a minimal, trainable Vision-Language Model in PyTorch with two modes:

- Train a compact encoder-decoder model from scratch
- Fine-tune a pretrained Hugging Face VLM (e.g., BLIP2)

The model accepts either an image or text and generates text outputs.

### Files
- `processor.py`: Image preprocessing (resize, normalize) and text tokenization (tiktoken/GPT2-BPE).
- `vlm.py`: Transformer-based encoder-decoder. Vision encoder (ViT-like), text decoder.
- `train.py`: Training loop with teacher forcing, AMP, and gradient clipping.
- `main.py`: CLI for dataset loading, training config, and choosing scratch vs pretrained.
- `requirements.txt`: Dependencies for Colab or local.

### Quickstart
Create environment and install requirements:

```bash
py -m pip install -r requirements.txt
```

Train from scratch on a small dataset (Flickr8k):

```bash
py main.py --mode scratch --dataset lambdalabs/pokemon-blip-captions --epochs 1 --batch_size 16 --text_context 64 --image_size 224
```

Fine-tune a pretrained VLM (choose a smaller model for Colab, e.g., `Salesforce/blip-image-captioning-base`):

```bash
py main.py --mode pretrained --hf_model Salesforce/blip-image-captioning-base --dataset nlphuji/flickr8k --epochs 1 --batch_size 8
```

Note: The default `Salesforce/blip2-opt-2.7b` is large; use a smaller checkpoint on Colab.

### Dataset
The default is `nlphuji/flickr8k`. It’s small and suitable for demos. The script assumes a field named `caption` or falls back to `text`.

### Inference (scratch model)
After training, for a quick greedy decode:

```python
import torch
from processor import VLMProcessor, ProcessorConfig
from vlm import SimpleVLM

processor = VLMProcessor(ProcessorConfig())
model = SimpleVLM(vocab_size=processor.config.eos_token_id+1)
model.load_state_dict(torch.load('checkpoint.pt'))
model.eval()

inputs = processor.process(image='path/to/image.jpg')
pix = inputs['pixel_values'].unsqueeze(0)
ids = torch.tensor([[processor.config.bos_token_id]])
for _ in range(32):
    logits = model(decoder_input_ids=ids, pixel_values=pix)
    next_id = logits[:, -1].argmax(-1, keepdim=True)
    ids = torch.cat([ids, next_id], dim=1)
```

### Tips for Colab
- Prefer `--mode pretrained --hf_model Salesforce/blip-image-captioning-base` for quick runs.
- Lower `--batch_size` and `--text_context` if you hit memory limits.
- Use GPU runtime.

### License
MIT


