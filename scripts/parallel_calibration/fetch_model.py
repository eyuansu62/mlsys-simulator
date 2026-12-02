"""Download only public model data to the dedicated experiment directory."""
import json
from pathlib import Path
import os
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
from huggingface_hub import snapshot_download

root = Path('/work/models')
root.mkdir(exist_ok=True)
for name, revision in [('Qwen3-0.6B', 'main'), ('Qwen3-4B', '1cfa9a7208912126459214e8b04321603b3df60c')]:
    result = snapshot_download('Qwen/' + name, revision=revision, local_dir=root/name,
                               allow_patterns=['*.json', '*.safetensors', '*.txt', 'LICENSE'], max_workers=3)
    print(json.dumps({'model': name, 'path': str(result)}), flush=True)
