"""hf_download.py <repo> <dest_dir> - download a Hugging Face model's weights, config and tokenizer files (resumable).
Installs huggingface_hub with pip if it is missing."""
import subprocess
import sys

try:
    from huggingface_hub import snapshot_download
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', '--disable-pip-version-check', 'huggingface_hub'])
    from huggingface_hub import snapshot_download

repo, dest = sys.argv[1], sys.argv[2]
p = snapshot_download(repo, local_dir=dest, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja', '*.model'])
print(f'downloaded {repo} -> {p}')
