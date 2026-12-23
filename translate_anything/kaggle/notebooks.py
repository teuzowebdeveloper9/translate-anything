"""Gera os notebooks .ipynb enviados ao Kaggle."""
import json
from pathlib import Path

from translate_anything.config import HOME

HERE = HOME / "notebooks"


def _write(path: Path, cells: list[str]) -> Path:
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                     "language_info": {"name": "python"}},
        "cells": [{"cell_type": "code", "id": f"c{i}", "metadata": {}, "execution_count": None,
                   "outputs": [], "source": c.strip() + "\n"} for i, c in enumerate(cells)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=1))
    return path


def model_notebook(hf_model: str, revision: str, prefix: str, example: str) -> Path:
    """Converte Hugging Face -> CTranslate2 FP16. Roda em CPU: não gasta cota de GPU."""
    return _write(HERE / "model.ipynb", [
        "!pip install -q ctranslate2 sentencepiece sacremoses 2>&1 | tail -2",
        f"""
import os, shutil, ctranslate2, transformers
from huggingface_hub import snapshot_download
print('[ta] ct2', ctranslate2.__version__, 'transformers', transformers.__version__)
from huggingface_hub import list_repo_files
safe = 'model.safetensors' in list_repo_files({hf_model!r}, revision={revision!r})
src = snapshot_download({hf_model!r}, revision={revision!r}, local_dir='/tmp/hf',
                        ignore_patterns=['*.h5', '*.zip', '*.msgpack', '*.ot'] + (['pytorch_model.bin'] if safe else []))
conv = ctranslate2.converters.TransformersConverter(src, copy_files=['source.spm', 'target.spm'])
conv.convert('/kaggle/working/model_ct2', quantization='float16', force=True)
print('[ta] modelo convertido', os.listdir('/kaggle/working/model_ct2'))
""",
        f"""
import ctranslate2, sentencepiece as spm
d = '/kaggle/working/model_ct2'
t = ctranslate2.Translator(d, device='cpu', compute_type='int8')
s, g = spm.SentencePieceProcessor(d + '/source.spm'), spm.SentencePieceProcessor(d + '/target.spm')
r = t.translate_batch([{[prefix] if prefix else []!r} + s.encode({example!r}, out_type=str) + ['</s>']])
print('[ta] teste:', g.decode(r[0].hypotheses[0]))
"""])


def translate_notebook(versions: dict[str, str], tesseract: str) -> Path:
    """Instala dependências fixadas, descompacta o código e executa o pipeline."""
    pins = " ".join(f"{k}=={v}" for k, v in versions.items())
    return _write(HERE / "translate.ipynb", [
        f"!pip install -q {pins} nvidia-cublas-cu12 2>&1 | grep -v 'dependency resolver' | tail -3\n"
        f"!apt-get -qq update && apt-get -qq install -y tesseract-ocr tesseract-ocr-{tesseract} > /dev/null 2>&1; which tesseract\n"
        "!nvidia-smi -L",
        """
import glob, os, shutil, subprocess, sys, zipfile
find = lambda name: next(iter(sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True))), None)
work, out = '/tmp/app', '/kaggle/working'
os.makedirs(work, exist_ok=True)
zipfile.ZipFile(find('app.bin')).extractall(work)
if find('checkpoint.sqlite'):
    shutil.copy(find('checkpoint.sqlite'), out + '/checkpoint.sqlite')
# o CTranslate2 usa CUDA 12; a imagem do Kaggle pode trazer outra versão
libs = sorted({os.path.dirname(p) for p in glob.glob('/usr/local/lib/python3*/dist-packages/nvidia/*/lib/*.so*')})
env = {**os.environ, 'LD_LIBRARY_PATH': ':'.join([d for d in libs if 'cublas' in d] + [os.environ.get('LD_LIBRARY_PATH', '')])}
r = subprocess.run([sys.executable, '-W', 'ignore', '-u', '-m', 'translate_anything.pipeline', '--config', work + '/job.json',
                    '--input', os.path.dirname(find('f0.bin')), '--model', os.path.dirname(find('model.bin')), '--out', out], cwd=work, env=env)
if r.returncode:
    raise SystemExit(f'pipeline terminou com código {r.returncode}')
"""])
