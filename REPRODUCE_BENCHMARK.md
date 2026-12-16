# Reproduce the public-data CPU benchmark

For a local, noncommercial benchmark. Data and weights are not committed. Allow approximately 2 GiB of disk for inputs and generated SQLite files, in addition to your Python environment. Run from the repository root using Python 3.12. The corpus prefix is approximately 768 MiB.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-benchmark.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
mkdir -p data/raw/finbert
curl -fL -o data/raw/fpb.zip https://huggingface.co/datasets/takala/financial_phrasebank/resolve/8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964/data/FinancialPhraseBank-v1.0.zip
curl -fL -o data/raw/sentfin.csv https://raw.githubusercontent.com/pyRis/SEntFiN/eba43610fe3cb57a3e5773cd6c037da1f8992ad5/SEntFiN.csv
curl -fL --max-filesize 805306368 --range 0-805306367 -o data/raw/fnspid-768MiB.prefix https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/bf9189c41527198897d1af3e17b1a0095279fc45/Stock_news/nasdaq_exteral_data.csv
for file in config.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors; do
  curl -fL --max-filesize 500000000 -o "data/raw/finbert/$file" "https://huggingface.co/ProsusAI/finbert/resolve/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031/$file"
done
python -m pytest -q
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m src.benchmark \
  --phrasebank data/raw/fpb.zip --sentfin data/raw/sentfin.csv \
  --news data/raw/fnspid-768MiB.prefix --finbert data/raw/finbert \
  --test-size 1200 --limit 80000 --threads 4
```

Windows PowerShell: activate with `./.venv/Scripts/Activate.ps1`; use `curl.exe`, set `$env:HF_HUB_OFFLINE = '1'`, and put each Python command on a single line. The PyTorch CPU release wheel is for Linux/Windows; install the corresponding official CPU-compatible wheel on other platforms.

Verify SHA-256 checksums against [metrics.json](metrics.json). The FNSPID HTTP transfer must return HTTP 206 and 805,306,368 bytes; do not fall back to downloading the 23 GB source. The command writes a new run directory and exits on unexpected headers. Reuse already acquired inputs offline. For just classical sentiment, omit `--finbert`; for no large corpus, omit `--news`. A run without those flags makes no claims about them.

## Attribution and permissions

- Dong, Fan & Peng, [FNSPID (2024)](https://arxiv.org/abs/2402.06698), [source and CC BY-NC 4.0 terms](https://huggingface.co/datasets/Zihan1004/FNSPID).
- Malo et al., [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (CC BY-NC-SA 3.0); use the 75%-agreement subset for training and all 50%-agreement rows for the exact-overlap filter.
- Sinha, Kedas, Kumar & Malo, [SEntFiN 1.0](https://github.com/pyRis/SEntFiN), independent human-annotated headlines. The source repository supplies an MIT license; no third-party headline text is redistributed here.
- Araci, [ProsusAI FinBERT](https://huggingface.co/ProsusAI/finbert) (CC BY-NC-SA 4.0). Only author-published safetensors weights, loaded locally; no paid inference or dataset upload.
