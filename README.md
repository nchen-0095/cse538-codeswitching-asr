# Code-Switching Speech Recognition Using Whisper

**CSE 538 — Natural Language Processing | Stony Brook University | Spring 2026**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nchen-0095/cse538-codeswitching-asr/blob/main/CSE538_ASR_Project_Final.ipynb)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)

This project evaluates OpenAI's Whisper speech recognition model on code-switching speech — audio where speakers mix two languages in the same sentence. We test three language pair comparisons (Mandarin-English, Korean-English, and Korean-Chinese), run four experimental conditions per sample, classify the types of errors Whisper makes, and test three lightweight improvements without modifying model weights. All evaluation is zero-shot and inference-only. Inspired by SwitchLingua (Xie et al., NeurIPS 2025).

---

## 1. Original Source / Code Base

| Source | URL |
|--------|-----|
| Whisper model (openai/whisper-medium) | https://huggingface.co/openai/whisper-medium |
| ASCEND dataset (Mandarin-English CS) | https://huggingface.co/datasets/CAiRE/ASCEND |
| Zeroth Korean dataset | https://huggingface.co/datasets/Bingsu/zeroth-korean |
| SwitchLingua paper (NeurIPS 2025) | https://arxiv.org/abs/2506.00087 |
| SwitchLingua GitHub | https://github.com/Shelton1013/SwitchLingua |
| HuggingFace transformers | https://github.com/huggingface/transformers |
| jiwer (WER/CER scoring) | https://github.com/jitsi/jiwer |
| sentence-transformers (SAER) | https://www.sbert.net |

---

## 2. Files Modified and Functions

All code lives in one notebook: `CSE538_ASR_Project_Final.ipynb`

| Section | Cell | Function(s) | Description |
|---------|------|-------------|-------------|
| 2 | 6 | `is_code_switched()` | Filters ASCEND to genuine CS samples — requires both Chinese characters and a 2+ character English word. Without this, 71.7% of ASCEND is monolingual Chinese. |
| 4 | 12 | `transcribe()` | Core Whisper inference wrapper. The `language=` argument drives all four experimental conditions. |
| 5 | 18 | `normalize_zh()`, `normalize_ko()` | Strips punctuation, lowercases, inserts spaces around CJK characters for jiwer tokenization. |
| 5 | 19 | `compute_metrics()`, `compute_per_sample_wer()` | Corpus-level and per-sample WER/CER. |
| 6 | 21 | `has_english()`, `has_chinese()`, `has_korean()`, `count_english_words()`, `count_chinese_chars()`, `count_korean_chars()` | Script detection via Unicode ranges. |
| 6 | 21 | `classify_zh_en_error()`, `classify_ko_error()` | Error taxonomy: dropout, EN→ZH translation, Korean hallucination, substitution, correct. |
| 6 | 22 | `english_retention_rate()`, `count_switch_points()`, `cs_density()` | CS-specific metrics not captured by WER. |
| 7a | 25 | `transcribe_with_prompt()` | Prompt injection via direct `WhisperForConditionalGeneration.generate()`. |
| 7b | 28 | `transcribe_no_repeat()`, `is_looping()` | Repetition penalty + hallucination loop detector. |
| 7c | 30 | `split_and_transcribe()` | Audio segment splicing at silence boundaries using librosa. |
| 7e | 36 | `text_to_audio_array()` | gTTS synthesis for Korean-Chinese mixed sentence generation. |
| 7f | 40 | `semantic_sim()`, `saer()` | Semantic-Aware Error Rate using multilingual sentence embeddings. |
| 10 | 59 | `demo()`, `run_all_demos()`, `run_single_demo()`, `run_dataset_demo()` | Interactive demo for custom audio input. |

---

## 3. Commands to Run Baseline and All Systems

### Google Colab (recommended — T4 GPU free tier)

```
Step 1: Go to https://colab.research.google.com
Step 2: File → Upload notebook → CSE538_ASR_Project_Final.ipynb
Step 3: Runtime → Change runtime type → T4 GPU
Step 4: Runtime → Run all
```

Full run: ~20 minutes on T4. Quick test: set `N = 10` in Cells 14 and 16 first.

### Local

```bash
git clone https://github.com/nchen-0095/cse538-codeswitching-asr
cd cse538-codeswitching-asr
pip install torch transformers datasets jiwer librosa soundfile gtts sentence-transformers numpy pandas matplotlib
jupyter notebook CSE538_ASR_Project_Final.ipynb
```

### Individual systems

```
Baseline — ASCEND (ZH-EN):
  Run Cell 14
  4 conditions: baseline, lang=zh, lang=en, lang=ko cross probe
  Output: df_zh_en DataFrame

Baseline — Zeroth Korean:
  Run Cell 16
  4 conditions: baseline, lang=ko, lang=en, lang=zh cross probe
  Output: df_ko_en DataFrame

WER and CER:
  Run Cell 19 — requires Cells 14, 16, 18

Error analysis:
  Run Cells 21 and 22 — requires Cells 14, 16, 19

Improvement A — Prompt injection:
  Run Cell 25
  Command: transcribe_with_prompt(audio, sr, prompt=ZH_EN_PROMPT)

Improvement B — Repetition penalty:
  Run Cell 28
  Command: transcribe_no_repeat(audio, sr, language='zh')

Improvement C — Audio segment splicing:
  Run Cell 30
  Command: split_and_transcribe(audio, sr)

Synthetic KO-ZH (Section 7e):
  Run Cells 36 and 37

SAER metric (Section 7f):
  Run Cells 39, 40, 41

All 8 figures (Section 8):
  Run Cell 46 then Cells 47-54
  Cell 53 (fig7) requires Section 7e first
  Cell 54 (fig8) requires Section 7f first

Export CSVs (Section 9):
  Run Cell 56

Demo (Section 10):
  Upload 9 audio files to Colab, then run Cell 62
  run_all_demos()                  — all 9 uploaded files
  run_single_demo('filename.mp3')  — one specific file
  run_dataset_demo()               — ASCEND sample, no upload needed
```

---

## 4. Trained Models

**No models were trained.** This is a zero-shot, inference-only project.

- **Model:** `openai/whisper-medium` — 244M parameters, 99 languages
- **Source:** https://huggingface.co/openai/whisper-medium
- **Loaded via:** `pipeline('automatic-speech-recognition', model='openai/whisper-medium')`
- No fine-tuning, LoRA, or gradient computation at any point.

For Section 7a, `WhisperForConditionalGeneration` is loaded from the same checkpoint — weights are identical, only the decoder input changes.

For Section 7f, `paraphrase-multilingual-MiniLM-L12-v2` is loaded from sentence-transformers for semantic similarity computation.

---

## 5. Prompts

All prompts are also available in [`prompts.txt`](prompts.txt) in this repository.

**Prompt used in Section 7a — Initial Prompt Injection:**

```
以下是普通话和英语混合的对话。 The following contains Mandarin and English.
```

Passed as `initial_prompt` to the Whisper decoder before transcription. Result: WER improved 38.3% on 10-sample subset (1.4286 → 0.8810), but gain came from Whisper switching to translation mode rather than genuine CS improvement.

**Prompt used in Section 7e — Synthetic KO-ZH Generation:**

```
Generate 10 realistic Korean-Chinese code-switching sentences.
Rules: each sentence must contain both Korean (Hangul) and Chinese (Hanzi),
switches at natural boundaries, topics from daily life.
Follow syntactic, semantic, and sociolinguistic constraints.
```

---

## 6. Software Requirements

```
torch>=2.0
transformers>=4.36
datasets>=2.14
jiwer>=3.0
librosa>=0.10
soundfile>=0.12
gtts>=2.4
sentence-transformers>=2.6
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
```

All packages install automatically from Cell 2 of the notebook when running in Colab.

**Hardware:** NVIDIA GPU strongly recommended. Tested on Google Colab T4 (16GB VRAM). CPU works but ~10x slower.
**Python:** 3.10+

---

## Repository Structure

```
cse538-codeswitching-asr/
├── CSE538_ASR_Project_Final.ipynb   ← main notebook — run this
├── README.md                         ← this file
├── prompts.txt                       ← all prompts used in the project
├── results/
│   ├── ascend_results.csv            ← per-sample ASCEND results + error labels
│   ├── korean_results.csv            ← per-sample Korean results + CJK flags
│   ├── ko_zh_synthetic_results.csv   ← synthetic KO-ZH evaluation
│   └── summary_metrics.csv           ← aggregate WER/CER table
├── figures/
│   ├── fig1_wer_cer.png              ← WER/CER bar chart, all conditions
│   ├── fig2_error_types.png          ← error taxonomy breakdown
│   ├── fig3_cjk_confusion.png        ← Korean-Chinese script confusion
│   ├── fig4_wer_distribution.png     ← per-sample WER histograms
│   ├── fig5_english_retention.png    ← English word retention rate
│   ├── fig6_switch_complexity.png    ← CS density and switch points vs WER
│   ├── fig7_synthetic_ko_zh.png      ← synthetic KO-ZH evaluation results
│   └── fig8_saer_comparison.png      ← WER vs SAER comparison
└── audio/                            ← demo recordings (not tracked by Git)
    ├── zh_en_sample1.mp3
    ├── zh_en_sample2.mp3
    ├── zh_en_sample3.mp3
    ├── zh_en_sample4.mp3
    ├── ko_control.mp3
    ├── ko_zh_sample1.mp3
    ├── ko_zh_sample2.mp3
    ├── ko_zh_sample3.mp3
    └── ko_hallucination_trigger.mp3
```

---

## Key Results

| Dataset | Condition | WER | CER |
|---------|-----------|-----|-----|
| ASCEND (ZH-EN) | Baseline | 0.7704 | 0.5684 |
| ASCEND (ZH-EN) | lang=zh correct hint | 0.8010 | 0.6297 |
| ASCEND (ZH-EN) | lang=en forced | 0.8342 | 0.6383 |
| ASCEND (ZH-EN) | lang=ko cross probe | 0.9592 | 0.8230 |
| Zeroth Korean | Baseline | 0.0646 | 0.0446 |
| Zeroth Korean | lang=ko correct hint | 0.0646 | 0.0446 |
| Zeroth Korean | lang=en forced | 1.2514 | 1.7316 |
| Zeroth Korean | lang=zh cross probe | 1.0097 | 1.2905 |

**Key findings:**
- 100% of Korean samples (30/30) produced Chinese output under `lang=zh`
- Correct language hint made ASCEND WER worse by 4% (0.7704 → 0.8010)
- Repetition penalty fixed 4/4 detected hallucination loops with no WER cost
- SAER (0.5428) lower than WER (0.7704) on baseline — Whisper translates, not fails

---

## Demo

Upload your 9 audio files to Colab, then run Cell 62:

```python
run_all_demos()                       # all 9 uploaded files
run_single_demo('zh_en_sample1.mp3')  # one specific file
run_dataset_demo()                    # no upload needed — uses ASCEND sample
```

**Audio files to record:**

| File | Say this |
|------|---------|
| `zh_en_sample1.mp3` | 我觉得 this is really important 对不对 |
| `zh_en_sample2.mp3` | i remember 在我本科的时候 |
| `zh_en_sample3.mp3` | and 我也很喜欢 outdoor 那些运动 |
| `zh_en_sample4.mp3` | 这个 idea 很好 对吧 |
| `ko_control.mp3` | 오늘 날씨가 정말 좋네요 |
| `ko_zh_sample1.mp3` | 오늘 날씨가 太好了 진짜 |
| `ko_zh_sample2.mp3` | 我今天 수업이 너무 많아서 累死了 |
| `ko_zh_sample3.mp3` | 이 음식 味道不错 맞지 |
| `ko_hallucination_trigger.mp3` | 회의가 너무 길었어요 |

---

## References

- Xie et al., "SwitchLingua," NeurIPS 2025 — https://arxiv.org/abs/2506.00087
- Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision," OpenAI 2022
- ASCEND: CAiRE Lab, HKUST
- Zeroth Korean: Bingsu (HuggingFace)

---

*CSE 538 · Stony Brook University · College of Engineering and Applied Sciences · Spring 2026*

---

## How to Replicate This Project From Scratch

This section walks through exactly how to reproduce every result in the notebook, from cloning the repo to running the demo.

### Step 1 — Clone the repository

```bash
git clone https://github.com/nchen-0095/cse538-codeswitching-asr.git
cd cse538-codeswitching-asr
```

### Step 2 — Open in Google Colab (recommended)

1. Go to [https://colab.research.google.com](https://colab.research.google.com)
2. Click **File → Upload notebook**
3. Select `CSE538_ASR_Project_Final.ipynb`
4. Click **Runtime → Change runtime type → T4 GPU**

> GPU is strongly recommended. All 240 Whisper inference calls take ~20 minutes on T4. On CPU it takes several hours.

### Step 3 — Run the notebook top to bottom

Click **Runtime → Run all**, or run each cell in order manually. Every section depends on variables from the cells above it — do not skip cells.

If you want a quick test before running the full pipeline, set `N = 10` in **Cell 14** and **Cell 16** before running. This reduces inference to ~5 minutes and gives you a representative sample of results.

### Step 4 — Datasets load automatically

No manual downloads needed. ASCEND and Zeroth Korean are pulled from HuggingFace automatically when Cells 5 and 8 run:

```python
ascend_raw   = load_dataset('CAiRE/ASCEND', split='train')
zeroth_ko    = load_dataset('Bingsu/zeroth-korean', split='test')
```

The first run may take 2-3 minutes to download. Subsequent runs use the cached version.

### Step 5 — Whisper model loads automatically

Cell 10 downloads `openai/whisper-medium` from HuggingFace (~1.5GB). This happens once and is cached for the session:

```python
asr = pipeline('automatic-speech-recognition', model='openai/whisper-medium', device=device)
```

### Step 6 — Run baseline evaluation

- **Cell 14** — runs Whisper on 30 ASCEND samples under 4 conditions (baseline, lang=zh, lang=en, lang=ko cross probe)
- **Cell 16** — runs Whisper on 30 Zeroth Korean samples under 4 conditions
- **Cell 19** — computes WER and CER for all conditions

After Cell 19 you will have the full results table matching the numbers in the paper.

### Step 7 — Run improvement techniques

Run these cells in order after the baseline cells:

| Technique | Cell | What it does |
|-----------|------|--------------|
| Prompt injection | 25 | Tests bilingual context prompt on 10 ASCEND samples |
| Repetition penalty | 28 | Tests `no_repeat_ngram_size=3` on 30 Korean samples |
| Audio segment splicing | 30 | Tests silence-boundary splitting on 10 ASCEND samples |
| Synthetic KO-ZH data | 36, 37 | Generates 10 KO-ZH sentences via gTTS and runs Whisper |
| SAER metric | 39, 40, 41 | Loads sentence embedder and computes SAER for all conditions |

### Step 8 — Generate all 8 figures

Run **Cell 46** first (shared style settings), then **Cells 47-54** in order.

> **Note:** Cell 53 (fig7) requires Section 7e to have run first. Cell 54 (fig8) requires Section 7f to have run first.

Figures save as PNG files in the current working directory:

```
fig1_wer_cer.png
fig2_error_types.png
fig3_cjk_confusion.png
fig4_wer_distribution.png
fig5_english_retention.png
fig6_switch_complexity.png
fig7_synthetic_ko_zh.png
fig8_saer_comparison.png
```

### Step 9 — Export results to CSV

Run **Cell 56**. This saves four CSV files:

```
ascend_results.csv           — per-sample ASCEND transcriptions + error labels
korean_results.csv           — per-sample Korean transcriptions + CJK confusion flags
ko_zh_synthetic_results.csv  — synthetic KO-ZH evaluation
summary_metrics.csv          — aggregate WER/CER table
```

### Step 10 — Run the demo on your own audio

Upload your audio files to Colab using the **folder icon** on the left sidebar, then run **Cell 62**:

```python
run_all_demos()                       # runs all 9 uploaded files
run_single_demo('zh_en_sample1.mp3')  # runs one specific file
run_dataset_demo()                    # uses ASCEND sample if nothing uploaded
```

Each call plays the audio, runs all four Whisper conditions, and prints the transcription and detected scripts for each condition.

> If you have not recorded the audio files yet, `run_dataset_demo()` works immediately with no upload — it pulls a sample directly from the ASCEND dataset.

### Expected output after full run

```
ASCEND baseline WER:    0.7704
ASCEND lang=zh WER:     0.8010   (+4.0% — worse than baseline)
ASCEND lang=en WER:     0.8342
ASCEND lang=ko WER:     0.9592

Korean baseline WER:    0.0646
Korean lang=ko WER:     0.0646   (identical)
Korean lang=en WER:     1.2514   (hallucination)
Korean lang=zh WER:     1.0097

ZH hint on KO audio → Chinese output: 30/30 (100%)
KO hint on ZH audio → Korean output:  28/30 (93%)

Baseline SAER: 0.5428  vs  WER: 0.7704
Repetition loops fixed: 4/4
```
