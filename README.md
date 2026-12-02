# English-to-Arabic Neural Machine Translation (LSTM Seq2Seq)

A learning-focused English → Arabic Neural Machine Translation prototype built with PyTorch using an LSTM Encoder–Decoder.

**Status:** Baseline Seq2Seq implementation. Attention was planned as a future extension and is not included. The original experiment used a small 1,000-pair OPUS-100 subset, so this is an educational prototype, not a production translation system.

## Architecture

```text
English sentence
      |
Embedding + LSTM Encoder
      |
Final hidden state + cell state
      |
Embedding + LSTM Decoder + Linear
      |
Arabic token sequence
```

The decoder generates one token at a time. Teacher forcing can provide the correct previous target token during training; inference uses greedy decoding.

## Dataset

- Hugging Face dataset: [Helsinki-NLP/opus-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100)
- Configuration: `ar-en`
- Translation direction: English → Arabic
- Initial learning/debugging subset: `train[:1000]`

For a valid final experiment, create separate train/validation/test splits and build vocabularies from the training split only. Do not report evaluation on training examples as test performance.

## Repository structure

```text
seq2seq-nmt/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── src/
│   ├── __init__.py
│   └── seq2seq.py
├── notebooks/
│   └── README.md
└── outputs/
    └── .gitkeep
```

## Setup

Python 3.10+ is recommended.

```bash
git clone <YOUR_REPOSITORY_URL>
cd seq2seq-nmt
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

In Google Colab:

```python
!pip install torch datasets sacrebleu
```

## Main components

`src/seq2seq.py` contains:
- English and Arabic text cleaning
- whitespace tokenization
- separate source/target vocabulary builders
- `<PAD>`, `<UNK>`, `<SOS>`, `<EOS>` special tokens
- sentence encoding and decoding
- PyTorch Dataset and dynamic-padding collate function
- LSTM Encoder and Decoder
- Seq2Seq model with teacher forcing
- greedy sentence translation

## Initial experiment settings

| Setting | Value |
|---|---:|
| Embedding dimension | 256 |
| LSTM hidden dimension | 512 |
| LSTM layers | 1 |
| Direction | Unidirectional |
| Batch size | 32 |
| Teacher forcing ratio | 0.5 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Gradient clipping | 1.0 |

These are learning-experiment settings, not tuned hyperparameters.

## Evaluation

SacreBLEU can be used to calculate corpus BLEU:

```python
import sacrebleu

references = ["أنا أحب تعلم الآلة"]
predictions = ["أنا أحب تعلم البرمجة"]

score = sacrebleu.corpus_bleu(predictions, [references])
print(score.score)
```

BLEU measures n-gram overlap; it does not fully measure semantic correctness. Use a held-out test set and document the evaluation setup.

## Limitations and next steps

- The initial 1,000-example subset is too small for strong translation quality.
- Word-level tokenization has out-of-vocabulary and morphology limitations, especially for Arabic.
- The baseline compresses the source into the final encoder hidden/cell states; long sentences may lose information.
- Greedy decoding can miss better sequences.
- Attention is not implemented in this baseline.
- A reproducible train/validation/test pipeline, checkpointing, and validation-based model selection are future improvements.

Possible extensions: Bahdanau/Luong Attention, SentencePiece/BPE, beam search, larger data, validation/early stopping, and comparison against stronger baselines.
