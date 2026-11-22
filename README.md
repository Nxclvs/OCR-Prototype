# OCR-Prototype

A small proof of concept for **redundancy-based document extraction**: one LLM extracts structured data from a scanned form, a second, independent model checks the result against the original image.

This prototype was the starting point for the larger framework in [llm-redundant-document-validation](https://github.com/Nxclvs/llm-redundant-document-validation).

## How it works

1. **Extraction (GPT-4o):** The form image (`Urlaubsantrag-Vorlage.png`, a sample leave request) is sent to GPT-4o, which returns all fields as JSON, including empty fields and checked boxes.
2. **Validation (Pixtral Large / Mistral):** The extracted JSON and the same image are passed to Pixtral, which compares each field with the visible content and returns `valid` / `invalid` together with a list of deviations.
3. **Result:** Both outputs and their response times are written to `ergebnisse.json`.

```
image ──► GPT-4o (extract) ──► JSON ──► Pixtral (validate vs. image) ──► status + deviations
```

Using two models from different providers reduces the risk that a single model's error goes unnoticed.

## Setup

Requirements: Python 3.10+, an OpenAI API key and a Mistral API key.

```bash
pip install openai mistralai
```

Create a `localconfig.py` next to `ocr.py` (it is git-ignored):

```python
config = {
    "gpt": "<your-openai-api-key>",
    "mistral": "<your-mistral-api-key>",
}
```

Run:

```bash
python ocr.py
```

## Example output

See [`ergebnisse.json`](ergebnisse.json): GPT-4o extracted all fields of the sample form, and Pixtral confirmed them with status `valid` (about 5 s for extraction, 2.5 s for validation).

## Status

Prototype / experiment, not intended for production use.
