# LLM Explainer: Qwen, DeepSeek, GLM, Kimi

**Open the site: [English](https://gibeomshin.github.io/llm-architecture-explainer/#en) | [中文](https://gibeomshin.github.io/llm-architecture-explainer/#zh)**

An interactive page that shows, step by step, how a language model computes the next word, and how the designs of Qwen3.5, Qwen4, DeepSeek-V4.1, GLM-5.3 and Kimi K3.1 differ.

## Files

Open `index.html`. English at `#en`, Chinese at `#zh`. Everything it needs is in this folder, so it can be hosted as is.

| File | What it is |
|---|---|
| `index.html` | the page, built from `src/` |
| `real.js`, `real-qwen9.js`, `real-qwen4.js` | values recorded from the released Qwen3.5-4B, Qwen3.5-9B and Qwen4-35B-A3B (six prompts each) |
| `src/models.js` | the six released models: matrix shapes, facts, explanations, comparison table |
| `src/record.py`, `src/record_qwen9.py`, `src/record_qwen4.py` | the recording scripts. The last two read one layer at a time from Hugging Face, so 16 GB of memory is enough |
| `src/picture.js` | the big block picture of the miniature and the block diagram of each released model |
| `src/engine.js`, `src/model.js` | the Qwen3.5 miniature: forward pass, following transformers' `modeling_qwen3_5.py`, and its 16,036 weights (shared by the 4B and 9B buttons), trained by `src/train_mini.py` |
| `src/engine4.js`, `src/minis.js` | the Qwen4, GLM-5.3, DeepSeek-V4.1 and Kimi K3.1 miniatures: forward pass and weights |
| `src/train_minis.py`, `src/export_minis.py`, `src/check_minis.py` | train them, write the weights, compare the JavaScript with PyTorch and transformers |
| `src/check_kimi.py` | compares the Kimi miniature with the modeling code published for Kimi K3 (memory kernel and search index excepted) |
| `src/designs.js`, `src/detail4.js` | what differs between the five designs: explanations, sizes, extra calculation steps |
| `src/text.js` | the other English and Chinese text |
| `src/ui.js`, `src/recorded.js`, `src/tower.js`, `src/page.html` | step-by-step view, recorded view, 3D view, layout |
| `lib/`, `fonts/` | three.js r158 (MIT), Inter and Space Grotesk (OFL) |

Rebuild after editing: `cd src && python3 build.py`

The step-by-step matrices show the numbers of the chosen miniature, never those of the released model. Each miniature copies the first four layers of its design at a small size. Recorded values exist for the three Qwen models. Qwen3.5-4B and 9B share one miniature because their structure is the same. DeepSeek-V4.1-Flash-1214, GLM-5.3-Flash and Kimi-K3.1-Pro show structure only, read from their published weight file headers and code.

`record_qwen4.py` takes a folder with the model's config.json and tokenizer.json, a JSON of tensor offsets read from the safetensors headers (name to dtype, shape, data_offsets, file, base), and the output path.
