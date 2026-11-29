# Weights in this repository

GitHub does not accept files over 100 MB, so each weights file (about 568 MB) is stored here in 7 parts (`.part00` to `.part06`). Rejoin them with one command, inside this folder:

```
python join_weights.py
```
(or on Mac/Linux: `cat M7_deberta_kev_D1_s46_best.pt.part* > M7_deberta_kev_D1_s46_best.pt`). The script also checks the SHA-256 of the rejoined file.

| File | Run | Validation | Use |
|---|---|---|---|
| `M7_deberta_kev_D1_s46_best.pt` | Knowledge + evidence, D1, seed 46 | accuracy 59.12, Good Fit recall 59.52, Good Fit precision 48.31, macro-F1 53.23, Potential recall 27.89 (best epoch 3) | **Approved model**; passes the selection rule on its own (scores above the 8-seed mean 57.23 / 39.45, as for any single chosen seed) |
| `M7_deberta_kev_D1_s44_best.pt` | Knowledge + evidence, D1, seed 44 | accuracy 57.66, Good Fit recall 49.48, Good Fit precision 50.53, macro-F1 52.64 (best epoch 5) | The seed closest to the 8-seed mean, for reference |

SHA-256 after rejoining:
- `M7_deberta_kev_D1_s46_best.pt` 4a3bdaf3696209d8ce82a9ff94e82c1749168f8f5192dacba02150f768c5d512
- `M7_deberta_kev_D1_s44_best.pt` 2a45a75271466eacbee8f47dd196ea54cc0dd6af98b013e9a936244054bf0f2f

**Format and loading.** PyTorch `state_dict` for `DebertaV2ForSequenceClassification` from `microsoft/deberta-v3-small`, 3 labels (0 No Fit, 1 Potential Fit, 2 Good Fit), max length 512:

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-small")
model = AutoModelForSequenceClassification.from_pretrained("microsoft/deberta-v3-small", num_labels=3)
model.load_state_dict(torch.load("M7_deberta_kev_D1_s46_best.pt", map_location="cpu"))
model.eval()
```
The input must be built as in training: the Knowledge v1 line plus B4 evidence selection (`code/c_stage2_deberta_gpu.py`).

The weights of all 22 runs are listed in `../WEIGHTS.md`; each run's config, epoch log and validation outputs are in `../runs/`.
