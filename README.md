# CrossGate-VQA

**Cross-Modal Gated Attention for Cross-Domain Medical Visual Question Answering**

CrossGate-VQA is a dual-stream medical visual question answering model. It pairs a DenseNet-121 + ViT-B/16 image encoder with a BioClinicalBERT question encoder and fuses the two through a Cross-Modal Gated Attention (CMGA) module, which uses learned sigmoid gates to weight the visual and textual streams per sample. The model is trained and evaluated across three benchmarks spanning radiology, histopathology, and multi-organ imaging, and includes a protocol for measuring cross-domain transfer.

---

## Overview

- **Image encoder:** DenseNet-121 (1024-d global features) and ViT-B/16 (768-d patch features), combined by a learned softmax soft gate.
- **Text encoder:** BioClinicalBERT (`emilyalsentzer/Bio_ClinicalBERT`), [CLS] token projected to the fusion dimension.
- **Fusion (CMGA):** Bidirectional multi-head cross-attention with two parallel sigmoid gates (`g_img`, `g_txt`) that modulate each modality before combining.
- **Classifier:** Two-layer MLP over a unified 717-class answer vocabulary.
- **Parameters:** ~206.7M total.

Model classes in the code: `CrossModalGatedVQA` (full model) and `CrossModalGatedAttention` (the CMGA fusion module).

## Repository contents

```
CrossGate-VQA/
├── README.md
├── LICENSE.txt
├── requirements.txt
├── .gitignore
├── CrossDomain_MedVQA_Pipeline.ipynb      # model + all experiments (train, cross-domain, ablation, Grad-CAM)
├── CrossGate_VQA_Paper_Statistics.ipynb   # confidence intervals, baselines, McNemar test
└── CrossGate_VQA_Figures.ipynb            # regenerates the six paper figures (300 DPI)
```

The project is delivered as three Colab notebooks. The pipeline notebook builds the datasets, trains the model, and runs every experiment, writing predictions and checkpoints to a results directory on Google Drive. The statistics and figures notebooks read those saved artifacts to reproduce the manuscript's numbers and plots.

**Pipeline notebook sections (run top to bottom):** environment setup and dataset download; data unification and EDA; PyTorch dataset and dataloaders; model construction (`CrossModalGatedVQA`, `CrossModalGatedAttention`); early viability gates; in-domain training; cross-domain (leave-one-dataset-out) evaluation; ablation studies; Grad-CAM++ explainability; statistical tests; LaTeX-ready output tables.


## Datasets

Trained and evaluated on three public Med-VQA datasets (a combined pool of ~50,000 question–answer pairs over 5,955 images):

| Dataset | Domain | Access |
|---|---|---|
| VQA-RAD | Radiology | https://osf.io/89kps/ |
| SLAKE | Multi-organ, multi-modality | https://www.med-vqa.com/slake/ |
| PathVQA | Histopathology | https://github.com/UCSD-AI4H/PathVQA |

The datasets are **not** redistributed here. Download each from its source and point the notebook's `CONFIG` paths at your local/Drive copies.

## Results (combined test set)

| Setting | Accuracy |
|---|---|
| Combined (all three datasets) | 72.51% |
| CMGA vs. simple concatenation | +3.01 pp |
| Cross-domain: unseen VQA-RAD (trained on PathVQA + SLAKE) | 40.64% (52.92% in-domain) |
| Image-only ablation | 29.11% |
| Text-only ablation | 56.12% |

Confidence intervals (Wilson and bootstrap), majority-class baselines, and the McNemar significance test are computed in `CrossGate_VQA_Paper_Statistics.ipynb`. Use the figures that notebook prints so the repository, the manuscript, and the statistics agree. Grad-CAM++ visualizations of the image stream are produced by the pipeline notebook.


## Running the code

The notebook is written for Google Colab with a GPU runtime (developed on an NVIDIA A100).

1. Open `CrossDomain_MedVQA_Pipeline.ipynb` in Colab and select a GPU runtime.
2. Run the setup section to install dependencies and mount Google Drive.
3. Set the dataset paths in the `CONFIG` dictionary to your copies of VQA-RAD, SLAKE, and PathVQA.
4. Run the cells top to bottom. Training checkpoints (including `best_model_combined.pt`) are written to the results directory defined in `CONFIG`.

To evaluate without retraining, run the setup, data, and model sections, then load the saved checkpoint (`ckpt['model_state_dict']`) and run the evaluation section.


After training, run `CrossGate_VQA_Paper_Statistics.ipynb` and `CrossGate_VQA_Figures.ipynb` (each mounts Drive and reads the saved `unified_predictions.csv`, checkpoints, and logs) to regenerate the manuscript's statistics and figures.

## Citation

If you use this software, please cite:

```bibtex
@article{dubey2026crossgatevqa,
  title   = {CrossGate-VQA: Cross-Modal Gated Attention for Cross-Domain Medical Visual Question Answering},
  author  = {Dubey, Gaurav},
  journal = {SoftwareX},
  year    = {2026},
  note    = {Under review}
}
```

## License

Released under the MIT License. See [LICENSE.txt](LICENSE.txt).

## Contact

Gaurav Dubey — Department of Computer Science, KIET Group of Institutions, Ghaziabad, India
gaurav.dubey@kiet.edu
