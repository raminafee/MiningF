# Boundary-Aware Multi-Granularity Chunk Aggregation for Arabic Document Clustering

This repository accompanies a research manuscript by **Rami H. Nafee** and **Wesam Ashour**, Department of Computer Engineering, Islamic University of Gaza, Palestine.

The study investigates how Arabic document clustering is affected by transformer input-length limitations, whitespace-defined word boundaries, and the aggregation of embeddings across different chunk sizes. The proposed approach uses a pretrained multilingual sentence encoder without additional model training.

## Overview

Long documents can exceed the input capacity of sentence embedding models. Truncation discards text, while fixed-size token windows may divide written words across adjacent chunks.

The proposed approach:

1. Tokenizes the document using the pretrained encoder's tokenizer.
2. Splits the document into chunks at whitespace-defined word boundaries using token budgets of 16, 32 and 64.
3. Encodes the chunks using `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
4. Mean-pools the chunk embeddings and L2-normalizes the resulting representation at each scale.
5. Averages the three scale representations with equal weights and L2-normalizes the final 384-dimensional document embedding.
6. Evaluates the embeddings using several clustering algorithms.

The approach preserves written-word boundaries during segmentation; it does not perform morphological segmentation. A separate round-trip audit examines changes in token IDs after decoding and re-tokenization.

## Repository contents

| File | Description |
| --- | --- |
| [Arabic_Document_Clustering (1).ipynb](Arabic_Document_Clustering%20%281%29.ipynb) | Initial Arabic document clustering experiments, including SANAD and KALIMAT, truncation, chunk aggregation and baseline comparisons. |
| [WATAN_2004_Clustering.ipynb](WATAN_2004_Clustering.ipynb) | Main experimental notebook, including Watan-2004 preparation, multi-corpus experiments, boundary-aware segmentation, multi-scale fusion, clustering evaluation and tokenization audits. |
| [Final_Paper_Results.zip](Final_Paper_Results.zip) | Archived experimental results accompanying the manuscript. |

## Datasets

The reported evaluation uses balanced samples from three Arabic news corpora:

| Corpus | Documents | Categories |
| --- | ---: | ---: |
| SANAD | 1,400 | 7 |
| Watan-2004 | 1,200 | 6 |
| KALIMAT | 246 | 6 |
| **Total** | **2,846** | — |

Exact text overlap between the Watan-2004 and KALIMAT samples was removed before the final evaluation. These corpora nevertheless share a source, so they should not be treated as entirely independent.

Dataset sources:

- [SANAD: Single-label Arabic News Articles Dataset](https://doi.org/10.1016/j.dib.2019.104076)
- [Watan-2004 corpus reference](https://www.dline.info/fpaper/jdim/v9i5/1.pdf)
- [KALIMAT dataset](https://huggingface.co/datasets/drelhaj/KALIMAT)

Obtain the original corpora from their respective providers and observe their data access and reuse terms.

## Experimental design

- **Encoder:** multilingual MiniLM-L12-v2, with 384-dimensional embeddings and a maximum input length of 128 tokens, including special tokens.
- **Representations:** truncation, fixed-window chunking, single-scale boundary-aware chunking, fixed multi-scale fusion, proposed boundary-aware multi-scale fusion, and a TF-IDF baseline.
- **Clustering algorithms:** K-Means, Spherical K-Means, and agglomerative clustering with Ward linkage.
- **Evaluation metrics:** Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), and cosine silhouette score.
- **Repeatability:** 20 random seeds for centroid-based dense clustering configurations, with deterministic Ward clustering.

The manuscript reports 1,536 experimental runs across 111 configurations. Category labels are used for balanced sampling, choosing the number of clusters and external evaluation, not for learning the document representations.

## Main findings

| Finding | Reported result |
| --- | --- |
| Proposed fusion versus truncation, by mean ARI | Better in 9 of 9 corpus–algorithm comparisons |
| Proposed fusion versus fixed multi-scale fusion, by mean ARI | Better in 7 of 9 comparisons |
| SANAD, Spherical K-Means | ARI = 0.8174; NMI = 0.8149 |
| Watan-2004, K-Means | ARI = 0.5958 |
| Watan-2004, Spherical K-Means | ARI = 0.5975 |
| KALIMAT, K-Means | NMI = 0.6981 |

Fixed-window segmentation produced internal word-boundary violation rates of 34.31%–42.26% across the tested settings. Boundary-aware segmentation eliminated violations under the implemented criterion and reduced, but did not eliminate, round-trip tokenization changes.

The proposed fusion does not outperform every single-scale alternative. Its effectiveness depends on the corpus and clustering algorithm. The results should be interpreted as a controlled empirical evaluation rather than a claim of universal superiority or state-of-the-art performance.

## Running the experiments

The notebooks were developed using Python and Google Colab. They can be opened in Colab or adapted for a local Jupyter environment.

### 1. Clone the repository

```bash
git clone https://github.com/raminafee/MiningF.git
cd MiningF
```

Alternatively, download the repository using GitHub's **Code > Download ZIP** option.

### 2. Install the dependencies

The notebooks use the following Python packages:

```bash
pip install jupyter numpy pandas torch transformers sentence-transformers scikit-learn matplotlib seaborn tqdm beautifulsoup4 py7zr threadpoolctl
```

Exact dependency versions are not pinned in the repository. Google Colab-specific Drive mounting and shell commands may require adaptation when running locally.

### 3. Prepare the data and paths

- Obtain the datasets from their original sources.
- Run or adapt the data preparation steps in the notebooks.
- Update the dataset and output paths to match your environment.
- The main notebook expects Colab/Google Drive paths under `/content/drive/MyDrive/WATAN/`, including a Watan-2004 archive named `watan-2004.7z` and earlier SANAD/KALIMAT experiment data.

### 4. Run or inspect the notebooks

Begin with the initial clustering notebook if you need to regenerate the earlier sample data. Use the main notebook for the final multi-corpus experiments, boundary-aware fusion and structural audits. Execute the relevant sections in dependency order after preparing the inputs.

The results archive allows inspection of the reported experimental outcomes without recomputing embeddings. It is not a complete standalone reproduction environment: the original datasets, intermediate artifacts and compatible dependencies may also be needed.

## Citation

If you use this work, please cite the accompanying manuscript:

> Nafee, R. H., & Ashour, W. (2026). *Boundary-Aware Multi-Granularity Chunk Aggregation for Arabic Document Clustering*. Research manuscript.

## Contact

For research or implementation questions:

- Rami H. Nafee — [rhnafee@students.iugaza.edu.ps](mailto:rhnafee@students.iugaza.edu.ps)
- Wesam Ashour — [washour@iugaza.edu.ps](mailto:washour@iugaza.edu.ps)

Department of Computer Engineering, Islamic University of Gaza.
