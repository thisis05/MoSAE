# MoSAE

## Paper Information

- **Title**: Modality-Aware Selective Aggregation for Node Classification on Multimodal-Attributed Graphs
- **Venue**: AAAI 2027
- **Description**: Official implementation of "Modality-Aware Selective Aggregation for Node Classification on Multimodal-Attributed Graphs."
- **Authors**: Yeongho Kim, Soo Yong Lee, Shinhwan Kang, Sojeong Kim, Buru Chang, and Kijung Shin
- **Affiliation**: KAIST AI / Korea Univ.
- **Paper Link**: TODO

## Installation

```bash
pip install -r requirements.txt
```

## Raw Modality Embeddings

Precomputed CLIP text and image embeddings used in the experiments are included. To obtain the raw modalities, refer to the official [MAGB](https://github.com/sktsherlock/MAGB) and [MM-Graph benchmark](https://github.com/mm-graph-benchmark/mm-graph-benchmark) releases cited in the paper.

After downloading the raw data, use the corresponding script to generate CLIP embeddings:

- [MAGB embedding script](scripts/magb_embedding.py)
- [MM-Graph embedding script](scripts/mmgraph_embedding.py)

## Reproducing Results

For a MAGB dataset, run:

```bash
python -m mosae.main \
  --dataset Toys \
  --seed 0 \
  --data-root <DATA_ROOT> \
  --expert-type <GCN|SAGE|GAT> \
  --gpu-id <GPU_ID>
```

For the MM-Graph directory layout, add `--data-format mmgraph`:

```bash
python -m mosae.main \
  --dataset books-nc \
  --seed 0 \
  --data-format mmgraph \
  --data-root <DATA_ROOT> \
  --expert-type <GCN|SAGE|GAT> \
  --gpu-id <GPU_ID>
```

Dataset-specific training defaults are defined in [`mosae/config.py`](mosae/config.py).
