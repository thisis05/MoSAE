# MoSAE

## Installation

```bash
pip install -r requirements.txt
```

## Raw Modality Embeddings

The precomputed CLIP text and image embeddings used in our experiments are included. To obtain the raw modalities, please refer to the official MAGB and MM-Graph benchmark releases cited in the paper. 

After downloading the raw data, use [MAGB embedding code](scripts/magb_embedding.py) or [MM-Graph embedding code](scripts/mmgraph_embedding.py) to generate CLIP embeddings.


## Reproducing Results


```bash
python -m mosae.main --dataset Toys --seed 0 --data-root <DATA_ROOT> --expert-type <GCN|SAGE|GAT> --gpu-id <GPU_ID>
```

Use `--data-format mmgraph` for the `mmgraph` directory layout.

```bash
python -m mosae.main --dataset books-nc --seed 0 --data-format mmgraph --data-root <DATA_ROOT> --expert-type <GCN|SAGE|GAT> --gpu-id <GPU_ID>
```

Dataset-specific training defaults are defined in `mosae/config.py`.
