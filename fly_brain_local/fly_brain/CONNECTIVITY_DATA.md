# Getting the connectivity data

Two large files are **left out of the GitHub repo** because they exceed GitHub's file-size limit:

| file | size | needed for |
|---|---|---|
| `Connectivity_783.parquet` | ~97 MB | `build_connectome.py` (the live fly) |
| `2023_03_23_connectivity_630_final.parquet` | ~83 MB | only the paper's original notebooks (legacy v630) |

Everything else is here: `Completeness_783.csv`, `sez_neurons.pickle`, the paper's model code, and the
small example outputs. So to run the live fly you only need to fetch **one** file: `Connectivity_783.parquet`.

## Where to get it

This is the FlyWire v783 connectome, from the model behind
[philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model) (Shiu et al.,
*A leaky integrate-and-fire computational model based on the connectome of the entire adult Drosophila
brain*). The connectivity/completeness tables are built from the public
[FlyWire](https://flywire.ai/) v783 release; the upstream repo's README documents the v783 files.

If you already have the file locally (this project was built with it), just copy it back into this
folder:

```
fly_brain_local/fly_brain/Connectivity_783.parquet
```

Then from the project root:

```bash
uv run build_connectome.py
```

## If you want it in the repo anyway

Use [Git LFS](https://git-lfs.com/): `git lfs track "*.parquet"`, commit `.gitattributes`, then add the
file. GitHub's web uploader can't take files this big, but `git push` with LFS can.
