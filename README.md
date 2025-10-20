# open-polymer
Open resources for the Polymer Challenge

## Install dependencies
Clone this repo and run:
```bash
uv sync --all-extras
```

## Data

### Kaggle CLI
To use the `kaggle` cli tool, follow [Authentication instructions](https://www.kaggle.com/docs/api).

Download the `kaggle.json` file and run the following:
```bash
cp ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

```bash
kaggle competitions download -c neurips-open-polymer-prediction-2025
```

# Spliting Molecular Data
The notebook [notebooks/data/split_validation.ipynb](notebooks/data/split_validation.ipynb) contains the code for the blog post [The Challenges of molecular property datasets](https://xebia.com/blog/splitting-data-for-molecular-properties/).

# Molecular Property Embeddings
The folder [notebooks/embeddings](notebooks/embeddings) contains the code used to assess molecular property embeddings and train predictive models.
