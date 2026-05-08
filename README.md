# Unsupervised Learning for Transit Graphs and News Topic Discovery

This repository contains a single Jupyter notebook with a set of unsupervised and weakly supervised machine learning experiments. The project combines two applied case studies: clustering public transport stops in central Moscow using both geographic and graph-based representations, and discovering topics in BBC news articles using vector-space clustering and probabilistic topic models.

The work focuses on comparing how different representation choices affect clustering quality and downstream classification performance. The notebook implements several components from scratch, including a normalized spectral clustering routine for graph data and the BCubed clustering evaluation metric.

## Proposed Repository Name

`unsupervised-graph-text-analysis`

## Table of Contents

- [Repository Structure](#repository-structure)
- [Project Overview](#project-overview)
- [Part 1 — Graph-Based Clustering of Public Transport Stops](#part-1--graph-based-clustering-of-public-transport-stops)
- [Part 2 — Topic Modeling and Text Clustering](#part-2--topic-modeling-and-text-clustering)
- [Part 3 — Weakly Supervised Text Classification from Unsupervised Representations](#part-3--weakly-supervised-text-classification-from-unsupervised-representations)
- [Extensions](#extensions)
- [Key Findings](#key-findings)
- [Dependencies](#dependencies)
- [Reproducibility Notes](#reproducibility-notes)
- [Acknowledgement](#acknowledgement)

## Repository Structure

```text
unsupervised-graph-text-analysis/
│
├── unsupervised_graph_text_analysis.ipynb   # Main notebook with all experiments
├── transport.xlsx                            # Moscow public transport stops dataset
├── bbc-news-data.csv                         # BBC news archive dataset
│
├── map_1.html                                # Raw stop locations on a Folium map
├── map_2.html                                # Reconstructed transport routes
├── mapkmeans.html                            # K-Means clustering of bus stops
├── mapdbscan.html                            # DBSCAN clustering of bus stops
└── mapspectral.html                          # Spectral clustering of bus stops
```

| File | Description |
|---|---|
| `unsupervised_graph_text_analysis.ipynb` | Main experimental notebook. Contains transport graph construction, clustering experiments, topic modeling, weak-label classification, semi-supervised learning, and additional embedding experiments. |
| `transport.xlsx` | Public transport stop data used for the Moscow central district clustering case study. |
| `bbc-news-data.csv` | BBC news articles used for text clustering, topic modeling, and downstream classification. |
| `map_*.html` | Interactive Folium maps generated during the transport clustering experiments. |

## Project Overview

The notebook studies how unsupervised learning methods behave on two different data modalities:

1. **Geospatial and graph-structured transport data** — bus stops are represented both by coordinates and by a reconstructed route adjacency graph.
2. **Text data** — news articles are represented through TF-IDF, bag-of-words topic distributions, low-dimensional SVD embeddings, and nonlinear KernelPCA embeddings.

The central comparison is not only between algorithms, but also between representations: coordinate features vs. route graph structure for transport data, and sparse lexical vectors vs. topic distributions or learned embeddings for text.

The main algorithms explored are:

- K-Means
- DBSCAN
- Spectral clustering
- Latent Dirichlet Allocation (LDA)
- Logistic regression on unsupervised representations
- Self-training and label spreading for semi-supervised learning
- KernelPCA-based text embeddings

## Part 1 — Graph-Based Clustering of Public Transport Stops

### Objective

The first part investigates whether public transport stops in central Moscow can be grouped into meaningful spatial or route-based clusters. The project compares coordinate-based clustering with graph-based spectral clustering that uses reconstructed transport-route connectivity.

### Data

The dataset contains public transport stops with geographic coordinates, route numbers, station names, districts, and administrative area information. The analysis filters the data to stops located in the Central Administrative District of Moscow.

Relevant fields include:

| Field | Role in the project |
|---|---|
| `ID_en` | Stop identifier used as a graph vertex ID |
| `Latitude_WGS84_en`, `Longitude_WGS84_en` | Geographic coordinates for visualization and coordinate-based clustering |
| `RouteNumbers_en` | Route list used to reconstruct route-level adjacency |
| `StationName_en` | Human-readable stop name |
| `District_en` | District information used for interpretation |

### Route Graph Construction

The notebook constructs a weighted undirected graph where vertices correspond to stops. Because the raw data lists which routes pass through each stop but does not provide the exact stop order along each route, the route order is approximated with a greedy heuristic:

1. Collect all stops belonging to each route.
2. Select the starting stop as the point with the largest total distance to all other stops on that route.
3. Reconstruct the route by repeatedly adding the nearest unvisited stop.
4. Add an edge between consecutive stops in the reconstructed order.
5. Use edge weights equal to the number of routes on which two stops are adjacent.
6. Remove self-loops by setting the diagonal of the adjacency matrix to zero.

This produces an adjacency matrix suitable for graph-based clustering.

### Custom Spectral Clustering

A custom spectral clustering class is implemented using the normalized graph Laplacian:

```text
L = I - D^(-1/2) W D^(-1/2)
```

where `W` is the weighted adjacency matrix and `D` is the degree matrix. The algorithm computes eigenvectors of the Laplacian, uses the first `n_components` eigenvectors as a spectral embedding, and applies K-Means in that embedding space.

The implementation was first tested on a synthetic block-diagonal graph with 10 equal-sized blocks and then applied to the transport graph.

### Hyperparameter Selection

The notebook uses intrinsic clustering criteria rather than manual visual selection alone.

For K-Means, the selected score combines compactness and separation:

```text
score = Calinski-Harabasz / sqrt(k) - 5 * Davies-Bouldin
```

This discourages excessive fragmentation into too many clusters.

For DBSCAN, a modified silhouette score is computed only on non-noise points, with constraints preventing degenerate solutions with too much noise or too few clusters.

For spectral clustering, Calinski-Harabasz is computed in the spectral embedding space, with sanity constraints excluding highly imbalanced or trivial clusterings.

### Selected Parameters

| Algorithm | Selected configuration | Notes |
|---|---:|---|
| K-Means | `k = 3` | Produces broad geographic regions. |
| DBSCAN | `eps ≈ 0.0987` | Produces many local dense clusters and marks sparse areas as noise. |
| Spectral clustering | `k = 9`, `n_components = 22` | Uses reconstructed route connectivity rather than only raw coordinates. |

DBSCAN produced 62 clusters and marked 400 stops as noise, corresponding to 38.6% of the analyzed stops.

### Interpretation

K-Means produced three large, geographically coherent areas. This is useful for coarse spatial segmentation, but it is limited by the assumption that clusters are compact and roughly spherical in coordinate space.

DBSCAN captured local dense groups of stops and explicitly separated sparse areas as noise. This made it sensitive to local density differences, but also produced a large number of small clusters.

Spectral clustering was the most suitable method for this task because it incorporated route connectivity. Instead of clustering only by physical distance, it grouped stops according to the structure of the transport network, which better reflects how public transport movement is organized.

## Part 2 — Topic Modeling and Text Clustering

### Objective

The second part applies unsupervised learning to BBC news articles. The goal is to discover interpretable news topics, compare clustering algorithms on text representations, and evaluate whether unsupervised text representations preserve enough information for downstream classification.

### Dataset

The dataset contains BBC news articles from 2004–2005. Each record includes a title, full article content, and a category label. The labels are ignored during the unsupervised topic discovery phase and later used only for evaluation and downstream classification experiments.

### Text Preprocessing

The preprocessing pipeline combines the article title and content, then applies:

1. Lowercasing
2. Tokenization with NLTK
3. Removal of non-alphabetic tokens
4. WordNet lemmatization
5. Stop-word removal, with additional removal of frequent low-information tokens such as `ha`, `wa`, `say`, and `said`

The processed text is used for TF-IDF, bag-of-words, and topic-model representations.

### K-Means on TF-IDF

The first topic discovery approach uses TF-IDF features with unigram tokens, rare-term filtering, and K-Means with 8 clusters. Topics are interpreted through both word clouds and the largest coordinates of the learned K-Means centroids.

The centroid-based keyword extraction produced the following interpretable themes:

| Cluster | Representative keywords | Interpreted topic |
|---:|---|---|
| 0 | company, firm, share, profit, market, bank, oil | Business and finance |
| 1 | economy, growth, rate, economic, price, deficit | Macroeconomics |
| 2 | mobile, phone, technology, software, broadband, microsoft | Technology and IT |
| 3 | game, england, player, match, cup, club, rugby | Sports and football/rugby |
| 4 | film, award, oscar, actor, festival, hollywood | Film industry and awards |
| 5 | music, show, government, album, police, law | Mixed media, culture, and public affairs |
| 6 | olympic, race, athletics, athlete, champion, medal | Olympics and athletics |
| 7 | labour, election, party, blair, tory, minister | Politics |

### Comparing K-Means, DBSCAN, and Spectral Clustering on Text

The notebook compares three clustering methods on text features. TF-IDF features are reduced using TruncatedSVD and normalized before applying algorithms that benefit from lower-dimensional dense representations.

For DBSCAN, the selected value was:

```text
eps = 0.240
clusters = 8
noise ratio = 0.077
```

A two-dimensional t-SNE projection is used to visualize how the cluster assignments differ across methods. K-Means and spectral clustering produce visually clear groupings, while DBSCAN identifies density-based regions and marks some articles as noise.

### Latent Dirichlet Allocation

LDA is trained on bag-of-words features rather than TF-IDF. The notebook uses 16 topics, approximately two times the number of K-Means clusters, and assigns each article to the topic with the highest posterior probability.

Compared with K-Means, LDA produces narrower and more specialized themes. For example, technology is split into multiple subtopics, including computer/software, digital media, mobile phones, and music-related technology. This is consistent with the model assumption that a document can be a mixture of topics rather than belonging to a single hard cluster.

## Part 3 — Weakly Supervised Text Classification from Unsupervised Representations

### Objective

The third part evaluates whether unsupervised representations are useful for downstream text classification. The original BBC category labels are used only at this stage.

Three feature strategies are compared:

1. Logistic regression on TF-IDF vectors
2. K-Means distances to cluster centroids followed by logistic regression
3. LDA topic distributions followed by logistic regression

### Full-Label Classification Results

With a standard train/test split and full access to training labels, the results are:

| Representation + classifier | Train accuracy | Test accuracy |
|---|---:|---:|
| TF-IDF + Logistic Regression | 0.9966 | 0.9888 |
| K-Means distances + Logistic Regression | 0.8562 | 0.8607 |
| LDA topics + Logistic Regression | 0.9253 | 0.9640 |

TF-IDF achieved the best accuracy because it preserves the richest lexical information. K-Means distances and LDA topic probabilities are more compact and interpretable, but they lose some discriminative detail.

### Weak-Label Setup

The notebook also simulates a weak-label scenario:

- 5% labeled training data
- 65% unlabeled training data
- 30% validation data
- A separate held-out test set from the original split

Unsupervised representations are fit on the full training pool, including both labeled and unlabeled examples. The final classifier is trained only on the labeled 5% subset.

### Weak-Label Results

| Representation + classifier | Best validation accuracy | Test accuracy | Selected hyperparameters |
|---|---:|---:|---|
| TF-IDF + Logistic Regression | 0.9007 | 0.9079 | `min_df=5`, `max_df=0.8`, `C=5` |
| K-Means distances + Logistic Regression | 0.8090 | 0.8315 | `k=120` |
| LDA topics + Logistic Regression | 0.9157 | 0.9146 | `n_topics=24` |

The weak-label experiment shows that performance decreases when labeled data are limited, but unsupervised representation learning can still preserve enough structure for competitive classification. LDA topic distributions performed slightly better than TF-IDF in this weak-label setting, while K-Means distances were less effective.

## Extensions

### Semi-Supervised Learning

The notebook evaluates two scikit-learn semi-supervised methods:

| Method | Validation accuracy | Test accuracy |
|---|---:|---:|
| SelfTrainingClassifier | 0.8352 | 0.8674 |
| LabelSpreading | 0.8427 | 0.8607 |

In this experiment, semi-supervised methods did not improve over the best weak-label TF-IDF or LDA pipelines. The result suggests that, for this dataset and split, a small amount of labeled data with strong text features was more effective than pseudo-label propagation.

### BCubed Clustering Evaluation

The BCubed precision, recall, and F1 metric is implemented from scratch and used to compare text clustering methods against the known BBC category labels.

| Method | BCubed precision | BCubed recall | BCubed F1 |
|---|---:|---:|---:|
| K-Means | 0.8158 | 0.5644 | 0.6672 |
| DBSCAN | 0.5118 | 0.8131 | 0.6282 |
| Spectral clustering | 0.8974 | 0.6527 | 0.7557 |
| LDA | 0.6311 | 0.3210 | 0.4256 |

Spectral clustering achieved the best BCubed F1 score. K-Means produced relatively pure but fragmented clusters, while DBSCAN achieved high recall but lower precision, indicating a tendency to group different categories together.

### KernelPCA Text Embeddings

As an additional embedding experiment, the notebook applies TruncatedSVD to TF-IDF vectors, then uses RBF KernelPCA to learn nonlinear text embeddings. K-Means is then trained on the KernelPCA representations.

| Method | ARI | NMI |
|---|---:|---:|
| K-Means on TF-IDF | 0.569 | 0.692 |
| DBSCAN on SVD | 0.336 | 0.538 |
| Spectral clustering on SVD | 0.696 | 0.758 |
| KernelPCA + K-Means | 0.661 | 0.713 |

KernelPCA improved over the direct K-Means baseline, but spectral clustering on SVD embeddings remained the strongest method in this comparison.

## Key Findings

- Graph structure matters for transport clustering. Spectral clustering produced the most meaningful stop grouping because it used reconstructed route connectivity rather than only geographic coordinates.
- K-Means is useful for coarse spatial or lexical segmentation, but it tends to favor compact clusters and may over-simplify complex graph or text structure.
- DBSCAN is effective for identifying dense local regions and noise, but its results are sensitive to `eps` and can produce many small clusters.
- In text analysis, TF-IDF preserves the most discriminative information for supervised classification, while LDA provides more compact and interpretable topic-level representations.
- LDA topics were especially useful in the weak-label classification setup, where only a small labeled subset was available.
- Semi-supervised methods did not outperform the best weak-label pipelines in this experiment.
- Nonlinear embeddings such as KernelPCA can improve clustering quality compared with basic K-Means on TF-IDF, but did not surpass spectral clustering in the reported results.

## Dependencies

```bash
pip install numpy pandas scikit-learn scipy matplotlib folium nltk wordcloud openpyxl
```

The notebook also uses standard Python libraries such as `collections`, `itertools`, `os`, and `webbrowser`.

Before running the text preprocessing section, download the required NLTK resources:

```python
import nltk
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("stopwords")
```

## Reproducibility Notes

- Random seeds and `random_state=42` are used in most experiments where applicable.
- Interactive maps are generated with Folium and saved as local `.html` files.
- The transport dataset should be available as `transport.xlsx` in the repository root.
- The BBC news dataset should be available as `bbc-news-data.csv` in the repository root.
- The project was developed in a local Python environment.
- The repository does not introduce additional experiments beyond those already present in the notebook; this README reformulates the notebook as a coherent research-style mini-project.

## Acknowledgement

AI assistance was used to formalize parts of the project description and README text. The experimental content, code, selected models, and reported metrics are based on the accompanying notebook.
