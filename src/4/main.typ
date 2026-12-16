#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(
  title: [Task №4: PCA, tSNE, UMAP \ Matvey Zenin 24214],
)
#set page(
  paper: "a4",
  numbering: none,
)
#set text(
  font: "New Computer Modern",
  size: 12pt,
)
#calepin.setup(echo: true)

#show figure: set block(breakable: true)
#let py = calepin.inline.with("python")

#align(center, title())

#calepin.chunk(
  results: "hide",
  label: "imports",
)[
  ```python
  import numpy as np
  import matplotlib.pyplot as plt
  import matplotlib.patches as mpatches
  import pandas as pd
  import pypst
  import sigfig
  from sklearn.preprocessing import LabelEncoder
  from sklearn.datasets import make_blobs
  from openTSNE.sklearn import TSNE
  from umap import UMAP
  from pacmap import PaCMAP
  from sklearn.preprocessing import StandardScaler
  from sklearn.decomposition import PCA
  from itertools import combinations, batched

  low_components_to_show = [0, 1, 2, 3]
  high_components_to_show = [129, 130, 131, 132]
  random_states = [1337, 222]
  df_256v_variance = 7

  dfs = {}
  for a in [4, 16, 256]:
    dfs[a] = np.zeros((a, a), dtype=int)
    length = a // 2
    for x in range(a):
        dfs[a][x, x : min(x + length, a)] = 1

  def display_dataframe(df: pd.DataFrame, caption: str, include_index: bool = False):
      table = pypst.Table.from_dataframe(df, include_index = include_index)
      figure = pypst.Figure(table, caption=caption)

      print(figure.render())
  ```
]

= 4x4, 16x16, 256x256 datasets visualization

#calepin.chunk(
  results: "auto",
  label: "fig-dfs-vis",
  fig-caption: [df_a visualizations],
  fig-layout-columns: (1fr, 1fr),
  fig-subcaptions: (
    [df_4],
    [df_16],
    [df_256],
  ),
)[
  ```python
  for _, df in dfs.items():
    fig, ax = plt.subplots()

    ax.imshow(df, cmap='Greys', interpolation='nearest')
    ax.set_xlabel('Y')
    ax.set_ylabel('X')

    plt.show()
  ```
]

== Scree plot

#calepin.chunk(
  results: "auto",
  label: "fig-scree",
  fig-caption: [Scree plots for df_4, df_16, df_256],
  fig-layout-columns: (1fr, 1fr),
  fig-subcaptions: (
    [df_4],
    [df_16],
    [df_256],
  ),
)[
  ```python
  dfs_scaled = {}
  pcas = {}
  for a in dfs:
    dfs_scaled[a] = StandardScaler().fit_transform(dfs[a])
    pcas[a] = PCA().fit(dfs_scaled[a])

  for a in dfs:
    fig, ax = plt.subplots()
    ax.plot(range(1, len(pcas[a].explained_variance_ratio_) + 1), pcas[a].explained_variance_ratio_, marker='o', markersize=3)
    plt.xlabel("Component num")
    plt.ylabel("Share of explained variance")
    ax.grid(True)
    plt.show()
  ```
]

== Plotting 4 components that explain the greatest amount of variance

#calepin.chunk(
  results: "hide",
  label: "components-pairs-plotting-func",
)[
  ```python
  def plot_pc_pairs(scores, loadings, comp_indices, show_vectors=False, rasterize_scatter=False, c=None):
    pairs = list(combinations(comp_indices, 2))
    n_pairs = len(pairs)
    cols = 3
    rows = (n_pairs + cols - 1) // cols
    
    for idx, (i, j) in enumerate(pairs):
      fig, ax = plt.subplots()

      ax.scatter(scores[:, i], scores[:, j], rasterized=rasterize_scatter, c=c)
      
      if show_vectors:
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        half_span_x = 0.4 * (xmax - xmin)
        half_span_y = 0.4 * (ymax - ymin)
        
        max_load_x = np.max(np.abs(loadings[i, :])) or 1.0
        max_load_y = np.max(np.abs(loadings[j, :])) or 1.0
        
        for k in range(loadings.shape[1]):
            dx = (loadings[i, k] / max_load_x) * half_span_x
            dy = (loadings[j, k] / max_load_y) * half_span_y

            arrow = mpatches.FancyArrowPatch((cx, cy), (cx + dx, cy + dy),
                                 mutation_scale=12)
            ax.add_patch(arrow)
              
      ax.set_xlabel(f"PC {i+1}")
      ax.set_ylabel(f"PC {j+1}")
      ax.grid(True, alpha=0.3)

      plt.show()
  ```
]

=== `df_4`

#calepin.chunk(
  results: "auto",
  label: "fig-df-4-explanatory-comps",
  fig-caption: [df_4 pairs of components 0, 1, 3, 4],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  scores = pcas[4].transform(dfs_scaled[4])
  loadings = pcas[4].components_
  plot_pc_pairs(scores, loadings, low_components_to_show, show_vectors=False)
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-df-4-explanatory-comps-biplot",
  fig-caption: [df_4 pairs of components 0, 1, 3, 4 on biplot],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  plot_pc_pairs(scores, loadings, low_components_to_show, show_vectors=True)
  ```
]

=== `df_16`

#calepin.chunk(
  results: "auto",
  label: "fig-df-16-explanatory-comps",
  fig-caption: [df_16 pairs of components 0, 1, 3, 4],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  scores = pcas[16].transform(dfs_scaled[16])
  loadings = pcas[16].components_
  plot_pc_pairs(scores, loadings, low_components_to_show, show_vectors=False)
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-df-16-explanatory-comps-biplot",
  fig-caption: [df_16 pairs of components 0, 1, 3, 4 on biplot],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  plot_pc_pairs(scores, loadings, low_components_to_show, show_vectors=True)
  ```
]

=== `df_256`

#calepin.chunk(
  results: "auto",
  label: "fig-df-256-explanatory-comps",
  fig-caption: [df_256 pairs of components 0, 1, 3, 4],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  scores = pcas[256].transform(dfs_scaled[256])
  loadings = pcas[256].components_
  plot_pc_pairs(scores, loadings, low_components_to_show, show_vectors=False)
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-df-256-explanatory-comps-biplot",
  fig-caption: [df_256 pairs of components 0, 1, 3, 4 on biplot],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  plot_pc_pairs(scores, loadings, low_components_to_show, show_vectors=True)
  ```
]

== Plotting 4 components for df_256 that explain the least amount of variance

#calepin.chunk(
  results: "auto",
  label: "fig-df-256-not-explanatory-comps",
  fig-caption: [df_256 pairs of components 129, 130, 131, 132],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  plot_pc_pairs(scores, loadings, high_components_to_show, show_vectors=False)
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-df-256-not-explanatory-comps-biplot",
  fig-caption: [df_256 pairs of components 129, 130, 131, 132 on biplot],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  plot_pc_pairs(scores, loadings, high_components_to_show, show_vectors=True)
  ```
]

== Visualization of df_a datasets with UMAP

#calepin.chunk(
  results: "auto",
  label: "fig-umap-df-a-1",
  fig-caption: [df_a datasets UMAP visualization],
  fig-layout-columns: (1fr, 1fr),
  fig-subcaptions: (
    [df_4],
    [df_16],
    [df_256],
  ),
)[
  ```python
  for a in dfs_scaled:
    embedding = UMAP(
      n_neighbors=min(15, a - 1),
      compatibility_layout=False,
      random_state=random_states[0],
    ).fit_transform(dfs_scaled[a])

    fig, ax = plt.subplots()
    ax.scatter(embedding[:, 0], embedding[:, 1])
    plt.show()
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-umap-df-a-2",
  fig-caption: [df_a datasets UMAP visualization 2],
  fig-layout-columns: (1fr, 1fr),
  fig-subcaptions: (
    [df_4],
    [df_16],
    [df_256],
  ),
)[
  ```python
  for a in dfs_scaled:
    embedding = UMAP(
      n_neighbors=min(15, a - 1),
      compatibility_layout=False,
      random_state=random_states[1],
    ).fit_transform(dfs_scaled[a])

    fig, ax = plt.subplots()
    ax.scatter(embedding[:, 0], embedding[:, 1])
    plt.show()
  ```
]

== Visualization of df_a datasets with PacMAP

#calepin.chunk(
  results: "auto",
  label: "fig-pacmap-df-a-1",
  warning: false,
  fig-caption: [df_a datasets PacMAP visualization],
  fig-layout-columns: (1fr, 1fr),
  fig-subcaptions: (
    [df_4],
    [df_16],
    [df_256],
  ),
)[
  ```python
  for a in dfs_scaled:
    embedding = PaCMAP(
      n_neighbors=min(10, a - 1),
      random_state=random_states[0],
    ).fit_transform(dfs_scaled[a])

    fig, ax = plt.subplots()
    ax.scatter(embedding[:, 0], embedding[:, 1])
    plt.show()
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-pacmap-df-a-2",
  warning: false,
  fig-caption: [df_a datasets PacMAP visualization 2],
  fig-layout-columns: (1fr, 1fr),
  fig-subcaptions: (
    [df_4],
    [df_16],
    [df_256],
  ),
)[
  ```python
  for a in dfs_scaled:
    embedding = PaCMAP(
      n_neighbors=min(10, a - 1),
      random_state=random_states[1],
    ).fit_transform(dfs_scaled[a])

    fig, ax = plt.subplots()
    ax.scatter(embedding[:, 0], embedding[:, 1])
    plt.show()
  ```
]

== Visualization of df_a datasets with tSNE

#calepin.chunk(
  results: "auto",
  label: "fig-tsne-df-a-1",
  fig-caption: [df_a datasets tSNE visualization],
  fig-layout-columns: (1fr, 1fr),
  warning: false,
  fig-subcaptions: (
    [df_4],
    [df_16],
    [df_256],
  ),
)[
  ```python
  for a in dfs_scaled:
    embedding = TSNE(
      perplexity=min(30, a - 1),
      initialization='random',
      negative_gradient_method='fft',
      n_jobs=-1,
      random_state=random_states[0],
    ).fit_transform(dfs_scaled[a])

    fig, ax = plt.subplots()
    ax.scatter(embedding[:, 0], embedding[:, 1])
    plt.show()
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-tsne-df-a-2",
  fig-caption: [df_a datasets tSNE visualization 2],
  fig-layout-columns: (1fr, 1fr),
  warning: false,
  fig-subcaptions: (
    [df_4],
    [df_16],
    [df_256],
  ),
)[
  ```python
  for a in dfs_scaled:
    embedding = TSNE(
      perplexity=min(30, a - 1),
      initialization='random',
      negative_gradient_method='fft',
      n_jobs=-1,
      random_state=random_states[0],
    ).fit_transform(dfs_scaled[a])

    fig, ax = plt.subplots()
    ax.scatter(embedding[:, 0], embedding[:, 1])
    plt.show()
  ```
]

== Visualization of df_a datasets with UMAP after PCA pre-rotation

#calepin.chunk(
  results: "auto",
  label: "fig-umap-prerot-df-a-1",
  fig-caption: [df_a datasets PCA + UMAP visualization],
  fig-layout-columns: (1fr, 1fr),
  fig-subcaptions: (
    [df_4],
    [df_16],
    [df_256],
  ),
)[
  ```python
  for a in dfs:
    embedding = UMAP(
      n_neighbors=min(15, a - 1),
      compatibility_layout=False,
      random_state=random_states[0],
    ).fit_transform(pcas[a].transform(dfs_scaled[a]))

    fig, ax = plt.subplots()
    ax.scatter(embedding[:, 0], embedding[:, 1])
    plt.show()
  ```
]

== Visualization of df_a datasets with PaCMAP after PCA pre-rotation

#calepin.chunk(
  results: "auto",
  label: "fig-prerot-pacmap-df-a-1",
  warning: false,
  fig-caption: [df_a datasets PCA + PacMAP visualization],
  fig-layout-columns: (1fr, 1fr),
  fig-subcaptions: (
    [df_4],
    [df_16],
    [df_256],
  ),
)[
  ```python
  for a in dfs:
    embedding = PaCMAP(
      n_neighbors=min(10, a - 1),
      random_state=random_states[0],
    ).fit_transform(pcas[a].transform(dfs_scaled[a]))

    fig, ax = plt.subplots()
    ax.scatter(embedding[:, 0], embedding[:, 1])
    plt.show()
  ```
]

== Visualization of df_a datasets with tSNE after PCA pre-rotation

#calepin.chunk(
  results: "auto",
  label: "fig-prerot-tsne-df-a-1",
  fig-caption: [df_a datasets PCA + tSNE visualization],
  fig-layout-columns: (1fr, 1fr),
  warning: false,
  fig-subcaptions: (
    [df_4],
    [df_16],
    [df_256],
  ),
)[
  ```python
  for a in dfs:
    embedding = TSNE(
      perplexity=min(30, a - 1),
      initialization='random',
      negative_gradient_method='fft',
      n_jobs=-1,
      random_state=random_states[0],
    ).fit_transform(pcas[a].transform(dfs_scaled[a]))

    fig, ax = plt.subplots()
    ax.scatter(embedding[:, 0], embedding[:, 1])
    plt.show()
  ```
]

= Visualization of 2D points cloud df_256v

#calepin.chunk(
  results: "hide",
  label: "df-256v-assembling",
)[
  ```python
  x_coords, y_coords = np.meshgrid(np.arange(256), np.arange(256), indexing='ij')
  centers = np.column_stack([x_coords.ravel(), y_coords.ravel()])
  cell_labels = dfs[256].ravel()

  std = np.sqrt(df_256v_variance)
  samples_per_center = np.full(len(centers), 10)

  points, center_indices = make_blobs(
      n_samples=samples_per_center,
      centers=centers,
      cluster_std=std,
      random_state=random_states[0]
  )

  point_labels = cell_labels[center_indices]

  df_256v = pd.DataFrame({
      'x': points[:, 0],
      'y': points[:, 1],
      'label': point_labels
  })

  df_256v_scaled = StandardScaler().fit_transform(df_256v)
  df_256v_pca = PCA().fit(df_256v_scaled)
  scores = df_256v_pca.transform(df_256v_scaled)
  loadings = df_256v_pca.components_
  ```
]

== Scree plot

#calepin.chunk(
  results: "auto",
  label: "fig-df-256v-scree",
  fig-caption: [df_256v scree plot],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  fig, ax = plt.subplots()
  ax.plot(range(1, len(df_256v_pca.explained_variance_ratio_) + 1), df_256v_pca.explained_variance_ratio_, marker='o', markersize=3)
  plt.xlabel("Component num")
  plt.ylabel("Share of explained variance")
  ax.grid(True)
  plt.show()
  ```
]

== Plotting 3 components that explain the greatest amount of variance

#calepin.chunk(
  results: "auto",
  label: "fig-df-256v-explanatory-comps",
  fig-caption: [df_256v pairs of components 0, 1, 2, 3],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  plot_pc_pairs(scores, loadings, [0, 1, 2], show_vectors=False, rasterize_scatter=True, c=df_256v['label'])
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-df-256v-explanatory-comps-biplot",
  fig-caption: [df_256v pairs of components 0, 1, 3, 4 on biplot],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  plot_pc_pairs(scores, loadings, [0, 1, 2], show_vectors=True, rasterize_scatter=True, c=df_256v['label'])
  ```
]

== Visualization of dataset with UMAP

#calepin.chunk(
  results: "auto",
  label: "fig-umap-df-256v-1",
  fig-caption: [df_256v dataset UMAP visualization],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = UMAP(
    compatibility_layout=False,
    random_state=random_states[0],
  ).fit_transform(df_256v)

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=df_256v['label'])
  plt.show()
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-umap-df-256v-2",
  fig-caption: [df_256v dataset UMAP visualization 2],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = UMAP(
    compatibility_layout=False,
    random_state=random_states[1],
  ).fit_transform(df_256v)

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=df_256v['label'])
  plt.show()
  ```
]

== Visualization of dataset with PacMAP

#calepin.chunk(
  results: "auto",
  label: "fig-pacmap-df-256v-1",
  warning: false,
  fig-caption: [df_256v dataset PacMAP visualization],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = PaCMAP(
    random_state=random_states[0],
  ).fit_transform(df_256v)

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=df_256v['label'])
  plt.show()
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-pacmap-df-256v-2",
  warning: false,
  fig-caption: [df_256v dataset PacMAP visualization 2],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = PaCMAP(
    random_state=random_states[1],
  ).fit_transform(df_256v)

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=df_256v['label'])
  plt.show()
  ```
]

== Visualization of dataset with tSNE

#calepin.chunk(
  results: "auto",
  label: "fig-tsne-df-256v-1",
  fig-caption: [df_256v dataset tSNE visualization],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = TSNE(
    initialization='random',
    negative_gradient_method='fft',
    n_jobs=-1,
    random_state=random_states[0],
  ).fit_transform(df_256v.to_numpy())

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=df_256v['label'])
  plt.show()
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-tsne-df-256v-2",
  fig-caption: [df_256v dataset tSNE visualization 2],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = TSNE(
    initialization='random',
    negative_gradient_method='fft',
    n_jobs=-1,
    random_state=random_states[0],
  ).fit_transform(df_256v.to_numpy())

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=df_256v['label'])
  plt.show()
  ```
]

== Visualization of dataset with UMAP after PCA pre-rotation

#calepin.chunk(
  results: "auto",
  label: "fig-umap-prerot-df-256v-1",
  fig-caption: [df_256v dataset PCA + UMAP visualization],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = UMAP(
    compatibility_layout=False,
    random_state=random_states[0],
  ).fit_transform(df_256v_pca.transform(df_256v_scaled))

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=df_256v['label'])
  plt.show()
  ```
]

== Visualization of dataset with PaCMAP after PCA pre-rotation

#calepin.chunk(
  results: "auto",
  label: "fig-prerot-pacmap-df-256v-1",
  warning: false,
  fig-caption: [df_256v dataset PCA + PacMAP visualization],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = PaCMAP(
    random_state=random_states[0],
  ).fit_transform(df_256v_pca.transform(df_256v_scaled))

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=df_256v['label'])
  plt.show()
  ```
]

== Visualization of dataset with tSNE after PCA pre-rotation

#calepin.chunk(
  results: "auto",
  label: "fig-prerot-tsne-df-256v-1",
  fig-caption: [df_256v datasets PCA + tSNE visualization],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = TSNE(
    initialization='random',
    negative_gradient_method='fft',
    n_jobs=-1,
    random_state=random_states[0],
  ).fit_transform(df_256v_pca.transform(df_256v_scaled))

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=df_256v['label'])
  plt.show()
  ```
]

= Dry beans dataset visualization

#calepin.chunk(
  results: "hide",
  label: "dry-beans-loading",
)[
  ```python
  beans_raw: pd.DataFrame = pd.read_csv('data.csv', dtype={'quality': str})
  beans_X = beans_raw.drop(columns=['Class'])
  beans_y_str = beans_raw['Class']

  le = LabelEncoder()
  beans_y = le.fit_transform(beans_y_str)
  beans_y = pd.DataFrame({
    'Class': beans_y,
  })

  beans = pd.concat([beans_X, beans_y], axis=1)

  beans_scaled = StandardScaler().fit_transform(beans)
  beans_pca = PCA().fit(beans_scaled)
  scores = beans_pca.transform(beans_scaled)
  loadings = beans_pca.components_
  ```
]

== Dataset content

#calepin.chunk(
  results: "typst",
  label: "fig-beansdataset-contents",
)[
  ```python
  objects_count_by_classes = (
      beans
      .groupby(['Class'])
      .size()
      .reset_index(name='Objects count')
  )
  objects_count_by_classes['Class'] = le.inverse_transform(objects_count_by_classes['Class'])
  dataset_content_info = pd.DataFrame({
      "Objects amount": [len(beans.index)],
      "Features amount": [len(beans.columns) - 1],
      "Classes amount": [len(objects_count_by_classes.index)],
      "Objects with missing data": [
          sigfig.round(
              (
                beans
                .isna()
                .any(axis='columns')
                .sum()
              )
              / len(beans.index),
              sigfigs=4,
              warn=False,
          )
      ],
  })

  display_dataframe(
    dataset_content_info,
    caption='[Main content info]',
  )
  display_dataframe(
    objects_count_by_classes,
    caption='[Distribution of objects into classes]',
  )
  ```
]

== Feature relations

#calepin.chunk(
  results: "auto",
  label: "fig-beans-feature-relation",
  fig-caption: [Feature relations],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  feature_names = beans.columns.to_list()
  feature_names.remove('Class')
  for fst, snd in combinations(feature_names, 2):
      x = beans[fst]
      y = beans[snd]

      fig, ax = plt.subplots()
      ax.set_axisbelow(True)
      plt.grid()
      ax.scatter(x, y, c=beans['Class'], rasterized=True)

      plt.xlabel(fst)
      plt.ylabel(snd)

  plt.show()
  ```
]

== Feature correlations

#calepin.chunk(
  results: "typst",
  label: "fig-beans-feature-correlations",
)[
  ```python
  correlations = (beans
                  .drop(
                      'Class',
                      axis='columns',
                  )
                  .corr(method='pearson')
                  .map(
                      lambda x: sigfig.round(
                          x,
                          sigfigs=4,
                          warn=False,
                   )))

  for batch in batched(feature_names, 4):
    display_dataframe(
        correlations[list(batch)],
        caption="[Feature correlations in all dataset]",
        include_index=True,
    )
  ```
]

#calepin.chunk(
  results: "typst",
  label: "fig-beans-feature-correlations-by-classes",
)[
  ```python
  correlations_by_classes = (beans
                             .groupby(['Class'])
                             .corr(method='pearson')
                             .map(
                                 lambda x: sigfig.round(
                                     x,
                                     sigfigs=4,
                                     warn=False,
                                 )
                             ))

  for batch in batched(feature_names, 4):
    display_dataframe(
        correlations_by_classes[list(batch)],
        caption="[Feature correlations by groups]",
        include_index=True,
    )
  ```
]

== Scree plot

#calepin.chunk(
  results: "auto",
  label: "fig-beans-scree",
  fig-caption: [Beans scree plot],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  fig, ax = plt.subplots()
  ax.plot(range(1, len(beans_pca.explained_variance_ratio_) + 1), beans_pca.explained_variance_ratio_, marker='o', markersize=3)
  plt.xlabel("Component num")
  plt.ylabel("Share of explained variance")
  ax.grid(True)
  plt.show()
  ```
]

== Kaiser criterion + Elbow method

#calepin.chunk(
  results: "hide",
  label: "kaiser-and-elbow",
)[
  ```python
  eigenvalues = beans_pca.explained_variance_
  n_kaiser = int(np.sum(eigenvalues > 1))

  evr = beans_pca.explained_variance_ratio_
  x = np.arange(1, len(evr) + 1)

  x1, y1 = x[0], evr[0]
  x2, y2 = x[-1], evr[-1]

  numerator = np.abs((x2 - x1) * (y1 - evr) - (x1 - x) * (y2 - y1))
  denominator = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
  distances = numerator / denominator

  n_elbow = int(np.argmax(distances) + 1)
  ```
]

Количество компонент, которые необходимо оставить для регрессионной модели:
+ Метод кайзера: #py[`n_kaiser`]
+ Метод ломанной трости: #py[`n_elbow`]

== Plotting 4 components that explain the greatest amount of variance

#calepin.chunk(
  results: "auto",
  label: "fig-beans-explanatory-comps",
  fig-caption: [Beans pairs of components 0, 1, 2, 3],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  plot_pc_pairs(scores, loadings, low_components_to_show, show_vectors=False, rasterize_scatter=True, c=beans['Class'])
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-beans-explanatory-comps-biplot",
  fig-caption: [Beans pairs of components 0, 1, 2, 3 on biplot],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  plot_pc_pairs(scores, loadings, low_components_to_show, show_vectors=True, rasterize_scatter=True, c=beans['Class'])
  ```
]

== Visualization of dataset with UMAP

#calepin.chunk(
  results: "auto",
  label: "fig-umap-beans-1",
  fig-caption: [Beans dataset UMAP visualization],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = UMAP(
    compatibility_layout=False,
    random_state=random_states[0],
  ).fit_transform(beans)

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=beans['Class'])
  plt.show()
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-umap-beans-2",
  fig-caption: [Beans dataset UMAP visualization 2],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = UMAP(
    compatibility_layout=False,
    random_state=random_states[1],
  ).fit_transform(beans)

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=beans['Class'])
  plt.show()
  ```
]

== Visualization of dataset with PacMAP

#calepin.chunk(
  results: "auto",
  label: "fig-pacmap-beans-1",
  warning: false,
  fig-caption: [Beans dataset PacMAP visualization],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = PaCMAP(
    random_state=random_states[0],
  ).fit_transform(beans)

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=beans['Class'])
  plt.show()
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-pacmap-beans-2",
  warning: false,
  fig-caption: [Beans dataset PacMAP visualization 2],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = PaCMAP(
    random_state=random_states[1],
  ).fit_transform(beans)

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=beans['Class'])
  plt.show()
  ```
]

== Visualization of dataset with tSNE

#calepin.chunk(
  results: "auto",
  label: "fig-tsne-beans-1",
  fig-caption: [Beans dataset tSNE visualization],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = TSNE(
    initialization='random',
    negative_gradient_method='fft',
    n_jobs=-1,
    random_state=random_states[0],
  ).fit_transform(beans.to_numpy())

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=beans['Class'])
  plt.show()
  ```
]

#calepin.chunk(
  results: "auto",
  label: "fig-tsne-beans-2",
  fig-caption: [Beans dataset tSNE visualization 2],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = TSNE(
    initialization='random',
    negative_gradient_method='fft',
    n_jobs=-1,
    random_state=random_states[0],
  ).fit_transform(beans.to_numpy())

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=beans['Class'])
  plt.show()
  ```
]

== Visualization of dataset with UMAP after PCA pre-rotation

#calepin.chunk(
  results: "auto",
  label: "fig-umap-prerot-beans-1",
  fig-caption: [Beans dataset PCA + UMAP visualization],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = UMAP(
    compatibility_layout=False,
    random_state=random_states[0],
  ).fit_transform(beans_pca.transform(beans_scaled))

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=beans['Class'])
  plt.show()
  ```
]

== Visualization of dataset with PaCMAP after PCA pre-rotation

#calepin.chunk(
  results: "auto",
  label: "fig-prerot-pacmap-beans-1",
  warning: false,
  fig-caption: [Beans dataset PCA + PacMAP visualization],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = PaCMAP(
    random_state=random_states[0],
  ).fit_transform(beans_pca.transform(beans_scaled))

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=beans['Class'])
  plt.show()
  ```
]

== Visualization of dataset with tSNE after PCA pre-rotation

#calepin.chunk(
  results: "auto",
  label: "fig-prerot-tsne-beans-1",
  fig-caption: [Beans datasets PCA + tSNE visualization],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  embedding = TSNE(
    initialization='random',
    negative_gradient_method='fft',
    n_jobs=-1,
    random_state=random_states[0],
  ).fit_transform(beans_pca.transform(beans_scaled))

  fig, ax = plt.subplots()
  ax.scatter(embedding[:, 0], embedding[:, 1], rasterized=True, c=beans['Class'])
  plt.show()
  ```
]

