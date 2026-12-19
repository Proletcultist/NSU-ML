#let _calepin-document-element = document
#import "/.calepin/calepin.typ" as _calepin_wrapper_runtime
#let document = _calepin-document-element

#let target() = if _calepin_wrapper_runtime._is-html() { "html" } else { "paged" }



#show raw.where(block: true, lang: "typ", theme: auto): it => _calepin_wrapper_runtime._without-raw-chunk-transforms(() => _calepin_wrapper_runtime._html-themed-raw-block(it))
#show raw.where(block: true, lang: "typst", theme: auto): it => _calepin_wrapper_runtime._without-raw-chunk-transforms(() => _calepin_wrapper_runtime._html-themed-raw-block(it))
#let _raw-chunk-langs = ("python", "r", "mermaid", "dot", "tikz", "d2",)
#show raw.where(block: true, lang: "python", theme: auto): it => if _calepin_wrapper_runtime._disable-raw-chunk-transforms.get() { _calepin_wrapper_runtime._html-themed-raw-block(it) } else { _calepin_wrapper_runtime._fenced-chunk("python", it) }
#show raw.where(block: true, lang: "r", theme: auto): it => if _calepin_wrapper_runtime._disable-raw-chunk-transforms.get() { _calepin_wrapper_runtime._html-themed-raw-block(it) } else { _calepin_wrapper_runtime._fenced-chunk("r", it) }
#show raw.where(block: true, lang: "mermaid", theme: auto): it => if _calepin_wrapper_runtime._disable-raw-chunk-transforms.get() { _calepin_wrapper_runtime._html-themed-raw-block(it) } else { _calepin_wrapper_runtime._fenced-chunk("mermaid", it) }
#show raw.where(block: true, lang: "dot", theme: auto): it => if _calepin_wrapper_runtime._disable-raw-chunk-transforms.get() { _calepin_wrapper_runtime._html-themed-raw-block(it) } else { _calepin_wrapper_runtime._fenced-chunk("dot", it) }
#show raw.where(block: true, lang: "tikz", theme: auto): it => if _calepin_wrapper_runtime._disable-raw-chunk-transforms.get() { _calepin_wrapper_runtime._html-themed-raw-block(it) } else { _calepin_wrapper_runtime._fenced-chunk("tikz", it) }
#show raw.where(block: true, lang: "d2", theme: auto): it => if _calepin_wrapper_runtime._disable-raw-chunk-transforms.get() { _calepin_wrapper_runtime._html-themed-raw-block(it) } else { _calepin_wrapper_runtime._fenced-chunk("d2", it) }

#show raw.where(block: true, theme: auto): it => {
  if _calepin_wrapper_runtime._is-query() {
    it
  } else if _calepin_wrapper_runtime._disable-raw-chunk-transforms.get() {
    _calepin_wrapper_runtime._html-themed-raw-block(it)
  } else if it.has("lang") and it.lang != none and _raw-chunk-langs.contains(it.lang) and _calepin_wrapper_runtime._fenced-chunks-runs(
    it.lang,
    _calepin_wrapper_runtime._resolve-options(it.lang, _calepin_wrapper_runtime._call-defaults).at("fenced-chunks"),
  ) {
    _calepin_wrapper_runtime._fenced-chunk(it.lang, it)
  } else {
    _calepin_wrapper_runtime._html-themed-raw-block(it)
  }
}

#show heading: it => {
  if _calepin_wrapper_runtime._is-html() and "label" in it.fields() {
    std.html.elem("calepin-heading-anchor", attrs: (data-id: str(it.label)))
  }
  it
}

#show: _calepin_wrapper_runtime._default-chunk-chrome

// Notebook theme
#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(
  title: [Task №5: Naive Bayes, MICE \ Matvey Zenin 24214],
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
  from sklearn.datasets import make_blobs
  import numpy as np
  import pandas as pd
  import itertools
  import matplotlib.pyplot as plt
  from sklearn.model_selection import train_test_split
  from sklearn.metrics import roc_curve, auc, confusion_matrix
  from naive_bayes_kde import NaiveBayesClassifier
  from matplotlib.lines import Line2D
  from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
  from sklearn.preprocessing import LabelEncoder
  from sklearn.impute import SimpleImputer, KNNImputer
  from sklearn.experimental import enable_iterative_imputer
  from sklearn.impute import IterativeImputer
  from sklearn.preprocessing import label_binarize
  import math

  n_features = 5
  feature_names = [f"X{i+1}" for i in range(n_features)]
  class_label = 'class'
  n_samples_per_class = 1000
  random_state = 1

  centers = [
      np.ones(n_features),
      -np.ones(n_features)
  ]
  angles = [0, 15, 30, 45, 60, 75, 90]

  kde_lda_angle = 45

  def get_rotation_matrix(n_features, angle_deg, plane=(1, 2)):
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    
    R = np.eye(n_features)
    i, j = plane
    R[i, i] = c
    R[i, j] = -s
    R[j, i] = s
    R[j, j] = c
    return R

  X, y = make_blobs(
      n_samples=[n_samples_per_class, n_samples_per_class],
      centers=centers,
      cluster_std=1.0,
      random_state=random_state
  )

  rng = np.random.default_rng(random_state)
  transformation = rng.normal(size=(n_features, n_features))

  X_aniso = np.zeros_like(X)
  for class_idx in range(2):
      mask = (y == class_idx)
      center = centers[class_idx]
      # Center -> Transform -> Shift back
      X_aniso[mask] = (X[mask] - center) @ transformation + center

  dfs = {}

  for a in angles:
    R = get_rotation_matrix(n_features, a, plane=(1, 2))
    X_rot = np.zeros_like(X_aniso)
    
    for class_idx in range(2):
        mask = (y == class_idx)
        center = centers[class_idx]
        X_rot[mask] = (X_aniso[mask] - center) @ R.T + center
        
    df_a = pd.DataFrame(X_rot, columns=feature_names)
    df_a[class_label] = y
    dfs[a] = df_a
  ```
]

= Naive Bayes with KDE

#calepin.chunk(
  results: "hide",
  label: "nb-kde",
)[
  ```python
  def bootstrap_roc_ci(y_true, y_score, n_bootstraps=1000, ci=95, random_state=42):
    rng = np.random.default_rng(random_state)
    base_fpr = np.linspace(0, 1, 101)
    tprs = []
    aucs = []

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)

    for _ in range(n_bootstraps):
        indices = rng.integers(0, n, size=n)
        if len(np.unique(y_true[indices])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true[indices], y_score[indices])
        aucs.append(auc(fpr, tpr))
        tpr_interp = np.interp(base_fpr, fpr, tpr)
        tpr_interp[0] = 0.0
        tprs.append(tpr_interp)

    tprs = np.array(tprs)
    alpha = (100 - ci) / 2.0

    tpr_low = np.percentile(tprs, alpha, axis=0)
    tpr_high = np.percentile(tprs, 100 - alpha, axis=0)
    auc_low = np.percentile(aucs, alpha)
    auc_high = np.percentile(aucs, 100 - alpha)

    return base_fpr, tpr_low, tpr_high, auc_low, auc_high

  def evaluate_and_plot_dataset_by_pairs(df, feature_cols, bandwidth=0.5, n_bootstraps=1000):
    pairs = list(itertools.combinations(feature_cols, 2))
    n_pairs = len(pairs)

    for row_idx, (f1, f2) in enumerate(pairs):
        X_pair = df[[f1, f2]].values
        y = df[class_label].values

        X_train, X_test, y_train, y_test = train_test_split(
            X_pair, y, test_size=0.3, random_state=random_state
        )

        clf = NaiveBayesClassifier(bandwidth=bandwidth)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)[:, 1]

        # Scatter + decision boundary
        fig, ax = plt.subplots()
        x_min, x_max = X_pair[:, 0].min() - 0.8, X_pair[:, 0].max() + 0.8
        y_min, y_max = X_pair[:, 1].min() - 0.8, X_pair[:, 1].max() + 0.8
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 120), np.linspace(y_min, y_max, 120))
        grid = np.c_[xx.ravel(), yy.ravel()]
        Z = clf.predict_proba(grid)[:, 1].reshape(xx.shape)

        ax.contourf(xx, yy, Z, levels=20, cmap="RdBu", alpha=0.25, vmin=0, vmax=1)
        ax.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=2)

        ax.scatter(
            X_test[y_test == 0, 0], X_test[y_test == 0, 1],
            c="tab:red", s=18, alpha=0.7
        )
        ax.scatter(
            X_test[y_test == 1, 0], X_test[y_test == 1, 1],
            c="tab:blue", s=18, alpha=0.7
        )

        ax.set_xlabel(f1)
        ax.set_ylabel(f2)

        plt.show()

        fig, ax = plt.subplots()
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)

        base_fpr, tpr_low, tpr_high, auc_low, auc_high = bootstrap_roc_ci(
            y_test, y_proba, n_bootstraps=n_bootstraps, ci=95
        )

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        op_fpr = 1.0 - specificity

        ax.plot(fpr, tpr)
        ax.fill_between(base_fpr, tpr_low, tpr_high, alpha=0.18)
        ax.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
        ax.scatter(
            [op_fpr], [sensitivity], color="red", s=60, zorder=5
        )

        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.grid(alpha=0.3)

        plt.show()
  ```
]

#calepin.chunk(
  results: "auto",
  label: "naive-bayes-kde",
  fig-caption: [Naive Bayes KDE],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  for name, df_a in dfs.items():
    evaluate_and_plot_dataset_by_pairs(
        df_a, feature_names, bandwidth=0.5, n_bootstraps=1000
    )
  ```
]

= Naive Bayes and LDA

#calepin.chunk(
  results: "hide",
  label: "nb-kde-lda",
)[
  ```python
  def compare_lda_and_nb(df, feature_cols, bandwidth=0.5):
    pairs = list(itertools.combinations(feature_cols, 2))

    for f1, f2 in pairs:
        X_pair = df[[f1, f2]].values
        y = df[class_label].values

        X_train, X_test, y_train, y_test = train_test_split(
            X_pair, y, test_size=0.3, random_state=random_state
        )

        nb_clf = NaiveBayesClassifier(bandwidth=bandwidth)
        nb_clf.fit(X_train, y_train)

        lda_clf = LinearDiscriminantAnalysis()
        lda_clf.fit(X_train, y_train)

        x_min, x_max = X_pair[:, 0].min() - 0.8, X_pair[:, 0].max() + 0.8
        y_min, y_max = X_pair[:, 1].min() - 0.8, X_pair[:, 1].max() + 0.8
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 120), np.linspace(y_min, y_max, 120))
        grid = np.c_[xx.ravel(), yy.ravel()]

        Z_nb = nb_clf.predict_proba(grid)[:, 1].reshape(xx.shape)
        Z_lda = lda_clf.predict_proba(grid)[:, 1].reshape(xx.shape)

        fig, ax = plt.subplots()

        ax.contourf(xx, yy, Z_nb, levels=20, cmap="RdBu", alpha=0.18, vmin=0, vmax=1)

        ax.contour(xx, yy, Z_nb, levels=[0.5], colors="black", linewidths=2, linestyles="-")
        ax.contour(xx, yy, Z_lda, levels=[0.5], colors="green", linewidths=2, linestyles="--")

        ax.scatter(
            X_test[y_test == 0, 0], X_test[y_test == 0, 1],
            c="tab:red", s=18, alpha=0.7, label="Class 0"
        )
        ax.scatter(
            X_test[y_test == 1, 0], X_test[y_test == 1, 1],
            c="tab:blue", s=18, alpha=0.7, label="Class 1"
        )

        ax.set_xlabel(f1)
        ax.set_ylabel(f2)

        plt.show()
  ```
]

#calepin.chunk(
  results: "auto",
  label: "naive-bayes-kde-lda",
  fig-caption: [Naive Bayes KDE and LDA for df_45],
  fig-layout-columns: (1fr, 1fr),
)[
  ```python
  compare_lda_and_nb(
      dfs[kde_lda_angle], feature_names, bandwidth=0.5
  )
  ```
]

= Playboy-stats-based datasets

#calepin.chunk(
  results: "hide",
  label: "playboy-read",
)[
  ```python
  class_label = 'HairColor'
  features = ['Age', 'BirthDate', 'YearOfBirth', 'MonthOfBirth', 'MonthOfIssue', 'YearOfIssue', 'HeightM', 'WeightKg', 'BMI', 'Bust', 'Waist', 'Hips', 'BraSize', 'CupValue', 'CupSize', 'USA']

  data = pd.read_csv('data.csv', na_values=['', 'nan', 'NULL', '?'])

  str_cols = data.select_dtypes(include=['object', 'string']).columns
  encoders = {}
  for col in str_cols:
    le = LabelEncoder()
    original = data[col]
    mask = original.notna()
    
    encoded = pd.Series(np.nan, index=data.index, dtype=float)
    encoded.loc[mask] = le.fit_transform(original.loc[mask].astype(str))
    
    data[col] = encoded
    encoders[col] = le

  feature_cols = data.select_dtypes(include=[np.number]).columns.tolist()

  dropna_data = data.dropna().copy()

  simple_imp = SimpleImputer(strategy="median")
  simple_imp_data = data.copy()
  simple_imp_data[feature_cols] = simple_imp.fit_transform(data[feature_cols])

  mice_imp = IterativeImputer(max_iter=10, random_state=random_state)
  mice_data = data.copy()
  mice_data[feature_cols] = mice_imp.fit_transform(data[feature_cols])

  knn_imp = KNNImputer(n_neighbors=5)
  knn_data = data.copy()
  knn_data[feature_cols] = knn_imp.fit_transform(data[feature_cols])

  imputed_dfs = {
    "dropna": dropna_data,
    "simple_imp": simple_imp_data,
    "MICE": mice_data,
    "KNN": knn_data,
  }

  def scatter_df_pairs(df, features, class_label):
    for fst, snd in itertools.combinations(features, 2):
        x = df[fst]
        y = df[snd]

        fig, ax = plt.subplots()
        ax.set_axisbelow(True)
        plt.grid()
        ax.scatter(x, y, c=df[class_label])

        plt.xlabel(fst)
        plt.ylabel(snd)

    plt.show()
  ```
]

== Dropped NaNs

#calepin.chunk(
  results: "auto",
  label: "playboy-dropna-vis",
  fig-caption: [Playboy dataset with dropped NaNs],
  fig-layout-columns: (1fr, 1fr, 1fr),
)[
  ```python
  scatter_df_pairs(imputed_dfs['dropna'], features, class_label)
  ```
]

== `SimpleImputer`

#calepin.chunk(
  results: "auto",
  label: "playboy-simple-imp-vis",
  fig-caption: [Playboy dataset with simple imputer applied],
  fig-layout-columns: (1fr, 1fr, 1fr),
)[
  ```python
  scatter_df_pairs(imputed_dfs['simple_imp'], features, class_label)
  ```
]

== MICE

#calepin.chunk(
  results: "auto",
  label: "playboy-mice-vis",
  fig-caption: [Playboy dataset with mice applied],
  fig-layout-columns: (1fr, 1fr, 1fr),
)[
  ```python
  scatter_df_pairs(imputed_dfs['MICE'], features, class_label)
  ```
]

== KNN imputer

#calepin.chunk(
  results: "auto",
  label: "playboy-knn-imp-vis",
  fig-caption: [Playboy dataset with knn imputer applied],
  fig-layout-columns: (1fr, 1fr, 1fr),
)[
  ```python
  scatter_df_pairs(imputed_dfs['KNN'], features, class_label)
  ```
]

= Playboy-stats-based datasets classification with Naive Bayes KDE

#calepin.chunk(
  results: "hide",
  label: "playboy-classifiers",
)[
  ```python
  def evaluate_and_plot_roc_grid(
      df,
      feature_cols,
      class_label,
      bandwidth=0.5,
      n_bootstraps=1000,
  ):
    tasks = [[col] for col in feature_cols] + [list(feature_cols)]
    n_tasks = len(tasks)

    y_all = df[class_label].astype(int).values
    classes = np.unique(y_all)
    is_binary = len(classes) == 2

    for idx, cols in enumerate(tasks):
        fig, ax = plt.subplots()

        X = df[cols].astype(float).values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_all, test_size=0.3, random_state=random_state
        )

        clf = NaiveBayesClassifier(bandwidth=bandwidth)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)

        if is_binary:
            y_score = y_proba[:, 1]
            y_true_bin = (y_test == classes[1]).astype(int)
            y_pred_bin = (y_pred == classes[1]).astype(int)

            fpr, tpr, _ = roc_curve(y_true_bin, y_score)
            roc_auc = auc(fpr, tpr)

            base_fpr, tpr_low, tpr_high, auc_low, auc_high = bootstrap_roc_ci(
                y_true_bin, y_score, n_bootstraps=n_bootstraps, ci=95, random_state=random_state
            )

            tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin).ravel()
            sensitivity = tp / (tp + fn)
            specificity = tn / (tn + fp)
            op_fpr = 1.0 - specificity
        else:
            y_test_bin = label_binarize(y_test, classes=classes)
            y_pred_bin = label_binarize(y_pred, classes=classes)

            y_true_flat = y_test_bin.ravel()
            y_score_flat = y_proba.ravel()

            fpr, tpr, _ = roc_curve(y_true_flat, y_score_flat)
            roc_auc = auc(fpr, tpr)

            base_fpr, tpr_low, tpr_high, auc_low, auc_high = bootstrap_roc_ci(
                y_true_flat, y_score_flat, n_bootstraps=n_bootstraps, ci=95, random_state=random_state
            )

            tn, fp, fn, tp = confusion_matrix(y_true_flat, y_pred_bin.ravel()).ravel()
            sensitivity = tp / (tp + fn)
            specificity = tn / (tn + fp)
            op_fpr = 1.0 - specificity

        ax.plot(fpr, tpr)
        ax.fill_between(base_fpr, tpr_low, tpr_high, alpha=0.18)
        ax.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
        ax.scatter(
            [op_fpr], [sensitivity], color="red", s=50, zorder=5
        )

        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.grid(alpha=0.3)

        plt.show()
  ```
]

== Dropped NaNs

#calepin.chunk(
  results: "auto",
  label: "playboy-dropna-classification",
  fig-caption: [Playboy dataset with dropped NaNs classification],
  fig-layout-columns: (1fr, 1fr, 1fr, 1fr),
)[
  ```python
  evaluate_and_plot_roc_grid(
        df=imputed_dfs['dropna'],
        feature_cols=features,
        class_label=class_label,
        bandwidth=0.5,
        n_bootstraps=1000,
    )
  ```
]

== `SimpleImputer`

#calepin.chunk(
  results: "auto",
  label: "playboy-simple-imp-classification",
  fig-caption: [Playboy dataset with simple imputer applied classification],
  fig-layout-columns: (1fr, 1fr, 1fr, 1fr),
)[
  ```python
  evaluate_and_plot_roc_grid(
        df=imputed_dfs['simple_imp'],
        feature_cols=features,
        class_label=class_label,
        bandwidth=0.5,
        n_bootstraps=1000,
    )
  ```
]

== MICE

#calepin.chunk(
  results: "auto",
  label: "playboy-mice-classifier",
  fig-caption: [Playboy dataset with mice applied classification],
  fig-layout-columns: (1fr, 1fr, 1fr, 1fr),
)[
  ```python
  evaluate_and_plot_roc_grid(
        df=imputed_dfs['MICE'],
        feature_cols=features,
        class_label=class_label,
        bandwidth=0.5,
        n_bootstraps=1000,
    )
  ```
]

== KNN imputer

#calepin.chunk(
  results: "auto",
  label: "playboy-knn-imp-classifier",
  fig-caption: [Playboy dataset with knn imputer applied classification],
  fig-layout-columns: (1fr, 1fr, 1fr, 1fr),
)[
  ```python
  evaluate_and_plot_roc_grid(
        df=imputed_dfs['KNN'],
        feature_cols=features,
        class_label=class_label,
        bandwidth=0.5,
        n_bootstraps=1000,
    )
  ```
]
