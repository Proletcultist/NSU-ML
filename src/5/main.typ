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

  def evaluate_and_plot_dataset(df, dataset_name, feature_cols, bandwidth=0.5, n_bootstraps=1000):
    pairs = list(itertools.combinations(feature_cols, 2))
    n_pairs = len(pairs)

    for row_idx, (f1, f2) in enumerate(pairs):
        X_pair = df[[f1, f2]].values
        y = df[class_label].values

        X_train, X_test, y_train, y_test = train_test_split(
            X_pair, y, test_size=0.3, stratify=y, random_state=random_state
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
    evaluate_and_plot_dataset(
        df_a, str(name), feature_names, bandwidth=0.5, n_bootstraps=1000
    )
  ```
]

= Naive Bayes and LDA

#calepin.chunk(
  results: "hide",
  label: "nb-kde-lda",
)[
  ```python
  def compare_lda_and_nb(df, dataset_name, feature_cols, bandwidth=0.5):
    pairs = list(itertools.combinations(feature_cols, 2))

    for f1, f2 in pairs:
        X_pair = df[[f1, f2]].values
        y = df[class_label].values

        X_train, X_test, y_train, y_test = train_test_split(
            X_pair, y, test_size=0.3, stratify=y, random_state=random_state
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
      dfs[kde_lda_angle], str(name), feature_names, bandwidth=0.5
  )
  ```
]
