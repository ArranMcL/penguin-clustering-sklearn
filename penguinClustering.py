import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tkinter as tk

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

# GLOBAL VARIABLES
root = tk.Tk()
root.title("Penguin Clustering GUI")
INPUT_FILE = "modified_penguins.csv"
CLUSTERS = 3
LINKAGE_METHOD = tk.StringVar()
LINKAGE_OPTIONS = ['ward', 'complete', 'average', 'single']
SCATTER_X = tk.StringVar()
SCATTER_Y = tk.StringVar()
DATA = None
FINAL_DF = None
CLUSTER_LABELS = None
DATA_READY_COLOR = '#ff0000'
FEATURE_COLUMNS = [
    'Island','Stage','Clutch Completion','Date Egg',
    'Culmen Length (mm)','Culmen Depth (mm)',
    'Flipper Length (mm)','Body Mass (g)','Sex',
    'Delta 15 N (o/oo)','Delta 13 C (o/oo)'
]
SELECTED_FEATURES = FEATURE_COLUMNS.copy()

def PrepareData():
    global DATA, FINAL_DF

    # DATA stores the unprocessed input from the csv file
    DATA = pd.read_csv(INPUT_FILE)

    # First columns with usless or missing data are dropped.
    DATA = DATA.drop(columns=['Individual ID','studyName','Region','Comments'], errors='ignore')
    DATA = DATA.dropna().reset_index(drop=True)

    # Then Data is limited to the users selection
    DATA = DATA[SELECTED_FEATURES]

    # Data is then split into numerical and categorical data frames.
    df_numeric = DATA.select_dtypes(include=[np.number])
    df_categorical = DATA.select_dtypes(include=['object'])

    # Next the categorical data is encoded and merged back together.
    merge = []

    if not df_numeric.empty:
        merge.append(df_numeric)

    if not df_categorical.empty:
        df_encoded = pd.get_dummies(df_categorical)
        merge.append(df_encoded)

    if not merge:
        print("Error: No usable features selected.")
        return

    # Finally the data is scaled so that the distance equations give acurate results.
    df_final = pd.concat(merge, axis=1)

    scaler = StandardScaler()

    FINAL_DF = pd.DataFrame(
        scaler.fit_transform(df_final),
        columns=df_final.columns
    )

    DATA_READY_COLOR = "#008000"
    dataReadyIcon.config(bg=DATA_READY_COLOR)


# DENDROGRAM
def RenderDendrogram():

    if FINAL_DF is None:
        print("Prepare data first.")
        return

    linked = linkage(FINAL_DF, method=LINKAGE_METHOD.get())

    plt.figure(figsize=(12, 6))
    dendrogram(linked, truncate_mode='lastp', p=30)
    plt.title("Hierarchical Clustering Dendrogram")
    plt.xlabel("Cluster Size")
    plt.ylabel("Distance")
    plt.show()


# MODEL
def RunModel():
    global CLUSTER_LABELS

    if FINAL_DF is None:
        print("Prepare data first.")
        return

    model = AgglomerativeClustering(
        n_clusters=CLUSTERS,
        linkage=LINKAGE_METHOD.get()
    )

    CLUSTER_LABELS = model.fit_predict(FINAL_DF)

    plot_df = FINAL_DF.copy()
    plot_df["Cluster"] = CLUSTER_LABELS

    try:
        plt.figure(figsize=(8,6))
        plt.scatter(
            plot_df[SCATTER_X.get()],
            plot_df[SCATTER_Y.get()],
            c=CLUSTER_LABELS,
            cmap='viridis'
        )

        plt.xlabel(SCATTER_X.get())
        plt.ylabel(SCATTER_Y.get())
        plt.title("Hierarchical Clustering Result")
        plt.colorbar(label=f"Clusters: {CLUSTERS}")
        plt.show()
    except:
        print("Please select numerical features only for the scatter")

    print("Counts:\n", pd.Series(CLUSTER_LABELS).value_counts())

    sil = silhouette_score(FINAL_DF, CLUSTER_LABELS)
    print("Silhouette Score:", round(sil, 2))


# GUI UPDATE FUNCTIONS
def update_clusters():
    global CLUSTERS, DATA_READY_COLOR

    try:
        CLUSTERS = int(clusterEntry.get())
        DATA_READY_COLOR = '#ff0000'
        dataReadyIcon.config(bg=DATA_READY_COLOR)
    except ValueError:
        print("Invalid cluster number.")


def update_selected_features(selected_vars):
    global SELECTED_FEATURES

    SELECTED_FEATURES = []

    for i, var in enumerate(selected_vars):
        if var.get():
            SELECTED_FEATURES.append(FEATURE_COLUMNS[i])

    if not SELECTED_FEATURES:
        print("Select at least one feature.")

    DATA_READY_COLOR = "#ff0000"
    dataReadyIcon.config(bg=DATA_READY_COLOR)

# GUI
main = tk.Frame(root, bg="black")
main.pack(padx=10, pady=10)

# Scatter Control
scatterFrame = tk.Frame(main)
scatterFrame.grid(row=3, column=0, columnspan =2, sticky="nsew", padx=1, pady=1)
title = tk.Label(scatterFrame, text="Scatter Control")
title.pack()

xInput = tk.OptionMenu(scatterFrame, SCATTER_X, *FEATURE_COLUMNS)
yInput = tk.OptionMenu(scatterFrame, SCATTER_Y, *FEATURE_COLUMNS)
xInput.pack(pady=5)
yInput.pack(pady=5)

# Linkage Selection
linkageFrame = tk.Frame(main)
linkageFrame.grid(row=4, column=0, columnspan =2, sticky="nsew", padx=1, pady=1)
title = tk.Label(linkageFrame, text="Linkage Method")
title.pack()

linkageInput = tk.OptionMenu(linkageFrame, LINKAGE_METHOD, *LINKAGE_OPTIONS)
linkageInput.pack(pady=5)


# Feature selection
featuresFrame = tk.Frame(main)
featuresFrame.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=1, pady=1)
title = tk.Label(featuresFrame, text="Feature Selection")
title.pack()

selected = []

for col in FEATURE_COLUMNS:
    var = tk.BooleanVar(value=True)
    selected.append(var)

    cb = tk.Checkbutton(featuresFrame, text=col, variable=var)
    cb.pack(anchor="w")

buttonFeatures = tk.Button(
    featuresFrame,
    text="Apply Features",
    command=lambda: update_selected_features(selected)
)
buttonFeatures.pack(pady=5)

# Cluster control
clusterFrame = tk.Frame(main)
clusterFrame.grid(row=1, column=0, sticky="nsew", padx=1, pady=1)
title = tk.Label(clusterFrame, text="Cluster Control")
title.pack()

clusterEntry = tk.Entry(clusterFrame, width=10)
clusterEntry.pack()
clusterEntry.insert(0, str(CLUSTERS))

buttonClusters = tk.Button(
    clusterFrame,
    text="Update Clusters",
    command=update_clusters
)
buttonClusters.pack(pady=5)

# Data preparation
prepareFrame = tk.Frame(main)
prepareFrame.grid(row=1, column=1, sticky="nsew", padx=1, pady=1)

dataReadyIcon = tk.Frame(
    prepareFrame,
    bg=DATA_READY_COLOR,
    width=20,
    height=20,
    bd=3,
    relief=tk.RIDGE
)
dataReadyIcon.pack(pady=5)

buttonPrepare = tk.Button(
    prepareFrame,
    text="Prepare Data",
    command=PrepareData
)
buttonPrepare.pack(pady=5, padx=5)

# Dendrogram
dendroFrame = tk.Frame(main)
dendroFrame.grid(row=2, column=0, sticky="nsew", padx=1, pady=1)

buttonDendro = tk.Button(
    dendroFrame,
    text="Show Dendrogram",
    command=RenderDendrogram
)
buttonDendro.pack(pady=5, padx=5)

# Run model
graphFrame = tk.Frame(main)
graphFrame.grid(row=2, column=1, sticky="nsew", padx=1, pady=1)

buttonRun = tk.Button(
    graphFrame,
    text="Run Model",
    command=RunModel
)
buttonRun.pack(pady=5, padx=5)

root.mainloop()