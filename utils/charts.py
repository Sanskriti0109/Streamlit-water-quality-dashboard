import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx

def plot_correlation_heatmap(df):
    numeric_df = df.drop(columns=['Timestamp'], errors='ignore')
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap")
    return fig

def plot_polar(df):
    sample = df.head(1000)
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='polar')
    angles = np.deg2rad(sample['Average Water Direction'])
    speeds = sample['Average Water Speed']
    ax.scatter(angles, speeds, c=speeds, cmap='coolwarm', alpha=0.75)
    ax.set_title('Water Direction & Speed', fontsize=14)
    return fig

def plot_time_series(df):
    sample = df.head(500)
    fig, ax = plt.subplots(figsize=(14, 6))
    for col in ['Temperature', 'Dissolved Oxygen', 'Chlorophyll', 'pH', 'Salinity']:
        ax.plot(sample['Timestamp'], sample[col], label=col)
    ax.legend()
    ax.set_title('Time Series of Key Variables')
    ax.set_xlabel('Timestamp')
    return fig

def plot_3d_surface(df):
    from mpl_toolkits.mplot3d import Axes3D
    sample = df.head(1000).copy()
    sample['ts_num'] = sample['Timestamp'].astype(np.int64) / 10**9
    sample = sample.drop_duplicates(subset=['ts_num', 'Salinity', 'Temperature'])
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_trisurf(sample['ts_num'], sample['Salinity'], sample['Temperature'], cmap='coolwarm')
    ax.set_title('Temperature vs Salinity vs Time')
    ax.set_xlabel('Time')
    ax.set_ylabel('Salinity')
    ax.set_zlabel('Temperature')
    return fig

def plot_network_graph(df):
    numeric_df = df.drop(columns=['Timestamp'], errors='ignore')
    corr = numeric_df.corr()
    G = nx.Graph()
    for col in corr.columns:
        G.add_node(col)
    for i in range(len(corr.columns)):
        for j in range(i):
            if abs(corr.iloc[i, j]) > 0.6:
                G.add_edge(corr.columns[i], corr.columns[j], weight=corr.iloc[i, j])
    fig, ax = plt.subplots(figsize=(12, 10))
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=2000, font_size=9, ax=ax)
    ax.set_title('Correlation Network (threshold > 0.6)')
    return fig

def plot_model_comparison(results):
    models = list(results.keys())
    r2s = [results[m]['r2'] for m in models]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(models, r2s, color=['#4C72B0', '#55A868', '#C44E52'])
    ax.set_ylim(0.99, 1.0)
    ax.set_title('Model Comparison — R² Score')
    ax.set_ylabel('R² Score')
    for bar, val in zip(bars, r2s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.00002,
                f'{val:.5f}', ha='center', va='bottom', fontsize=10)
    return fig

def plot_feature_importance(results):
    rf = results['Random Forest']['model']
    features = results['Random Forest']['feature_names']
    importance = rf.feature_importances_
    sorted_idx = np.argsort(importance)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([features[i] for i in sorted_idx], importance[sorted_idx], color='steelblue')
    ax.set_title('Random Forest Feature Importance')
    ax.set_xlabel('Importance')
    return fig