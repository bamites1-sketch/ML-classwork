"""
Divisive Hierarchical Clustering (DIANA-style)
Top-Down Hierarchical Clustering Algorithm

Student: Beamlak Tesfahun (0357/16)
University: Wollo University
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, pairwise_distances
from scipy.cluster.hierarchy import dendrogram

def create_student_dataset():
    """Create a reproducible student engagement dataset"""
    np.random.seed(42)
    
    data = {
        'Student_ID': range(1, 21),
        'Attendance_Rate': [95, 60, 92, 55, 88, 50, 90, 58, 85, 52, 94, 56, 89, 54, 91, 57, 87, 53, 93, 59],
        'Assignment_Submission': [95, 55, 90, 50, 85, 48, 88, 52, 82, 49, 92, 54, 86, 51, 89, 53, 84, 47, 91, 56],
        'Platform_Activity': [10, 2, 9, 1, 8, 1, 9, 2, 7, 1, 10, 2, 8, 1, 9, 2, 7, 1, 10, 2],
        'Assessment_Average': [90, 50, 88, 48, 85, 45, 87, 49, 83, 46, 89, 51, 86, 47, 88, 50, 84, 44, 90, 52]
    }
    
    return pd.DataFrame(data)

class DivisiveClustering:
    """
    DIANA-style Divisive Hierarchical Clustering
    
    Algorithm:
    1. Start with all data in one cluster
    2. At each step, select the cluster with largest diameter (spread)
    3. Find the point most dissimilar to others in that cluster
    4. Split the cluster by moving dissimilar points to a new cluster
    5. Repeat until desired number of clusters is reached
    """
    
    def __init__(self, n_clusters=3):
        self.n_clusters = n_clusters
        self.labels_ = None
        self.linkage_matrix_ = []
        
    def fit_predict(self, X):
        n_samples = X.shape[0]
        
        # Initialize: all points in one cluster
        clusters = {0: list(range(n_samples))}
        next_cluster_id = 1
        
        # Track merging history for dendrogram
        merge_history = []
        
        # Divisive process
        while len(clusters) < self.n_clusters:
            # Find cluster with largest diameter (maximum spread)
            largest_cluster_id = None
            largest_diameter = -1
            
            for cluster_id, indices in clusters.items():
                if len(indices) <= 1:
                    continue
                    
                cluster_data = X[indices]
                distances = pairwise_distances(cluster_data)
                diameter = np.max(distances)
                
                if diameter > largest_diameter:
                    largest_diameter = diameter
                    largest_cluster_id = cluster_id
            
            if largest_cluster_id is None:
                break
            
            # Split the largest cluster
            indices = clusters[largest_cluster_id]
            cluster_data = X[indices]
            
            # Find point most dissimilar to others (highest avg distance)
            distances = pairwise_distances(cluster_data)
            avg_distances = distances.mean(axis=1)
            splinter_idx = np.argmax(avg_distances)
            
            # Create two groups: splinter group and original group
            splinter_group = [indices[splinter_idx]]
            original_group = [idx for i, idx in enumerate(indices) if i != splinter_idx]
            
            # Iteratively move points from original to splinter
            # Move points closer to splinter than to original group
            changed = True
            while changed and len(original_group) > 0:
                changed = False
                to_move = []
                
                for i, point_idx in enumerate(original_group):
                    point = X[point_idx].reshape(1, -1)
                    
                    # Distance to splinter group centroid
                    splinter_data = X[splinter_group]
                    dist_to_splinter = np.mean(pairwise_distances(point, splinter_data))
                    
                    # Distance to original group centroid
                    orig_data = X[original_group]
                    dist_to_original = np.mean(pairwise_distances(point, orig_data))
                    
                    if dist_to_splinter < dist_to_original:
                        to_move.append(point_idx)
                        changed = True
                
                # Move points
                for point_idx in to_move:
                    original_group.remove(point_idx)
                    splinter_group.append(point_idx)
            
            # Update clusters
            del clusters[largest_cluster_id]
            if len(original_group) > 0:
                clusters[largest_cluster_id] = original_group
            if len(splinter_group) > 0:
                clusters[next_cluster_id] = splinter_group
                next_cluster_id += 1
            
            # Record split for visualization
            merge_history.append({
                'split_from': largest_cluster_id,
                'diameter': largest_diameter,
                'size_1': len(original_group) if original_group else 0,
                'size_2': len(splinter_group) if splinter_group else 0
            })
        
        # Create labels array
        labels = np.zeros(n_samples, dtype=int)
        for cluster_id, indices in clusters.items():
            labels[indices] = cluster_id
        
        # Remap labels to 0, 1, 2, ...
        unique_labels = np.unique(labels)
        label_map = {old: new for new, old in enumerate(unique_labels)}
        self.labels_ = np.array([label_map[label] for label in labels])
        self.merge_history_ = merge_history
        
        return self.labels_

def main():
    print("=" * 70)
    print("DIVISIVE HIERARCHICAL CLUSTERING (DIANA)")
    print("Top-Down Hierarchical Clustering")
    print("=" * 70)
    
    # Load dataset
    df = create_student_dataset()
    features = ['Attendance_Rate', 'Assignment_Submission', 'Platform_Activity', 'Assessment_Average']
    X = df[features]
    
    print("\n📊 Dataset Overview:")
    print(f"Total Students: {len(df)}")
    print(f"Features: {', '.join(features)}")
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("\n🔧 Data Preprocessing:")
    print("✓ Features standardized (mean=0, std=1)")
    
    # Apply Divisive Clustering
    n_clusters = 3
    diana = DivisiveClustering(n_clusters=n_clusters)
    df['Cluster'] = diana.fit_predict(X_scaled)
    
    print(f"\n🎯 Divisive Clustering Parameters:")
    print(f"Number of clusters: {n_clusters}")
    print(f"Algorithm: DIANA (DIvisive ANAlysis)")
    print(f"Approach: Top-down splitting")
    print(f"\n💡 Process: Starts with all students in one cluster,")
    print(f"   then iteratively splits the most heterogeneous cluster.")
    
    # Show splitting history
    print(f"\n🔀 Splitting History:")
    for i, split in enumerate(diana.merge_history_):
        print(f"  Split {i+1}: Cluster {split['split_from']} (diameter={split['diameter']:.2f})")
        print(f"           → {split['size_1']} students + {split['size_2']} students")
    
    # Calculate cluster statistics
    print("\n📈 Cluster Summary:")
    print("-" * 70)
    for cluster_id in sorted(df['Cluster'].unique()):
        cluster_data = df[df['Cluster'] == cluster_id]
        size = len(cluster_data)
        avg_attendance = cluster_data['Attendance_Rate'].mean()
        avg_assignment = cluster_data['Assignment_Submission'].mean()
        avg_platform = cluster_data['Platform_Activity'].mean()
        avg_assessment = cluster_data['Assessment_Average'].mean()
        
        print(f"\nCluster {cluster_id} ({size} students):")
        print(f"  Attendance:   {avg_attendance:6.2f}%")
        print(f"  Assignments:  {avg_assignment:6.2f}%")
        print(f"  Platform:     {avg_platform:6.2f} sessions/week")
        print(f"  Assessment:   {avg_assessment:6.2f}%")
        
        if avg_attendance >= 85:
            profile = "Highly Engaged"
        elif avg_attendance >= 70:
            profile = "Moderately Engaged"
        else:
            profile = "Needs Support"
        print(f"  Profile: {profile}")
    
    # Evaluation
    silhouette_avg = silhouette_score(X_scaled, df['Cluster'])
    
    print("\n" + "=" * 70)
    print("EVALUATION METRICS")
    print("=" * 70)
    print(f"Silhouette Score: {silhouette_avg:.3f}")
    
    if silhouette_avg > 0.5:
        quality = "Good - Well separated clusters"
    elif silhouette_avg > 0.3:
        quality = "Moderate - Some overlap"
    else:
        quality = "Weak - Poor separation"
    print(f"Quality: {quality}")
    
    print("\n💡 Key Difference from Agglomerative:")
    print("DIANA splits from top (one cluster) → down (many clusters)")
    print("Agglomerative merges from bottom (many) → up (one cluster)")
    
    # Visualization
    print("\n📊 Generating visualization...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Divisive Hierarchical Clustering (DIANA): Student Engagement', 
                 fontsize=14, fontweight='bold')
    
    # Plot 1: Attendance vs Assignment
    scatter1 = axes[0, 0].scatter(df['Attendance_Rate'], df['Assignment_Submission'],
                                   c=df['Cluster'], cmap='viridis', s=100, 
                                   alpha=0.7, edgecolors='black', linewidth=1)
    axes[0, 0].set_xlabel('Attendance Rate (%)')
    axes[0, 0].set_ylabel('Assignment Submission (%)')
    axes[0, 0].set_title('Attendance vs Assignment Submission')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Platform vs Assessment
    axes[0, 1].scatter(df['Platform_Activity'], df['Assessment_Average'],
                      c=df['Cluster'], cmap='viridis', s=100,
                      alpha=0.7, edgecolors='black', linewidth=1)
    axes[0, 1].set_xlabel('Platform Activity (sessions/week)')
    axes[0, 1].set_ylabel('Assessment Average (%)')
    axes[0, 1].set_title('Platform Activity vs Assessment Average')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Attendance vs Assessment
    axes[1, 0].scatter(df['Attendance_Rate'], df['Assessment_Average'],
                      c=df['Cluster'], cmap='viridis', s=100,
                      alpha=0.7, edgecolors='black', linewidth=1)
    axes[1, 0].set_xlabel('Attendance Rate (%)')
    axes[1, 0].set_ylabel('Assessment Average (%)')
    axes[1, 0].set_title('Attendance vs Assessment Average')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Cluster sizes
    cluster_sizes = df['Cluster'].value_counts().sort_index()
    axes[1, 1].bar(cluster_sizes.index, cluster_sizes.values,
                  color=['#440154', '#31688e', '#35b779'],
                  edgecolor='black', linewidth=1, alpha=0.7)
    axes[1, 1].set_xlabel('Cluster')
    axes[1, 1].set_ylabel('Number of Students')
    axes[1, 1].set_title('Cluster Size Distribution')
    axes[1, 1].set_xticks(cluster_sizes.index)
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    # Add colorbar
    plt.colorbar(scatter1, ax=axes.ravel().tolist(), label='Cluster',
                orientation='horizontal', pad=0.05, aspect=40)
    
    plt.tight_layout()
    plt.savefig('sample_output/04_divisive_diana.png', dpi=300, bbox_inches='tight')
    print("✓ Plot saved to sample_output/04_divisive_diana.png")
    
    print("\n" + "=" * 70)
    print("✅ DIVISIVE CLUSTERING COMPLETE")
    print("=" * 70)
    
    plt.show()

if __name__ == "__main__":
    main()
