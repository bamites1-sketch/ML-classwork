"""
Spectral Clustering
Graph-Based Clustering Algorithm using Eigenvalues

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
from sklearn.cluster import SpectralClustering
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import rbf_kernel
import warnings
warnings.filterwarnings('ignore')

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

def main():
    print("=" * 70)
    print("SPECTRAL CLUSTERING")
    print("Graph-Based Clustering using Eigenvalue Decomposition")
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
    
    # Apply Spectral Clustering
    n_clusters = 3
    affinity = 'rbf'  # radial basis function (Gaussian kernel)
    gamma = 1.0
    
    spectral = SpectralClustering(
        n_clusters=n_clusters,
        affinity=affinity,
        gamma=gamma,
        assign_labels='kmeans',  # Can also use 'discretize'
        random_state=42,
        n_init=10
    )
    
    df['Cluster'] = spectral.fit_predict(X_scaled)
    
    print(f"\n🎯 Spectral Clustering Parameters:")
    print(f"Number of clusters: {n_clusters}")
    print(f"Affinity (similarity): {affinity} (Gaussian kernel)")
    print(f"Gamma: {gamma}")
    print(f"Label assignment: kmeans")
    
    print(f"\n💡 Algorithm Concept:")
    print(f"  1. Construct similarity graph (affinity matrix)")
    print(f"     • Students are nodes, edges weighted by similarity")
    print(f"  2. Compute graph Laplacian matrix")
    print(f"  3. Find first k eigenvectors (spectral embedding)")
    print(f"  4. Apply K-Means to embedded points")
    print(f"\n  Key insight: Uses graph structure to find clusters")
    print(f"  that may not be convex or linearly separable!")
    
    # Compute and display affinity matrix properties
    affinity_matrix = rbf_kernel(X_scaled, gamma=gamma)
    print(f"\n📊 Affinity Matrix Properties:")
    print(f"Shape: {affinity_matrix.shape}")
    print(f"Mean similarity: {affinity_matrix.mean():.3f}")
    print(f"Min similarity: {affinity_matrix.min():.3f}")
    print(f"Max similarity: {affinity_matrix.max():.3f}")
    
    # Show some similarity examples
    print(f"\n🔗 Sample Pairwise Similarities:")
    for i in [0, 1, 10]:
        for j in [i+1, i+5]:
            if j < len(df):
                sim = affinity_matrix[i, j]
                s1_id = df.iloc[i]['Student_ID']
                s2_id = df.iloc[j]['Student_ID']
                print(f"  Student {s1_id} ↔ Student {s2_id}: {sim:.3f}")
    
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
    
    print(f"\n💡 Key Advantage of Spectral Clustering:")
    print("Can identify non-convex, complex-shaped clusters by using")
    print("graph structure rather than assuming spherical shapes.")
    
    # Visualization
    print("\n📊 Generating visualization...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Spectral Clustering: Student Engagement Profiles', 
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
    
    # Plot 4: Affinity/Similarity heatmap
    # Show a subset for readability
    im = axes[1, 1].imshow(affinity_matrix, cmap='YlOrRd', aspect='auto')
    axes[1, 1].set_xlabel('Student ID')
    axes[1, 1].set_ylabel('Student ID')
    axes[1, 1].set_title('Affinity Matrix (Student Similarity)')
    
    # Set ticks to show every 2nd student
    tick_positions = np.arange(0, len(df), 2)
    tick_labels = df['Student_ID'].values[::2]
    axes[1, 1].set_xticks(tick_positions)
    axes[1, 1].set_xticklabels(tick_labels, fontsize=8)
    axes[1, 1].set_yticks(tick_positions)
    axes[1, 1].set_yticklabels(tick_labels, fontsize=8)
    
    # Add colorbar for affinity matrix
    cbar = plt.colorbar(im, ax=axes[1, 1])
    cbar.set_label('Similarity', rotation=270, labelpad=15)
    
    # Add colorbar for scatter plots
    plt.colorbar(scatter1, ax=[axes[0, 0], axes[0, 1], axes[1, 0]], 
                label='Cluster', orientation='horizontal', pad=0.05, aspect=30)
    
    plt.tight_layout()
    plt.savefig('sample_output/08_spectral.png', dpi=300, bbox_inches='tight')
    print("✓ Plot saved to sample_output/08_spectral.png")
    
    print("\n" + "=" * 70)
    print("✅ SPECTRAL CLUSTERING COMPLETE")
    print("=" * 70)
    
    plt.show()

if __name__ == "__main__":
    main()
