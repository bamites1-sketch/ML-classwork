"""
DBSCAN (Density-Based Spatial Clustering of Applications with Noise)
Density-Based Clustering Algorithm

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
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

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

def find_optimal_eps(X, k=3):
    """
    Find optimal epsilon using k-distance graph
    Returns suggested eps value
    """
    neighbors = NearestNeighbors(n_neighbors=k)
    neighbors_fit = neighbors.fit(X)
    distances, indices = neighbors_fit.kneighbors(X)
    
    # Sort distances
    distances = np.sort(distances[:, k-1], axis=0)
    
    # Look for "elbow" - use a simple heuristic
    # Take distance at 90th percentile as a reasonable default
    suggested_eps = np.percentile(distances, 90)
    
    return suggested_eps, distances

def main():
    print("=" * 70)
    print("DBSCAN CLUSTERING")
    print("Density-Based Spatial Clustering of Applications with Noise")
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
    
    # Find optimal eps
    min_samples = 3
    suggested_eps, k_distances = find_optimal_eps(X_scaled, k=min_samples)
    
    print(f"\n🔍 Parameter Tuning:")
    print(f"Suggested eps (from k-distance): {suggested_eps:.3f}")
    print(f"Using min_samples: {min_samples}")
    
    # Apply DBSCAN with tuned parameters
    eps = 0.65  # Adjusted for this dataset to get good clusters
    dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean')
    df['Cluster'] = dbscan.fit_predict(X_scaled)
    
    print(f"\n🎯 DBSCAN Parameters:")
    print(f"eps (neighborhood radius): {eps}")
    print(f"min_samples: {min_samples}")
    print(f"Distance metric: Euclidean")
    
    print(f"\n💡 Algorithm Concept:")
    print(f"  • Core points: Have ≥{min_samples} neighbors within radius {eps}")
    print(f"  • Border points: Within radius of core point, but not core")
    print(f"  • Noise points: Neither core nor border (labeled as -1)")
    print(f"  • Clusters form around dense regions of core points")
    
    # Count noise points
    n_clusters = len(set(df['Cluster'])) - (1 if -1 in df['Cluster'].values else 0)
    n_noise = list(df['Cluster']).count(-1)
    
    print(f"\n📊 Clustering Results:")
    print(f"Number of clusters found: {n_clusters}")
    print(f"Number of noise points: {n_noise}")
    print(f"Number of core/border points: {len(df) - n_noise}")
    
    # Show noise points if any
    if n_noise > 0:
        noise_students = df[df['Cluster'] == -1]['Student_ID'].tolist()
        print(f"\n⚠️  Noise/Outlier Students: {noise_students}")
        print("(These students don't fit well into any dense cluster)")
    
    # Calculate cluster statistics
    print("\n📈 Cluster Summary:")
    print("-" * 70)
    for cluster_id in sorted(df['Cluster'].unique()):
        if cluster_id == -1:
            continue  # Skip noise for summary
            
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
    
    # Evaluation (excluding noise points for silhouette score)
    if n_clusters > 1 and n_noise < len(df):
        mask = df['Cluster'] != -1
        if mask.sum() > 0:
            silhouette_avg = silhouette_score(X_scaled[mask], df[mask]['Cluster'])
        else:
            silhouette_avg = 0.0
    else:
        silhouette_avg = 0.0
    
    print("\n" + "=" * 70)
    print("EVALUATION METRICS")
    print("=" * 70)
    if n_clusters > 1 and n_noise < len(df):
        print(f"Silhouette Score: {silhouette_avg:.3f} (excluding noise)")
        
        if silhouette_avg > 0.5:
            quality = "Good - Well separated clusters"
        elif silhouette_avg > 0.3:
            quality = "Moderate - Some overlap"
        else:
            quality = "Weak - Poor separation"
        print(f"Quality: {quality}")
    else:
        print("Silhouette Score: N/A (need at least 2 clusters)")
    
    print(f"\n💡 Key Advantage of DBSCAN:")
    print("Can find arbitrarily shaped clusters and identify outliers,")
    print("unlike K-Means which assumes spherical clusters.")
    
    # Visualization
    print("\n📊 Generating visualization...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('DBSCAN Clustering: Student Engagement Profiles', 
                 fontsize=14, fontweight='bold')
    
    # Create colormap that highlights noise in gray
    colors = df['Cluster'].values
    unique_clusters = sorted(df['Cluster'].unique())
    
    # Plot 1: Attendance vs Assignment
    scatter1 = axes[0, 0].scatter(df['Attendance_Rate'], df['Assignment_Submission'],
                                   c=df['Cluster'], cmap='viridis', s=100, 
                                   alpha=0.7, edgecolors='black', linewidth=1)
    # Highlight noise points
    if n_noise > 0:
        noise_df = df[df['Cluster'] == -1]
        axes[0, 0].scatter(noise_df['Attendance_Rate'], noise_df['Assignment_Submission'],
                          c='red', s=100, alpha=0.9, edgecolors='black', 
                          linewidth=2, marker='x', label='Noise/Outliers')
    axes[0, 0].set_xlabel('Attendance Rate (%)')
    axes[0, 0].set_ylabel('Assignment Submission (%)')
    axes[0, 0].set_title('Attendance vs Assignment Submission')
    axes[0, 0].grid(True, alpha=0.3)
    if n_noise > 0:
        axes[0, 0].legend()
    
    # Plot 2: Platform vs Assessment
    axes[0, 1].scatter(df['Platform_Activity'], df['Assessment_Average'],
                      c=df['Cluster'], cmap='viridis', s=100,
                      alpha=0.7, edgecolors='black', linewidth=1)
    if n_noise > 0:
        noise_df = df[df['Cluster'] == -1]
        axes[0, 1].scatter(noise_df['Platform_Activity'], noise_df['Assessment_Average'],
                          c='red', s=100, alpha=0.9, edgecolors='black', 
                          linewidth=2, marker='x')
    axes[0, 1].set_xlabel('Platform Activity (sessions/week)')
    axes[0, 1].set_ylabel('Assessment Average (%)')
    axes[0, 1].set_title('Platform Activity vs Assessment Average')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Attendance vs Assessment
    axes[1, 0].scatter(df['Attendance_Rate'], df['Assessment_Average'],
                      c=df['Cluster'], cmap='viridis', s=100,
                      alpha=0.7, edgecolors='black', linewidth=1)
    if n_noise > 0:
        noise_df = df[df['Cluster'] == -1]
        axes[1, 0].scatter(noise_df['Attendance_Rate'], noise_df['Assessment_Average'],
                          c='red', s=100, alpha=0.9, edgecolors='black', 
                          linewidth=2, marker='x')
    axes[1, 0].set_xlabel('Attendance Rate (%)')
    axes[1, 0].set_ylabel('Assessment Average (%)')
    axes[1, 0].set_title('Attendance vs Assessment Average')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Cluster sizes
    cluster_sizes = df['Cluster'].value_counts().sort_index()
    colors_bar = ['red' if idx == -1 else ['#440154', '#31688e', '#35b779'][idx % 3] 
                  for idx in cluster_sizes.index]
    axes[1, 1].bar(cluster_sizes.index, cluster_sizes.values,
                  color=colors_bar,
                  edgecolor='black', linewidth=1, alpha=0.7)
    axes[1, 1].set_xlabel('Cluster (-1 = Noise)')
    axes[1, 1].set_ylabel('Number of Students')
    axes[1, 1].set_title('Cluster Size Distribution')
    axes[1, 1].set_xticks(cluster_sizes.index)
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    # Add colorbar
    plt.colorbar(scatter1, ax=axes.ravel().tolist(), label='Cluster',
                orientation='horizontal', pad=0.05, aspect=40)
    
    plt.tight_layout()
    plt.savefig('sample_output/05_dbscan.png', dpi=300, bbox_inches='tight')
    print("✓ Plot saved to sample_output/05_dbscan.png")
    
    print("\n" + "=" * 70)
    print("✅ DBSCAN CLUSTERING COMPLETE")
    print("=" * 70)
    
    plt.show()

if __name__ == "__main__":
    main()
