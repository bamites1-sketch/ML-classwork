"""
Agglomerative Hierarchical Clustering
Bottom-up approach: starts with individual points and merges them

Student: Beamlak Tesfahun (0357/16)
University: Wollo University
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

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
    print("AGGLOMERATIVE HIERARCHICAL CLUSTERING")
    print("Bottom-Up Hierarchical Clustering")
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
    
    # Apply Agglomerative Clustering
    n_clusters = 3
    linkage_method = 'ward'
    
    agg_cluster = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
    df['Cluster'] = agg_cluster.fit_predict(X_scaled)
    
    print(f"\n🎯 Agglomerative Clustering Parameters:")
    print(f"Number of clusters: {n_clusters}")
    print(f"Linkage method: {linkage_method}")
    print(f"Distance metric: Euclidean")
    print(f"\n💡 Process: Starts with each student as a cluster,")
    print(f"   then iteratively merges the closest pairs.")
    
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
    
    # Visualization
    print("\n📊 Generating visualization...")
    
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    fig.suptitle('Agglomerative Hierarchical Clustering: Student Engagement', 
                 fontsize=14, fontweight='bold')
    
    # Dendrogram (top, spanning both columns)
    ax_dend = fig.add_subplot(gs[0, :])
    linkage_matrix = linkage(X_scaled, method=linkage_method)
    dendrogram(linkage_matrix, ax=ax_dend, labels=df['Student_ID'].values,
               leaf_font_size=8, color_threshold=50)
    ax_dend.set_xlabel('Student ID')
    ax_dend.set_ylabel('Distance')
    ax_dend.set_title('Dendrogram (Hierarchical Tree)', fontweight='bold')
    ax_dend.axhline(y=50, c='red', linestyle='--', label='Cut at 3 clusters')
    ax_dend.legend()
    
    # Plot 1: Attendance vs Assignment
    ax1 = fig.add_subplot(gs[1, 0])
    scatter1 = ax1.scatter(df['Attendance_Rate'], df['Assignment_Submission'],
                          c=df['Cluster'], cmap='viridis', s=100, 
                          alpha=0.7, edgecolors='black', linewidth=1)
    ax1.set_xlabel('Attendance Rate (%)')
    ax1.set_ylabel('Assignment Submission (%)')
    ax1.set_title('Attendance vs Assignment')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Platform vs Assessment
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.scatter(df['Platform_Activity'], df['Assessment_Average'],
               c=df['Cluster'], cmap='viridis', s=100,
               alpha=0.7, edgecolors='black', linewidth=1)
    ax2.set_xlabel('Platform Activity (sessions/week)')
    ax2.set_ylabel('Assessment Average (%)')
    ax2.set_title('Platform vs Assessment')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Attendance vs Assessment
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.scatter(df['Attendance_Rate'], df['Assessment_Average'],
               c=df['Cluster'], cmap='viridis', s=100,
               alpha=0.7, edgecolors='black', linewidth=1)
    ax3.set_xlabel('Attendance Rate (%)')
    ax3.set_ylabel('Assessment Average (%)')
    ax3.set_title('Attendance vs Assessment')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Cluster sizes
    ax4 = fig.add_subplot(gs[2, 1])
    cluster_sizes = df['Cluster'].value_counts().sort_index()
    ax4.bar(cluster_sizes.index, cluster_sizes.values,
           color=['#440154', '#31688e', '#35b779'],
           edgecolor='black', linewidth=1, alpha=0.7)
    ax4.set_xlabel('Cluster')
    ax4.set_ylabel('Number of Students')
    ax4.set_title('Cluster Sizes')
    ax4.set_xticks(cluster_sizes.index)
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.colorbar(scatter1, ax=[ax1, ax2, ax3, ax4], label='Cluster',
                orientation='horizontal', pad=0.05, aspect=40)
    
    plt.savefig('sample_output/03_agglomerative.png', dpi=300, bbox_inches='tight')
    print("✓ Plot saved to sample_output/03_agglomerative.png")
    
    print("\n" + "=" * 70)
    print("✅ AGGLOMERATIVE CLUSTERING COMPLETE")
    print("=" * 70)
    
    plt.show()

if __name__ == "__main__":
    main()
