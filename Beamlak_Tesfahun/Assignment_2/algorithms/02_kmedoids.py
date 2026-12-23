"""
K-Medoids (PAM) Clustering
Centroid-Based Clustering Algorithm using actual data points as centers

Student: Beamlak Tesfahun (0357/16)
University: Wollo University
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn_extra.cluster import KMedoids
from sklearn.metrics import silhouette_score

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
    print("K-MEDOIDS (PAM) CLUSTERING")
    print("Centroid-Based Clustering using Medoids")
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
    
    # Apply K-Medoids with k=3
    k = 3
    kmedoids = KMedoids(n_clusters=k, random_state=42, metric='euclidean')
    df['Cluster'] = kmedoids.fit_predict(X_scaled)
    
    print(f"\n🎯 K-Medoids Parameters:")
    print(f"Number of clusters (k): {k}")
    print(f"Algorithm: PAM (Partitioning Around Medoids)")
    print(f"Distance metric: Euclidean")
    
    # Show medoid information
    print(f"\n🎯 Medoids (Representative Students):")
    medoid_indices = kmedoids.medoid_indices_
    for i, medoid_idx in enumerate(medoid_indices):
        medoid_student = df.iloc[medoid_idx]
        print(f"\nCluster {i} - Represented by Student {medoid_student['Student_ID']}:")
        print(f"  Attendance:   {medoid_student['Attendance_Rate']:.2f}%")
        print(f"  Assignments:  {medoid_student['Assignment_Submission']:.2f}%")
        print(f"  Platform:     {medoid_student['Platform_Activity']:.2f} sessions/week")
        print(f"  Assessment:   {medoid_student['Assessment_Average']:.2f}%")
    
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
        
        # Interpretation
        if avg_attendance >= 85:
            profile = "Highly Engaged"
        elif avg_attendance >= 70:
            profile = "Moderately Engaged"
        else:
            profile = "Needs Support"
        print(f"  Profile: {profile}")
    
    # Evaluation
    silhouette_avg = silhouette_score(X_scaled, df['Cluster'])
    inertia = kmedoids.inertia_
    
    print("\n" + "=" * 70)
    print("EVALUATION METRICS")
    print("=" * 70)
    print(f"Silhouette Score: {silhouette_avg:.3f}")
    print(f"Inertia:          {inertia:.2f}")
    
    if silhouette_avg > 0.5:
        quality = "Good - Well separated clusters"
    elif silhouette_avg > 0.3:
        quality = "Moderate - Some overlap"
    else:
        quality = "Weak - Poor separation"
    print(f"Quality: {quality}")
    
    print("\n💡 Key Difference from K-Means:")
    print("K-Medoids uses actual data points (students) as cluster centers,")
    print("making it more robust to outliers and easier to interpret.")
    
    # Visualization
    print("\n📊 Generating visualization...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('K-Medoids (PAM) Clustering: Student Engagement Profiles', 
                 fontsize=14, fontweight='bold')
    
    # Plot 1: Attendance vs Assignment
    scatter1 = axes[0, 0].scatter(df['Attendance_Rate'], df['Assignment_Submission'],
                                   c=df['Cluster'], cmap='viridis', s=100, 
                                   alpha=0.7, edgecolors='black', linewidth=1)
    # Mark medoids
    for medoid_idx in medoid_indices:
        medoid = df.iloc[medoid_idx]
        axes[0, 0].scatter(medoid['Attendance_Rate'], medoid['Assignment_Submission'],
                          s=400, marker='*', c='red', edgecolors='black', linewidth=2,
                          label='Medoid' if medoid_idx == medoid_indices[0] else '')
    axes[0, 0].set_xlabel('Attendance Rate (%)')
    axes[0, 0].set_ylabel('Assignment Submission (%)')
    axes[0, 0].set_title('Attendance vs Assignment Submission')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Plot 2: Platform vs Assessment
    axes[0, 1].scatter(df['Platform_Activity'], df['Assessment_Average'],
                      c=df['Cluster'], cmap='viridis', s=100,
                      alpha=0.7, edgecolors='black', linewidth=1)
    for medoid_idx in medoid_indices:
        medoid = df.iloc[medoid_idx]
        axes[0, 1].scatter(medoid['Platform_Activity'], medoid['Assessment_Average'],
                          s=400, marker='*', c='red', edgecolors='black', linewidth=2)
    axes[0, 1].set_xlabel('Platform Activity (sessions/week)')
    axes[0, 1].set_ylabel('Assessment Average (%)')
    axes[0, 1].set_title('Platform Activity vs Assessment Average')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Attendance vs Assessment
    axes[1, 0].scatter(df['Attendance_Rate'], df['Assessment_Average'],
                      c=df['Cluster'], cmap='viridis', s=100,
                      alpha=0.7, edgecolors='black', linewidth=1)
    for medoid_idx in medoid_indices:
        medoid = df.iloc[medoid_idx]
        axes[1, 0].scatter(medoid['Attendance_Rate'], medoid['Assessment_Average'],
                          s=400, marker='*', c='red', edgecolors='black', linewidth=2)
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
    plt.savefig('sample_output/02_kmedoids.png', dpi=300, bbox_inches='tight')
    print("✓ Plot saved to sample_output/02_kmedoids.png")
    
    print("\n" + "=" * 70)
    print("✅ K-MEDOIDS CLUSTERING COMPLETE")
    print("=" * 70)
    
    plt.show()

if __name__ == "__main__":
    main()
