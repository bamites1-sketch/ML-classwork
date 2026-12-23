"""
Gaussian Mixture Model (GMM)
Probabilistic Model-Based Clustering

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
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from matplotlib.patches import Ellipse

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

def draw_ellipse(position, covariance, ax, **kwargs):
    """Draw an ellipse representing a 2D Gaussian distribution"""
    if covariance.shape == (2, 2):
        U, s, Vt = np.linalg.svd(covariance)
        angle = np.degrees(np.arctan2(U[1, 0], U[0, 0]))
        width, height = 2 * np.sqrt(s)
    else:
        angle = 0
        width, height = 2 * np.sqrt(covariance)
    
    for nsig in range(1, 3):
        ax.add_patch(Ellipse(position, nsig * width, nsig * height,
                            angle=angle, **kwargs))

def main():
    print("=" * 70)
    print("GAUSSIAN MIXTURE MODEL (GMM)")
    print("Probabilistic Model-Based Clustering")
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
    
    # Apply Gaussian Mixture Model
    n_components = 3
    covariance_type = 'full'  # full, tied, diag, or spherical
    
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=42,
        n_init=10
    )
    
    df['Cluster'] = gmm.fit_predict(X_scaled)
    
    # Get probability of each point belonging to each cluster
    probabilities = gmm.predict_proba(X_scaled)
    
    print(f"\n🎯 GMM Parameters:")
    print(f"Number of components (clusters): {n_components}")
    print(f"Covariance type: {covariance_type}")
    print(f"Algorithm: Expectation-Maximization (EM)")
    
    print(f"\n💡 Algorithm Concept:")
    print(f"  • Models data as a mixture of {n_components} Gaussian distributions")
    print(f"  • Each point has a probability of belonging to each cluster")
    print(f"  • Soft clustering: points can partially belong to multiple clusters")
    print(f"  • EM algorithm iteratively refines means and covariances")
    
    # Show convergence info
    print(f"\n📊 Model Fitting:")
    print(f"Converged: {'Yes' if gmm.converged_ else 'No'}")
    print(f"Number of iterations: {gmm.n_iter_}")
    print(f"Log-likelihood: {gmm.lower_bound_:.2f}")
    
    # Information criteria for model selection
    aic = gmm.aic(X_scaled)
    bic = gmm.bic(X_scaled)
    print(f"\n📈 Model Selection Criteria:")
    print(f"AIC (Akaike Information Criterion): {aic:.2f}")
    print(f"BIC (Bayesian Information Criterion): {bic:.2f}")
    print(f"(Lower values indicate better model fit)")
    
    # Show some probability examples
    print(f"\n🎲 Sample Cluster Probabilities:")
    print("(Each student's probability of belonging to each cluster)")
    for i in [0, 10, 15]:  # Show a few examples
        probs = probabilities[i]
        print(f"  Student {df.iloc[i]['Student_ID']}: ", end="")
        print(f"C0={probs[0]:.2f}, C1={probs[1]:.2f}, C2={probs[2]:.2f}")
    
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
        
        # Average membership probability for this cluster
        cluster_mask = df['Cluster'] == cluster_id
        avg_prob = probabilities[cluster_mask, cluster_id].mean()
        
        print(f"\nCluster {cluster_id} ({size} students, avg certainty: {avg_prob:.2f}):")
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
    
    print(f"\n💡 Key Advantage over K-Means:")
    print("GMM provides probability distributions and can model elliptical")
    print("clusters, while K-Means assumes spherical clusters with hard assignments.")
    
    # Visualization
    print("\n📊 Generating visualization...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Gaussian Mixture Model: Student Engagement Profiles', 
                 fontsize=14, fontweight='bold')
    
    # Plot 1: Attendance vs Assignment with Gaussian ellipses
    scatter1 = axes[0, 0].scatter(df['Attendance_Rate'], df['Assignment_Submission'],
                                   c=df['Cluster'], cmap='viridis', s=100, 
                                   alpha=0.7, edgecolors='black', linewidth=1)
    
    # Draw Gaussian ellipses (for 2D projection)
    # We'll use the original features for visualization
    X_2d = df[['Attendance_Rate', 'Assignment_Submission']].values
    X_2d_scaled = StandardScaler().fit_transform(X_2d)
    gmm_2d = GaussianMixture(n_components=n_components, random_state=42).fit(X_2d_scaled)
    
    # Transform means back to original scale
    scaler_2d = StandardScaler().fit(X_2d)
    for i, (mean, cov) in enumerate(zip(gmm_2d.means_, gmm_2d.covariances_)):
        mean_orig = scaler_2d.inverse_transform(mean.reshape(1, -1))[0]
        # Approximate covariance scaling (simplified)
        cov_scaled = cov * (scaler_2d.scale_[0] * scaler_2d.scale_[1])
        draw_ellipse(mean_orig, cov_scaled, axes[0, 0], 
                    alpha=0.2, facecolor=['#440154', '#31688e', '#35b779'][i])
    
    axes[0, 0].set_xlabel('Attendance Rate (%)')
    axes[0, 0].set_ylabel('Assignment Submission (%)')
    axes[0, 0].set_title('Attendance vs Assignment (with Gaussian ellipses)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Platform vs Assessment
    axes[0, 1].scatter(df['Platform_Activity'], df['Assessment_Average'],
                      c=df['Cluster'], cmap='viridis', s=100,
                      alpha=0.7, edgecolors='black', linewidth=1)
    axes[0, 1].set_xlabel('Platform Activity (sessions/week)')
    axes[0, 1].set_ylabel('Assessment Average (%)')
    axes[0, 1].set_title('Platform Activity vs Assessment Average')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Attendance vs Assessment with probability-based transparency
    # Use max probability as alpha
    max_probs = probabilities.max(axis=1)
    scatter3 = axes[1, 0].scatter(df['Attendance_Rate'], df['Assessment_Average'],
                                   c=df['Cluster'], cmap='viridis', 
                                   s=100, alpha=max_probs,
                                   edgecolors='black', linewidth=1)
    axes[1, 0].set_xlabel('Attendance Rate (%)')
    axes[1, 0].set_ylabel('Assessment Average (%)')
    axes[1, 0].set_title('Attendance vs Assessment (transparency = certainty)')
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
    plt.savefig('sample_output/07_gaussian_mixture.png', dpi=300, bbox_inches='tight')
    print("✓ Plot saved to sample_output/07_gaussian_mixture.png")
    
    print("\n" + "=" * 70)
    print("✅ GAUSSIAN MIXTURE MODEL CLUSTERING COMPLETE")
    print("=" * 70)
    
    plt.show()

if __name__ == "__main__":
    main()
