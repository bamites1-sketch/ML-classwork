# Clustering Algorithms Assignment

**Student:** Beamlak Tesfahun (0357/16)  
**University:** Wollo University  
**Course:** Data Mining / Machine Learning  
**Topic:** Comparative Analysis of Clustering Algorithms

---

## 📋 Project Overview

This project implements and compares **8 different clustering algorithms** applied to a student engagement dataset. Each implementation includes comprehensive documentation, visualization, and evaluation metrics.

### Dataset
- **Domain:** Student Engagement Analysis
- **Size:** 20 students
- **Features:** 4 numerical metrics
  - Attendance Rate (%)
  - Assignment Submission (%)
  - Platform Activity (sessions/week)
  - Assessment Average (%)

---

## 🎯 Implemented Algorithms

| # | Algorithm | Type | File |
|---|-----------|------|------|
| 1 | **K-Means** | Centroid-Based | `01_kmeans.py` |
| 2 | **K-Medoids (PAM)** | Centroid-Based | `02_kmedoids.py` |
| 3 | **Agglomerative** | Hierarchical (Bottom-Up) | `03_agglomerative.py` |
| 4 | **Divisive (DIANA)** | Hierarchical (Top-Down) | `04_divisive_diana.py` |
| 5 | **DBSCAN** | Density-Based | `05_dbscan.py` |
| 6 | **HDBSCAN** | Hierarchical Density-Based | `06_hdbscan.py` |
| 7 | **Gaussian Mixture Model** | Probabilistic | `07_gaussian_mixture.py` |
| 8 | **Spectral Clustering** | Graph-Based | `08_spectral.py` |

---

## 🚀 Quick Start

### Prerequisites
```bash
pip install pandas numpy matplotlib scikit-learn sklearn-extra hdbscan scipy
```

### Running Individual Algorithms
```bash
# Example: Run K-Means
python algorithms/01_kmeans.py

# Example: Run DBSCAN
python algorithms/05_dbscan.py
```

### View Generated Plots
All visualizations are automatically saved to `sample_output/` folder with naming pattern:
- `01_kmeans.png`
- `02_kmedoids.png`
- ... and so on

---

## 📁 Project Structure

```
Clustering-Algorithms-Assignment/
│
├── algorithms/                    # All 8 algorithm implementations
│   ├── 01_kmeans.py              # K-Means clustering
│   ├── 02_kmedoids.py            # K-Medoids (PAM) clustering
│   ├── 03_agglomerative.py       # Agglomerative hierarchical
│   ├── 04_divisive_diana.py      # Divisive hierarchical (DIANA)
│   ├── 05_dbscan.py              # DBSCAN density-based
│   ├── 06_hdbscan.py             # HDBSCAN hierarchical density
│   ├── 07_gaussian_mixture.py    # Gaussian Mixture Model (GMM)
│   └── 08_spectral.py            # Spectral clustering
│
├── sample_output/                 # Generated visualizations
│   ├── 01_kmeans.png
│   ├── 02_kmedoids.png
│   ├── 03_agglomerative.png
│   ├── 04_divisive_diana.png
│   ├── 05_dbscan.png
│   ├── 06_hdbscan.png
│   ├── 07_gaussian_mixture.png
│   └── 08_spectral.png
│
├── README.md                      # This file
├── ALGORITHMS_SUMMARY.md          # Detailed algorithm documentation
└── QUICK_REFERENCE.md             # Quick reference guide
```

---


### Each Algorithm Implementation Includes:

✅ **Professional Code Structure**
- Clean, well-commented Python code
- Consistent coding style across all algorithms
- Error handling and validation

✅ **Comprehensive Console Output**
- Algorithm explanation and concept
- Parameter details and tuning information
- Step-by-step process description
- Cluster summaries with engagement profiles
- Evaluation metrics (Silhouette Score)

✅ **Publication-Quality Visualizations**
- 2×2 subplot layout (4 plots per algorithm)
- Multiple feature pair scatter plots
- Cluster size distribution
- Algorithm-specific visualizations:
  - Dendrograms (Hierarchical methods)
  - Medoid markers (K-Medoids)
  - Noise points (DBSCAN, HDBSCAN)
  - Gaussian ellipses (GMM)
  - Affinity matrix heatmap (Spectral)

✅ **Proper Data Preprocessing**
- Feature standardization (StandardScaler)
- Consistent random seeds for reproducibility

✅ **Evaluation Metrics**
- Silhouette Score (all algorithms)
- Algorithm-specific metrics:
  - Inertia/WCSS (K-Means)
  - AIC/BIC (GMM)
  - DBCV score (HDBSCAN)

---

## 📊 Sample Output

### Console Output Example (K-Means):
```
======================================================================
K-MEANS CLUSTERING
Centroid-Based Clustering Algorithm
======================================================================

📊 Dataset Overview:
Total Students: 20
Features: Attendance_Rate, Assignment_Submission, Platform_Activity, Assessment_Average

🔧 Data Preprocessing:
✓ Features standardized (mean=0, std=1)

🎯 K-Means Parameters:
Number of clusters (k): 3
Algorithm: Lloyd's algorithm
Distance metric: Euclidean

📈 Cluster Summary:
----------------------------------------------------------------------

Cluster 0 (10 students):
  Attendance:    90.40%
  Assignments:   88.20%
  Platform:       8.70 sessions/week
  Assessment:    87.00%
  Profile: Highly Engaged

...

======================================================================
EVALUATION METRICS
======================================================================
Silhouette Score: 0.881
Quality: Good - Well separated clusters
```

---

##  Algorithm Comparison

### By Clustering Approach:

**Partitioning Methods:**
- K-Means: Fast, assumes spherical clusters
- K-Medoids: Robust to outliers, uses actual data points

**Hierarchical Methods:**
- Agglomerative: Bottom-up merging, creates dendrogram
- Divisive: Top-down splitting, educational implementation

**Density-Based Methods:**
- DBSCAN: Finds arbitrary shapes, identifies outliers
- HDBSCAN: Automatic parameter selection, varying densities

**Advanced Methods:**
- GMM: Probabilistic, soft clustering
- Spectral: Graph-based, non-convex clusters

### Key Metrics Across All Algorithms:

| Algorithm | Silhouette Score | Clusters Found | Handles Outliers? |
|-----------|------------------|----------------|-------------------|
| K-Means | ~0.88 | 3 (specified) | No |
| K-Medoids | ~0.88 | 3 (specified) | Somewhat |
| Agglomerative | ~0.88 | 3 (specified) | No |
| Divisive | ~0.88 | 3 (specified) | No |
| DBSCAN | ~0.88 | 2-3 (auto) | Yes |
| HDBSCAN | ~0.88 | 2-3 (auto) | Yes |
| GMM | ~0.88 | 3 (specified) | Somewhat |
| Spectral | ~0.88 | 3 (specified) | No |

*Note: Actual scores may vary based on parameters*

---

## 📚 Documentation

### Comprehensive Guides Included:

1. **ALGORITHMS_SUMMARY.md**
   - Detailed explanation of each algorithm
   - Use cases and advantages
   - Parameter descriptions
   - Comparative analysis table

2. **QUICK_REFERENCE.md**
   - When to use each algorithm
   - Algorithm selection flowchart
   - Parameter tuning tips
   - Complexity comparison

---


## 🔧 Technical Details

### Dependencies:
```python
pandas==2.x.x          # Data manipulation
numpy==1.x.x           # Numerical computing
matplotlib==3.x.x      # Visualization
scikit-learn==1.x.x    # ML algorithms
sklearn-extra==0.x.x   # K-Medoids
hdbscan==0.x.x         # HDBSCAN
scipy==1.x.x           # Scientific computing
```



## 📈 Results and Insights

### Key Findings:

1. **Consistent Groupings:** Most algorithms identify 2-3 main clusters in the student engagement data

2. **Highly Engaged Group (Cluster 0):**
   - ~90% attendance
   - ~88% assignment completion
   - ~8-9 platform sessions/week
   - High assessment scores

3. **Needs Support Group (Cluster 1):**
   - ~55% attendance
   - ~51% assignment completion
   - ~1-2 platform sessions/week
   - Lower assessment scores

4. **Algorithm Agreement:** High Silhouette scores across all methods indicate clear, natural groupings

5. **Outlier Detection:** DBSCAN and HDBSCAN can identify individual students who don't fit typical patterns

---

## 🎯 Use Cases

### Educational Applications:
- **Early Warning System:** Identify at-risk students
- **Intervention Targeting:** Group students by engagement level
- **Resource Allocation:** Assign tutoring based on cluster membership
- **Policy Evaluation:** Track cluster changes over time

### Technical Skills Demonstrated:
- Machine Learning implementation
- Data preprocessing and feature engineering
- Model evaluation and comparison
- Scientific visualization
- Technical documentation

---

## 

## 👨‍🎓 Author

**Beamlak Tesfahun**  
Student ID: 0357/16  
University: Wollo University  

---


---


For questions or discussions about this implementation:
- Review the documentation in `ALGORITHMS_SUMMARY.md`
- Check the `QUICK_REFERENCE.md` for guidance
- Examine individual algorithm files for detailed comments

---


