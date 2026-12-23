"""
Dimensionality Reduction Assignment
Student: Beamlak Tesfahun (0357/16)
University: Wollo University
Course: Machine Learning

This assignment explores dimensionality reduction techniques using the 
UCI Student Performance dataset.
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Check and install required packages
def check_and_install_packages():
    """Install missing packages automatically"""
    required_packages = {
        'numpy': 'numpy',
        'pandas': 'pandas',
        'matplotlib': 'matplotlib',
        'sklearn': 'scikit-learn',
        'umap': 'umap-learn'
    }
    
    missing_packages = []
    for module_name, package_name in required_packages.items():
        try:
            __import__(module_name)
        except ImportError:
            missing_packages.append(package_name)
    
    if missing_packages:
        print("Installing missing packages...")
        import subprocess
        for package in missing_packages:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print("All packages installed successfully!\n")

check_and_install_packages()

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA, FastICA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.manifold import TSNE
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import umap
import urllib.request
import zipfile

# Create necessary directories
os.makedirs('data', exist_ok=True)
os.makedirs('results', exist_ok=True)

def download_dataset():
    """Download UCI Student Performance dataset if not available"""
    csv_path = 'data/student-mat.csv'
    
    if os.path.exists(csv_path):
        print("✓ Dataset already available locally\n")
        return csv_path
    
    print("Downloading UCI Student Performance dataset...")
    zip_path = 'data/student-performance.zip'
    url = 'https://archive.ics.uci.edu/static/public/320/student+performance.zip'
    
    try:
        urllib.request.urlretrieve(url, zip_path)
        print("✓ Dataset downloaded successfully")
        
        # Extract the zip file
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall('data/')
        print("✓ Dataset extracted\n")
        
        return csv_path
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        sys.exit(1)

def load_and_prepare_data():
    """Load and prepare the student performance dataset"""
    print("="*70)
    print("LOADING AND PREPARING DATASET")
    print("="*70)
    
    csv_path = download_dataset()
    
    # Load the dataset
    df = pd.read_csv(csv_path, sep=';')
    print(f"Dataset loaded: {df.shape[0]} students, {df.shape[1]} features")
    
    # Create binary target: Pass (1) if G3 >= 10, else Fail (0)
    y = (df['G3'] >= 10).astype(int)
    print(f"Target created: {sum(y)} students passed, {len(y)-sum(y)} students failed")
    
    # Remove G3 from features (to avoid data leakage)
    X = df.drop(columns=['G3'])
    
    print(f"Input features: {X.shape[1]} columns")
    print(f"Sample features: {list(X.columns[:8])}...\n")
    
    return X, y

def preprocess_features(X):
    """Handle missing values and encode categorical variables"""
    print("="*70)
    print("PREPROCESSING FEATURES")
    print("="*70)
    
    # Identify numerical and categorical columns
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    print(f"Numerical features: {len(numerical_cols)}")
    print(f"Categorical features: {len(categorical_cols)}")
    
    # Handle missing values
    for col in numerical_cols:
        if X[col].isnull().any():
            X[col].fillna(X[col].median(), inplace=True)
    
    for col in categorical_cols:
        if X[col].isnull().any():
            X[col].fillna(X[col].mode()[0], inplace=True)
    
    # Encode categorical variables
    X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    
    print(f"After encoding: {X_encoded.shape[1]} features")
    print("✓ Preprocessing complete\n")
    
    return X_encoded

def feature_selection_methods(X_train, y_train):
    """Demonstrate three feature selection methods"""
    print("="*70)
    print("FEATURE SELECTION METHODS")
    print("="*70)
    
    n_features_to_select = min(10, X_train.shape[1])
    
    # Method 1: Filter Method - SelectKBest with ANOVA F-test
    print("\n1. FILTER METHOD - SelectKBest (ANOVA F-test)")
    print("-" * 70)
    selector = SelectKBest(f_classif, k=n_features_to_select)
    selector.fit(X_train, y_train)
    selected_features = X_train.columns[selector.get_support()].tolist()
    print(f"Top {n_features_to_select} features selected:")
    for i, feature in enumerate(selected_features, 1):
        print(f"  {i}. {feature}")
    
    # Method 2: Wrapper Method - Recursive Feature Elimination (RFE)
    print(f"\n2. WRAPPER METHOD - Recursive Feature Elimination (RFE)")
    print("-" * 70)
    estimator = LogisticRegression(max_iter=1000, random_state=42)
    rfe = RFE(estimator, n_features_to_select=n_features_to_select)
    rfe.fit(X_train, y_train)
    rfe_features = X_train.columns[rfe.support_].tolist()
    print(f"Top {n_features_to_select} features selected:")
    for i, feature in enumerate(rfe_features, 1):
        print(f"  {i}. {feature}")
    
    # Method 3: Embedded Method - Random Forest Feature Importance
    print(f"\n3. EMBEDDED METHOD - Random Forest Feature Importance")
    print("-" * 70)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    feature_importances = pd.DataFrame({
        'feature': X_train.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"Top {n_features_to_select} important features:")
    for i, row in enumerate(feature_importances.head(n_features_to_select).itertuples(), 1):
        print(f"  {i}. {row.feature} (importance: {row.importance:.4f})")
    
    print("\n✓ Feature selection complete\n")

def apply_pca(X_train_scaled, y_train):
    """Apply Principal Component Analysis"""
    print("\n" + "="*70)
    print("1. PRINCIPAL COMPONENT ANALYSIS (PCA)")
    print("="*70)
    print("Concept: Finds directions of maximum variance in the data")
    print("Type: Unsupervised (doesn't use class labels)")
    
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_train_scaled)
    
    print(f"Variance explained: {pca.explained_variance_ratio_[0]:.2%} + {pca.explained_variance_ratio_[1]:.2%} = {sum(pca.explained_variance_ratio_):.2%}")
    
    # Visualize
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_train, 
                         cmap='coolwarm', alpha=0.6, edgecolors='k', s=50)
    plt.colorbar(scatter, label='Pass (1) / Fail (0)')
    plt.xlabel(f'First Principal Component ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=11)
    plt.ylabel(f'Second Principal Component ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=11)
    plt.title('PCA: Maximum Variance Projection\nBeamlak Tesfahun (0357/16)', fontsize=13, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/01_pca.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/01_pca.png")

def apply_lda(X_train_scaled, y_train):
    """Apply Linear Discriminant Analysis"""
    print("\n" + "="*70)
    print("2. LINEAR DISCRIMINANT ANALYSIS (LDA)")
    print("="*70)
    print("Concept: Finds directions that best separate different classes")
    print("Type: Supervised (uses class labels for Pass/Fail)")
    
    lda = LDA(n_components=1)
    X_lda = lda.fit_transform(X_train_scaled, y_train)
    
    print(f"Discriminant component extracted: {X_lda.shape[1]}")
    print("Note: For binary classification, LDA produces only 1 component")
    
    # Visualize
    plt.figure(figsize=(10, 8))
    # Add a dummy second dimension for visualization
    X_lda_2d = np.column_stack([X_lda, np.zeros(len(X_lda))])
    scatter = plt.scatter(X_lda_2d[:, 0], X_lda_2d[:, 1], c=y_train,
                         cmap='coolwarm', alpha=0.6, edgecolors='k', s=50)
    plt.colorbar(scatter, label='Pass (1) / Fail (0)')
    plt.xlabel('Linear Discriminant Component', fontsize=11)
    plt.ylabel('(Dummy Axis for Visualization)', fontsize=11)
    plt.title('LDA: Class Separation Projection\nBeamlak Tesfahun (0357/16)', fontsize=13, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/02_lda.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/02_lda.png")

def apply_tsne(X_train_scaled, y_train):
    """Apply t-SNE"""
    print("\n" + "="*70)
    print("3. t-DISTRIBUTED STOCHASTIC NEIGHBOR EMBEDDING (t-SNE)")
    print("="*70)
    print("Concept: Preserves local similarities - nearby points stay nearby")
    print("Type: Nonlinear (can capture complex patterns)")
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X_train_scaled)
    
    print("t-SNE embedding complete")
    
    # Visualize
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_train,
                         cmap='coolwarm', alpha=0.6, edgecolors='k', s=50)
    plt.colorbar(scatter, label='Pass (1) / Fail (0)')
    plt.xlabel('t-SNE Component 1', fontsize=11)
    plt.ylabel('t-SNE Component 2', fontsize=11)
    plt.title('t-SNE: Local Similarity Preservation\nBeamlak Tesfahun (0357/16)', fontsize=13, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/03_tsne.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/03_tsne.png")

def apply_umap(X_train_scaled, y_train):
    """Apply UMAP"""
    print("\n" + "="*70)
    print("4. UNIFORM MANIFOLD APPROXIMATION AND PROJECTION (UMAP)")
    print("="*70)
    print("Concept: Preserves both local and global structure")
    print("Type: Nonlinear (modern alternative to t-SNE)")
    
    reducer = umap.UMAP(n_components=2, random_state=42)
    X_umap = reducer.fit_transform(X_train_scaled)
    
    print("UMAP embedding complete")
    
    # Visualize
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_umap[:, 0], X_umap[:, 1], c=y_train,
                         cmap='coolwarm', alpha=0.6, edgecolors='k', s=50)
    plt.colorbar(scatter, label='Pass (1) / Fail (0)')
    plt.xlabel('UMAP Component 1', fontsize=11)
    plt.ylabel('UMAP Component 2', fontsize=11)
    plt.title('UMAP: Local & Global Structure Preservation\nBeamlak Tesfahun (0357/16)', fontsize=13, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/04_umap.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/04_umap.png")

def apply_autoencoder(X_train_scaled, y_train):
    """Apply Autoencoder using MLPRegressor"""
    print("\n" + "="*70)
    print("5. AUTOENCODER (NEURAL NETWORK)")
    print("="*70)
    print("Concept: Neural network learns compressed representation")
    print("Type: Learns to reconstruct input from compressed 'bottleneck'")
    
    # Create autoencoder architecture
    input_dim = X_train_scaled.shape[1]
    autoencoder = MLPRegressor(
        hidden_layer_sizes=(input_dim//2, 2, input_dim//2),  # Bottleneck at 2 neurons
        activation='relu',
        max_iter=500,
        random_state=42,
        early_stopping=True
    )
    
    print(f"Architecture: {input_dim} → {input_dim//2} → 2 (bottleneck) → {input_dim//2} → {input_dim}")
    print("Training autoencoder...")
    autoencoder.fit(X_train_scaled, X_train_scaled)
    
    # Extract bottleneck representation
    # Feed forward to bottleneck layer
    hidden = X_train_scaled
    for i in range(2):  # First two layers
        hidden = np.maximum(0, hidden @ autoencoder.coefs_[i] + autoencoder.intercepts_[i])
    
    X_autoencoder = hidden
    print("✓ Autoencoder trained and bottleneck extracted")
    
    # Visualize
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_autoencoder[:, 0], X_autoencoder[:, 1], c=y_train,
                         cmap='coolwarm', alpha=0.6, edgecolors='k', s=50)
    plt.colorbar(scatter, label='Pass (1) / Fail (0)')
    plt.xlabel('Autoencoder Component 1', fontsize=11)
    plt.ylabel('Autoencoder Component 2', fontsize=11)
    plt.title('Autoencoder: Neural Compressed Representation\nBeamlak Tesfahun (0357/16)', fontsize=13, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/05_autoencoder.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/05_autoencoder.png")

def apply_ica(X_train_scaled, y_train):
    """Apply Independent Component Analysis"""
    print("\n" + "="*70)
    print("6. INDEPENDENT COMPONENT ANALYSIS (ICA)")
    print("="*70)
    print("Concept: Separates data into statistically independent components")
    print("Type: Assumes data is a mixture of independent sources")
    
    ica = FastICA(n_components=2, random_state=42)
    X_ica = ica.fit_transform(X_train_scaled)
    
    print("ICA components extracted")
    
    # Visualize
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_ica[:, 0], X_ica[:, 1], c=y_train,
                         cmap='coolwarm', alpha=0.6, edgecolors='k', s=50)
    plt.colorbar(scatter, label='Pass (1) / Fail (0)')
    plt.xlabel('Independent Component 1', fontsize=11)
    plt.ylabel('Independent Component 2', fontsize=11)
    plt.title('ICA: Independent Component Separation\nBeamlak Tesfahun (0357/16)', fontsize=13, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/06_ica.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/06_ica.png")

def train_and_evaluate_model(X_train, X_test, y_train, y_test):
    """Train Random Forest classifier and evaluate"""
    print("\n" + "="*70)
    print("MODEL TRAINING AND EVALUATION")
    print("="*70)
    print("Algorithm: Random Forest Classifier")
    print("Task: Predict Pass/Fail based on student features\n")
    
    # Train model
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Predictions
    y_pred = rf_model.predict(X_test)
    
    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Fail', 'Pass'])
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)
    print("Confusion Matrix:")
    print(cm)
    
    # Save results to file
    with open('results/model_evaluation.txt', 'w') as f:
        f.write("RANDOM FOREST MODEL EVALUATION\n")
        f.write("Student: Beamlak Tesfahun (0357/16)\n")
        f.write("="*70 + "\n\n")
        f.write(f"Accuracy: {accuracy:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\n\nConfusion Matrix:\n")
        f.write(str(cm))
    
    print("\n✓ Results saved to: results/model_evaluation.txt")
    
    # Visualize confusion matrix
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title('Confusion Matrix - Random Forest\nBeamlak Tesfahun (0357/16)', fontsize=13, fontweight='bold')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Fail', 'Pass'], fontsize=11)
    plt.yticks(tick_marks, ['Fail', 'Pass'], fontsize=11)
    
    # Add text annotations
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=14)
    
    plt.ylabel('True Label', fontsize=11)
    plt.xlabel('Predicted Label', fontsize=11)
    plt.tight_layout()
    plt.savefig('results/07_confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/07_confusion_matrix.png")

def main():
    """Main execution function"""
    print("\n" + "="*70)
    print("DIMENSIONALITY REDUCTION ASSIGNMENT")
    print("Student: Beamlak Tesfahun (0357/16)")
    print("University: Wollo University")
    print("="*70 + "\n")
    
    # Step 1: Load and prepare data
    X, y = load_and_prepare_data()
    
    # Step 2: Preprocess features
    X_processed = preprocess_features(X)
    
    # Step 3: Train-test split
    print("="*70)
    print("TRAIN-TEST SPLIT")
    print("="*70)
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"Training set: {X_train.shape[0]} students")
    print(f"Testing set: {X_test.shape[0]} students")
    print("✓ Split complete\n")
    
    # Step 4: Scale features
    print("="*70)
    print("FEATURE SCALING")
    print("="*70)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("✓ Features standardized (mean=0, std=1)\n")
    
    # Step 5: Feature Selection
    feature_selection_methods(X_train, y_train)
    
    # Step 6: Feature Extraction
    print("="*70)
    print("FEATURE EXTRACTION METHODS")
    print("="*70)
    print("Applying 6 dimensionality reduction techniques...\n")
    
    apply_pca(X_train_scaled, y_train)
    apply_lda(X_train_scaled, y_train)
    apply_tsne(X_train_scaled, y_train)
    apply_umap(X_train_scaled, y_train)
    apply_autoencoder(X_train_scaled, y_train)
    apply_ica(X_train_scaled, y_train)
    
    print("\n✓ All dimensionality reduction methods complete\n")
    
    # Step 7: Train and evaluate model
    train_and_evaluate_model(X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Final summary
    print("\n" + "="*70)
    print("ASSIGNMENT COMPLETE!")
    print("="*70)
    print("\nGenerated outputs:")
    print("  📊 results/01_pca.png - PCA visualization")
    print("  📊 results/02_lda.png - LDA visualization")
    print("  📊 results/03_tsne.png - t-SNE visualization")
    print("  📊 results/04_umap.png - UMAP visualization")
    print("  📊 results/05_autoencoder.png - Autoencoder visualization")
    print("  📊 results/06_ica.png - ICA visualization")
    print("  📊 results/07_confusion_matrix.png - Model evaluation")
    print("  📄 results/model_evaluation.txt - Detailed metrics")
    print("\n✓ All files saved successfully!")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
