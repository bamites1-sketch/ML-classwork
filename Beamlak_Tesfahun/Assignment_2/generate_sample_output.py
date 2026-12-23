"""
Generate Sample Output for All Clustering Algorithms
Runs all 8 algorithms and captures console output + plots

Student: Beamlak Tesfahun (0357/16)
University: Wollo University
"""

import subprocess
import sys
import os
from pathlib import Path

def run_algorithm(script_path, output_txt_path):
    """Run an algorithm and capture its console output"""
    print(f"\n{'='*70}")
    print(f"Running: {script_path.name}")
    print(f"{'='*70}")
    
    try:
        # Run the script and capture output
        result = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=60
        )
        
        # Save console output to text file
        with open(output_txt_path, 'w', encoding='utf-8') as f:
            f.write(result.stdout)
            if result.stderr:
                f.write("\n\n=== ERRORS ===\n")
                f.write(result.stderr)
        
        print(f"✓ Console output saved to: {output_txt_path.name}")
        print(f"✓ Plot saved automatically by script")
        
        if result.returncode != 0:
            print(f"⚠ Warning: Script exited with code {result.returncode}")
            if result.stderr:
                print(f"Error output: {result.stderr[:200]}")
        
        return True
        
    except subprocess.TimeoutExpired:
        print(f"✗ Timeout: Script took too long")
        return False
    except Exception as e:
        print(f"✗ Error running script: {e}")
        return False

def main():
    print("=" * 70)
    print("GENERATING SAMPLE OUTPUT FOR ALL CLUSTERING ALGORITHMS")
    print("=" * 70)
    
    # Setup paths
    project_root = Path(__file__).parent
    algorithms_dir = project_root / "algorithms"
    output_dir = project_root / "sample_output"
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(exist_ok=True)
    print(f"\n📁 Output directory: {output_dir}")
    
    # List of all algorithm scripts
    algorithms = [
        "01_kmeans.py",
        "02_kmedoids.py",
        "03_agglomerative.py",
        "04_divisive_diana.py",
        "05_dbscan.py",
        "06_hdbscan.py",
        "07_gaussian_mixture.py",
        "08_spectral.py"
    ]
    
    # Run each algorithm
    results = {}
    for algo_file in algorithms:
        script_path = algorithms_dir / algo_file
        algo_name = algo_file.replace('.py', '')
        output_txt = output_dir / f"{algo_name}.txt"
        
        if not script_path.exists():
            print(f"\n⚠ Skipping {algo_file} (file not found)")
            results[algo_file] = False
            continue
        
        success = run_algorithm(script_path, output_txt)
        results[algo_file] = success
    
    # Summary
    print("\n" + "=" * 70)
    print("GENERATION COMPLETE - SUMMARY")
    print("=" * 70)
    
    successful = sum(1 for v in results.values() if v)
    total = len(results)
    
    print(f"\n✅ Successful: {successful}/{total}")
    
    if successful < total:
        print(f"⚠ Failed: {total - successful}/{total}")
        print("\nFailed algorithms:")
        for algo, success in results.items():
            if not success:
                print(f"  - {algo}")
    
    print(f"\n📂 Output files in: {output_dir}")
    print("\nGenerated files:")
    
    # List generated files
    txt_files = sorted(output_dir.glob("*.txt"))
    png_files = sorted(output_dir.glob("*.png"))
    
    if txt_files:
        print("\nText outputs:")
        for f in txt_files:
            size_kb = f.stat().st_size / 1024
            print(f"  - {f.name} ({size_kb:.1f} KB)")
    
    if png_files:
        print("\nPlot images:")
        for f in png_files:
            size_kb = f.stat().st_size / 1024
            print(f"  - {f.name} ({size_kb:.1f} KB)")
    
    print("\n" + "=" * 70)
    print("✅ SAMPLE OUTPUT GENERATION COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    main()
