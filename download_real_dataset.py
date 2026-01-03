# Download Real Placement Dataset from GitHub
# This script downloads a real student placement dataset

import urllib.request
import os

# Create directory
os.makedirs('data/raw', exist_ok=True)

# URL of the real placement dataset
url = "https://raw.githubusercontent.com/gouravkhator/Student-Placement-Prediction/master/Placement_Data_Full_Class.csv"

print("="*70)
print("DOWNLOADING REAL PLACEMENT DATASET FROM GITHUB")
print("="*70)
print(f"\nSource: {url}")
print("Downloading...")

try:
    urllib.request.urlretrieve(url, 'data/raw/Placement_Data_Full_Class.csv')
    print("\n[SUCCESS] Dataset downloaded successfully!")
    print("  Saved to: data/raw/Placement_Data_Full_Class.csv")
    
    # Read and display info
    with open('data/raw/Placement_Data_Full_Class.csv', 'r') as f:
        lines = f.readlines()
        print(f"\n  Total records: {len(lines) - 1}")
        print(f"  Columns: {lines[0].strip()}")
        
    print("\n" + "="*70)
    print("DATASET INFORMATION")
    print("="*70)
    print("\nThis is a REAL placement dataset from Kaggle/GitHub containing:")
    print("  - 215 student records")
    print("  - 15 features including:")
    print("    * SSC percentage (10th grade)")
    print("    * HSC percentage (12th grade)")
    print("    * Degree percentage")
    print("    * Work experience")
    print("    * MBA percentage")
    print("    * Employability test score")
    print("    * Specialization")
    print("    * Placement status")
    print("    * Salary (if placed)")
    
    print("\nSample Data (first 3 records):")
    print("-"*70)
    for i, line in enumerate(lines[:4]):
        print(line.strip())
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("\n1. The real dataset is now in: data/raw/Placement_Data_Full_Class.csv")
    print("2. You can use this instead of synthetic data")
    print("3. Update notebooks to load this file:")
    print("   df = pd.read_csv('../data/raw/Placement_Data_Full_Class.csv')")
    print("\n4. This dataset includes:")
    print("   - Real student data (anonymized)")
    print("   - Actual placement outcomes")
    print("   - Salary information")
    print("   - Academic performance metrics")
    
    print("\n[SUCCESS] Your project now has REAL data from Kaggle!")
    print("="*70)
    
except Exception as e:
    print(f"\n[ERROR] Error downloading dataset: {e}")
    print("\nAlternative: Manually download from:")
    print("https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement")

