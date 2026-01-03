"""
Data Generator for Student Placement Dataset
============================================
This module generates a realistic synthetic dataset for student placement prediction.
The data includes realistic correlations and distributions based on real-world scenarios.

Author: [Your Name]
Date: January 2026
"""

import numpy as np
import pandas as pd
from typing import Tuple
import warnings
warnings.filterwarnings('ignore')


class PlacementDataGenerator:
    """
    Generate synthetic student placement data with realistic correlations.
    
    The generator creates data that mimics real-world placement scenarios:
    - Higher CGPA correlates with better placement chances
    - Internships and projects significantly impact placement
    - Backlogs negatively affect placement
    - Skills and certifications improve employability
    """
    
    def __init__(self, n_samples: int = 1000, random_state: int = 42):
        """
        Initialize the data generator.
        
        Parameters:
        -----------
        n_samples : int
            Number of student records to generate
        random_state : int
            Random seed for reproducibility
        """
        self.n_samples = n_samples
        self.random_state = random_state
        np.random.seed(random_state)
        
    def generate_cgpa(self) -> np.ndarray:
        """
        Generate CGPA values (0-10 scale).
        Distribution: Normal with mean=7.2, std=1.2
        """
        cgpa = np.random.normal(7.2, 1.2, self.n_samples)
        cgpa = np.clip(cgpa, 5.0, 10.0)  # Realistic range
        return np.round(cgpa, 2)
    
    def generate_internships(self, cgpa: np.ndarray) -> np.ndarray:
        """
        Generate internship count (0-5).
        Higher CGPA students tend to have more internships.
        """
        # Base internships with CGPA correlation
        base_prob = (cgpa - 5) / 5  # Normalize CGPA to 0-1
        internships = np.random.binomial(5, base_prob * 0.6, self.n_samples)
        return internships
    
    def generate_projects(self, cgpa: np.ndarray, internships: np.ndarray) -> np.ndarray:
        """
        Generate project count (0-10).
        Correlated with CGPA and internships.
        """
        base_projects = ((cgpa - 5) / 5) * 8 + internships * 0.5
        noise = np.random.normal(0, 1.5, self.n_samples)
        projects = base_projects + noise
        projects = np.clip(projects, 0, 10).astype(int)
        return projects
    
    def generate_skills(self, cgpa: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate Python and Java skill ratings (1-10).
        Better students tend to have better skills.
        """
        python_skills = np.random.normal(cgpa * 0.8, 1.5, self.n_samples)
        python_skills = np.clip(python_skills, 1, 10).astype(int)
        
        java_skills = np.random.normal(cgpa * 0.75, 1.8, self.n_samples)
        java_skills = np.clip(java_skills, 1, 10).astype(int)
        
        return python_skills, java_skills
    
    def generate_communication(self) -> np.ndarray:
        """
        Generate communication skills rating (1-10).
        Normal distribution with slight positive skew.
        """
        comm = np.random.normal(6.5, 1.8, self.n_samples)
        comm = np.clip(comm, 1, 10).astype(int)
        return comm
    
    def generate_certifications(self, cgpa: np.ndarray, internships: np.ndarray) -> np.ndarray:
        """
        Generate certification count (0-8).
        Active students have more certifications.
        """
        base_cert = ((cgpa - 5) / 5) * 5 + internships * 0.4
        noise = np.random.normal(0, 1.2, self.n_samples)
        certs = base_cert + noise
        certs = np.clip(certs, 0, 8).astype(int)
        return certs
    
    def generate_aptitude_score(self, cgpa: np.ndarray) -> np.ndarray:
        """
        Generate aptitude test scores (0-100).
        Strong correlation with CGPA.
        """
        aptitude = cgpa * 8 + np.random.normal(0, 10, self.n_samples)
        aptitude = np.clip(aptitude, 30, 100)
        return np.round(aptitude, 1)
    
    def generate_backlogs(self, cgpa: np.ndarray) -> np.ndarray:
        """
        Generate backlog count (0-5).
        Inverse correlation with CGPA.
        """
        # Lower CGPA = higher chance of backlogs
        backlog_prob = np.clip((8 - cgpa) / 5, 0, 0.6)
        backlogs = np.random.binomial(5, backlog_prob, self.n_samples)
        return backlogs
    
    def generate_attendance(self, cgpa: np.ndarray, backlogs: np.ndarray) -> np.ndarray:
        """
        Generate attendance percentage (0-100).
        Correlated with CGPA, inversely with backlogs.
        """
        attendance = cgpa * 9 - backlogs * 3 + np.random.normal(0, 5, self.n_samples)
        attendance = np.clip(attendance, 50, 100)
        return np.round(attendance, 1)
    
    def generate_coding_platforms(self, projects: np.ndarray, python_skills: np.ndarray) -> np.ndarray:
        """
        Generate coding platform activity (0-3).
        Active coders use platforms like LeetCode, HackerRank.
        """
        activity_score = (projects / 10 + python_skills / 10) / 2
        coding_platforms = np.random.binomial(3, activity_score * 0.7, self.n_samples)
        return coding_platforms
    
    def generate_placement_status(self, features: pd.DataFrame) -> np.ndarray:
        """
        Generate placement status based on all features.
        Uses a weighted scoring system to determine placement.
        
        Parameters:
        -----------
        features : pd.DataFrame
            All student features
            
        Returns:
        --------
        np.ndarray : Binary placement status (0 or 1)
        """
        # Calculate placement score (0-100)
        score = (
            features['CGPA'] * 8 +
            features['Internships'] * 10 +
            features['Projects'] * 3 +
            features['Python_Skills'] * 2 +
            features['Java_Skills'] * 2 +
            features['Communication'] * 3 +
            features['Certifications'] * 2 +
            features['Aptitude_Score'] * 0.3 +
            features['Backlogs'] * (-8) +
            features['Attendance'] * 0.2 +
            features['Coding_Platforms'] * 4
        )
        
        # Normalize score to 0-1 probability
        min_score, max_score = score.min(), score.max()
        prob = (score - min_score) / (max_score - min_score)
        
        # Add some randomness (not purely deterministic)
        prob = prob * 0.85 + np.random.uniform(0, 0.15, self.n_samples)
        prob = np.clip(prob, 0, 1)
        
        # Generate binary outcome
        placement = (prob > 0.45).astype(int)
        
        return placement
    
    def generate_dataset(self) -> pd.DataFrame:
        """
        Generate complete placement dataset.
        
        Returns:
        --------
        pd.DataFrame : Complete dataset with all features and target
        """
        print(f"Generating {self.n_samples} student records...")
        
        # Generate features with realistic correlations
        cgpa = self.generate_cgpa()
        internships = self.generate_internships(cgpa)
        projects = self.generate_projects(cgpa, internships)
        python_skills, java_skills = self.generate_skills(cgpa)
        communication = self.generate_communication()
        certifications = self.generate_certifications(cgpa, internships)
        aptitude = self.generate_aptitude_score(cgpa)
        backlogs = self.generate_backlogs(cgpa)
        attendance = self.generate_attendance(cgpa, backlogs)
        coding_platforms = self.generate_coding_platforms(projects, python_skills)
        
        # Create DataFrame
        df = pd.DataFrame({
            'Student_ID': [f'STU{str(i).zfill(4)}' for i in range(1, self.n_samples + 1)],
            'CGPA': cgpa,
            'Internships': internships,
            'Projects': projects,
            'Python_Skills': python_skills,
            'Java_Skills': java_skills,
            'Communication': communication,
            'Certifications': certifications,
            'Aptitude_Score': aptitude,
            'Backlogs': backlogs,
            'Attendance': attendance,
            'Coding_Platforms': coding_platforms
        })
        
        # Generate target variable
        df['Placement_Status'] = self.generate_placement_status(df)
        
        print("✓ Dataset generation complete!")
        print(f"  - Total samples: {len(df)}")
        print(f"  - Placed: {df['Placement_Status'].sum()} ({df['Placement_Status'].mean()*100:.1f}%)")
        print(f"  - Not Placed: {(1-df['Placement_Status']).sum()} ({(1-df['Placement_Status'].mean())*100:.1f}%)")
        
        return df


def main():
    """
    Main function to generate and save the dataset.
    """
    # Generate dataset
    generator = PlacementDataGenerator(n_samples=1000, random_state=42)
    df = generator.generate_dataset()
    
    # Save to CSV
    output_path = '../data/raw/student_placement_data.csv'
    df.to_csv(output_path, index=False)
    print(f"\n✓ Dataset saved to: {output_path}")
    
    # Display sample
    print("\nSample Data (first 5 rows):")
    print(df.head())
    
    # Display statistics
    print("\nDataset Statistics:")
    print(df.describe())


if __name__ == "__main__":
    main()
