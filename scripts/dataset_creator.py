from pathlib import Path

from sdv.metadata import Metadata
from sdv.single_table import GaussianCopulaSynthesizer
import pandas as pd

RESOURCES_DIR = Path(__file__).resolve().parent.parent / 'resources'

# Sample DataFrame
original_data = pd.read_csv(RESOURCES_DIR / 'train.csv')

# Create metadata
metadata = Metadata()
metadata.detect_from_dataframe(data=original_data)

# Initialize the synthesizer with the metadata
synthesizer = GaussianCopulaSynthesizer(metadata)
synthesizer.fit(original_data)

# Generate synthetic data
synthetic_data = synthesizer.sample(num_rows=500)

# Save the synthetic data to a CSV file
synthetic_data.to_csv(RESOURCES_DIR / 'synthetic_dataset.csv', index=False)
