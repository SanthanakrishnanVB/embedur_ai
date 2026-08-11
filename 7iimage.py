import os
import glob
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

#  Mock Image Dataset
def generate_mock_dataset(base_dir='mock_dataset', classes=['cat', 'dog'], num_images=10):
    """Generates a dummy image folder structure with random pixel data."""
    for cls in classes:
        cls_dir = os.path.join(base_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)
        for i in range(num_images):
            #  random RGB image 
            w, h = np.random.randint(100, 300, size=2)
            random_pixels = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
            img = Image.fromarray(random_pixels)
            img.save(os.path.join(cls_dir, f"{cls}_{i:03d}.jpg"))
    print(f"--> Mock dataset generated at directory: '{base_dir}'\n")

# Generate the mock data
generate_mock_dataset()


#  Image Pipeline Class 
class ImageClassificationPipeline:
    def __init__(self, target_size=(128, 128), val_size=0.2, random_state=42):
        """
        Initializes the pipeline with target dimensions and data configurations.
        
        Parameters:
        - target_size (tuple): (Width, Height) for image resizing.
        - val_size (float): Proportion of the dataset to include in the validation split.
        - random_state (int): Seed used to ensure reproducible train/test splits.
        """
        self.target_size = target_size
        self.val_size = val_size
        self.random_state = random_state
        self.metadata_df = None

    def scan_and_build_metadata(self, data_dir, supported_extensions=('jpg', 'jpeg', 'png')):
        """
        Scans a directory structured as class folders and logs file locations.
        Expected layout: data_dir/class_name/image.jpg
        """
        records = []
        # Find all files with matching extensions across all subdirectories
        for ext in supported_extensions:
            search_path = os.path.join(data_dir, '**', f'*.{ext}')
            for file_path in glob.glob(search_path, recursive=True):
                # Class name is inferred from the immediate parent directory name
                class_name = os.path.basename(os.path.dirname(file_path))
                records.append({
                    'FilePath': os.path.abspath(file_path),
                    'Label': class_name
                })
        
        if not records:
            raise FileNotFoundError(f"No images found in '{data_dir}' with extensions {supported_extensions}")
            
        self.metadata_df = pd.DataFrame(records)
        print(f"[Info] Found {len(self.metadata_df)} images spanning {self.metadata_df['Label'].nunique()} unique classes.")
        return self

    def preprocess_and_split(self):
        """
        Performs stratified train/test partitioning and updates the internal metadata state.
        """
        if self.metadata_df is None:
            raise ValueError("Metadata not built. Run 'scan_and_build_metadata' first.")

        # Perform stratified splitting based on structural class distributions
        train_idx, val_idx = train_test_split(
            self.metadata_df.index,
            test_size=self.val_size,
            random_state=self.random_state,
            stratify=self.metadata_df['Label']
        )
        
        # Tag entries to track split assignment
        self.metadata_df['Split'] = 'Train'
        self.metadata_df.loc[val_idx, 'Split'] = 'Validation'
        return self

    def process_single_image(self, file_path):
        """
        Loads, resizes, and normalizes a single image file.
        
        Returns:
        - numpy.ndarray: Normalized image float array scaled between [0.0, 1.0]
        """
        try:
            with Image.open(file_path) as img:
                # Convert palette/grayscale images into standard RGB spectrum
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Resize image using anti-aliasing interpolation
                img_resized = img.resize(self.target_size, Image.Resampling.LANCZOS)
                
                # Convert to a float numpy array and normalize pixel thresholds [0, 255] -> [0.0, 1.0]
                img_array = np.array(img_resized, dtype=np.float32) / 255.0
                return img_array
        except Exception as e:
            print(f"[Warning] Failed to process image '{file_path}': {e}")
            return None

    def export_pipeline_artifacts(self, csv_output_path='dataset_metadata.csv'):
        """Saves the tracking metadata matrix to a physical CSV file."""
        if self.metadata_df is None:
            raise ValueError("No metadata to export.")
        
        self.metadata_df.to_csv(csv_output_path, index=False)
        print(f"[Success] Metadata log saved successfully to: '{csv_output_path}'")
        return self.metadata_df


#  Run Pipeline Execution 
if __name__ == '__main__':
    # Initialize pipeline configuration: 128x128 bounding boxes, 20% validation split
    pipeline = ImageClassificationPipeline(target_size=(128, 128), val_size=0.2)
    
    # Run structural extraction flow
    metadata = (pipeline
                .scan_and_build_metadata(data_dir='mock_dataset')
                .preprocess_and_split()
                .export_pipeline_artifacts(csv_output_path='final_pipeline_manifest.csv'))
    
    print("\n--- METADATA MANIFEST PREVIEW ---")
    print(metadata.head(5).to_string())

    # Example: How to lazily pull processed arrays during active model training loops
    print("\n--- ON-THE-FLY EXTRACTION EXAMPLE ---")
    sample_path = metadata['FilePath'].iloc[0]
    processed_tensor = pipeline.process_single_image(sample_path)
    print(f"Successfully processed image array dimensions: {processed_tensor.shape}")
    print(f"Pixel values range from: min={processed_tensor.min()} to max={processed_tensor.max()}")