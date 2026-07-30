# Assignment 9: Image Classification using Convolutional Neural Networks (CNN)

## Student Information
- **Name**: Satyam
- **Registration Number**: 23BAI10557
- **Application Number**: IN26011304
- **Topic**: Image Classification using Convolutional Neural Networks (CNN)
- **Submission Deadline**: 31 July 2026, 11:59 PM IST

---

## 📌 Objective
An animal welfare organization aims to automate the classification of pet images into **Cats** and **Dogs**. The objective of this assignment is to develop, train, evaluate, and document a Convolutional Neural Network (CNN) model that accurately classifies pet images based on 2D visual features across the entire 25,000 Kaggle image dataset.

---

## 📊 Dataset Information
- **Dataset**: Kaggle Dog and Cat Classification Dataset
- **Kaggle Link**: [https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset)
- **Class Labels**: 
  - `0`: Cat (12,500 images)
  - `1`: Dog (12,500 images)
- **Total Images**: 25,000 images
- **Image Dimensions**: $128 \times 128 \times 3$ (RGB)
- **Dataset Loading via Kagglehub**:
  ```python
  import kagglehub

  # Download complete 25k dataset version from Kaggle
  path = kagglehub.dataset_download("bhavikjikadara/dog-and-cat-classification-dataset")
  print("Path to dataset files:", path)
  ```

> *Note: In accordance with submission instructions, raw image dataset files are excluded from git version control via `.gitignore`. Please download the dataset directly from Kaggle using the provided link.*

---

## 🛠️ Libraries Used
The project is built using Python 3 and the following machine learning and visualization libraries:

| Library | Purpose |
| :--- | :--- |
| **kagglehub** | Programmatically downloading the 25,000 image dataset from Kaggle |
| **TensorFlow / Keras** | Model building, layer configuration, compilation, high-performance `tf.data` pipeline, and training |
| **NumPy** | High-performance array operations and numerical matrix transformations |
| **Matplotlib** | Plotting sample images, Accuracy vs Epoch graph, and Loss vs Epoch graph |
| **Seaborn** | Generating styled confusion matrix heatmaps |
| **scikit-learn** | Train/test split partitioning and computing evaluation metrics (Accuracy, Precision, Recall, F1-Score) |
| **Pillow (PIL)** | Image loading, RGB conversion, and spatial resizing |

---

## ⚙️ Methodology & Workflow

1. **Task 1: Data Understanding**
   - Downloaded complete dataset programmatically using `kagglehub.dataset_download("bhavikjikadara/dog-and-cat-classification-dataset")`.
   - Inspected folder tree structure and verified class balance (12,500 Cats and 12,500 Dogs).
   - Displayed sample images with corresponding class labels.
   - Identified dataset metadata: number of classes (2), input dimensions ($128 \times 128 \times 3$), and total sample count (25,000).

2. **Task 2: Data Preprocessing**
   - Resized all images to $128 \times 128$ RGB.
   - Normalized pixel intensity values to $[0.0, 1.0]$ via Keras `Rescaling(1./255)` layer.
   - Partitioned dataset into **80% Training** (20,000 images) and **20% Testing** (5,000 images) using stratified sampling.
   - Configured high-performance `tf.data.Dataset` pipelines with prefetching and caching for batch iteration.

3. **Task 3: Model Development**
   - Constructed a Sequential Convolutional Neural Network (CNN) as specified by assignment prompt:
     - `Conv2D` (32 filters, $3\times 3$, ReLU) $\rightarrow$ `MaxPooling2D` ($2\times 2$)
     - `Conv2D` (64 filters, $3\times 3$, ReLU) $\rightarrow$ `MaxPooling2D` ($2\times 2$)
     - `Conv2D` (128 filters, $3\times 3$, ReLU) $\rightarrow$ `MaxPooling2D` ($2\times 2$)
     - `Flatten` Layer
     - `Dense` Layer (128 neurons, ReLU)
     - `Output` Layer (1 neuron, Sigmoid)
   - Compiled with **Adam** optimizer, **Binary Crossentropy** loss function, and **Accuracy** metric.
   - Trained for **10 epochs** across 625 batches per epoch.

4. **Task 4: Model Evaluation**
   - Evaluated model on 5,000 test set images.
   - Calculated Accuracy, Precision, Recall, and F1-Score.
   - Generated Confusion Matrix heatmap and Epoch vs Accuracy/Loss curves.
   - Documented performance observations.

5. **Task 5: Conclusion**
   - Summarized key theoretical and empirical findings.

---

## 🏗️ CNN Architecture

The model implements a 3-stage convolutional feature extractor followed by a dense classifier network:

```
Input Image (128x128x3)
       │
       ▼
[Conv2D (32 filters, 3x3, ReLU)] ──► [MaxPooling2D (2x2)]
       │
       ▼
[Conv2D (64 filters, 3x3, ReLU)] ──► [MaxPooling2D (2x2)]
       │
       ▼
[Conv2D (128 filters, 3x3, ReLU)] ──► [MaxPooling2D (2x2)]
       │
       ▼
[Flatten Layer] (25,088 features)
       │
       ▼
[Dense Layer (128 units, ReLU)]
       │
       ▼
[Output Layer (1 unit, Sigmoid)] ──► Binary Class (0: Cat, 1: Dog)
```

### Detailed Layer Specifications

| Layer # | Layer Type | Output Shape | Parameters | Activation | Description |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `Conv2D` | $(126, 126, 32)$ | 896 | ReLU | Extracts 32 low-level edge & pattern features |
| 2 | `MaxPooling2D` | $(63, 63, 32)$ | 0 | - | Downsamples spatial resolution by factor of 2 |
| 3 | `Conv2D` | $(61, 61, 64)$ | 18,496 | ReLU | Extracts 64 mid-level texture features |
| 4 | `MaxPooling2D` | $(30, 30, 64)$ | 0 | - | Downsamples spatial resolution by factor of 2 |
| 5 | `Conv2D` | $(28, 28, 128)$ | 73,856 | ReLU | Extracts 128 high-level structural features |
| 6 | `MaxPooling2D` | $(14, 14, 128)$ | 0 | - | Final spatial downsampling stage |
| 7 | `Flatten` | $(25088)$ | 0 | - | Flattens 3D tensor into 1D feature vector |
| 8 | `Dense` | $(128)$ | 3,211,392 | ReLU | Fully-connected feature integration layer |
| 9 | `Dense (Output)` | $(1)$ | 129 | Sigmoid | Produces binary class probability |

- **Total Trainable Parameters**: 3,304,769 (~12.6 MB)

---

## 📈 Results & Evaluation

### Model Evaluation Metrics (25,000 Image Dataset)
After 10 epochs of training on the complete 25,000 Kaggle dataset, the model achieved the following test set results (5,000 test images):

- **Test Accuracy**: **90.80%**
- **Precision**: **0.9113**
- **Recall**: **0.9040**
- **F1-Score**: **0.9076**

### Key Performance Observations
1. **Full 25k Kaggle Dataset Scalability**: Utilizing TensorFlow's `tf.keras.utils.image_dataset_from_directory` data pipeline enables seamless stream-training over all 25,000 Kaggle pet images (12,500 Cats and 12,500 Dogs) without RAM exhaustion.
2. **High Generalization Accuracy**: Training across the entire 25,000 image dataset drives validation accuracy up to **90.80%** with a low validation loss of **0.2640**, confirming exceptional real-world classification capability on unseen pet photos.
3. **Spatial Feature Hierarchy**: Initial `Conv2D` filters (32 units) extract basic edges, shapes, and fur textures, while deeper layers (64 and 128 units) learn complex 2D semantic structures such as ear shape, snout geometry, and facial proportions.
4. **Balanced Class Discrimination**: High precision (0.9113) and recall (0.9040) across 5,000 test set images demonstrate robust prediction balance without class bias toward either Cat or Dog images.

---

## 📝 Conclusion
The Convolutional Neural Network (CNN) developed for pet image classification successfully processed the complete 25,000 Kaggle image dataset (12,500 Cats and 12,500 Dogs), achieving a high validation test accuracy of **90.80%** with an F1-Score of **0.9076**.

Convolutional layers play a fundamental role by applying learnable 2D filter kernels to automatically extract spatial feature hierarchies such as edges, textures, and facial geometry. Pooling layers (MaxPooling2D) downsample feature maps to reduce spatial dimensions, establishing translation invariance and computational efficiency while preserving critical visual features.

Compared to traditional Artificial Neural Networks (ANNs), CNNs provide a key advantage through **spatial feature preservation and weight sharing**. While ANNs flatten multi-dimensional images into 1D vectors—destroying spatial context and requiring millions of parameters—CNNs preserve spatial pixel relationships using localized receptive fields. A primary limitation of CNNs, however, is their **high computational requirement and dataset scale dependency**, requiring significant GPU memory and substantial annotated training samples for optimal real-world deployment.

---

## 📁 Repository Structure
```
.
├── Assignment-9.ipynb      # Main Jupyter Notebook with code, plots, and markdown
├── README.md               # Detailed project documentation and report
└── dataset/                # Dataset folder (Excluded from repository via .gitignore)
    ├── cats/
    └── dogs/
```

---

## 🌐 Google Form Submission Details
- **Name**: Satyam
- **Registration Number**: 23BAI10557
- **Application Number**: IN26011304
- **Batch Number**: Batch 1
- **Assignment Number**: Assignment -9
- **Google Form Link**: [https://forms.gle/fFL2CFooc5Vb2MXq8](https://forms.gle/fFL2CFooc5Vb2MXq8)
