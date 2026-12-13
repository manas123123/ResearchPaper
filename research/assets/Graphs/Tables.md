# Tables

---

## Architecture Parameters

### Swin Configurations

| Parameter                        | Value                        |
|----------------------------------|------------------------------|
| Input Image Size                 | 224 × 224                    |
| Patch Size                       | 4                            |
| Window Size                      | 7                            |
| Feature Dimension (Backbone Output) | 768                       |
| Projection Dimension             | 512                          |

### LWM Configurations

| Parameter          | Value |
|--------------------|-------|
| `d_model`          | 128   |
| `n_layers`         | 12    |
| `n_heads`          | 8     |
| `element_length`   | 32    |
| Output Dimension   | 256   |

### GRU Configurations

| Parameter           | Value                     |
|---------------------|---------------------------|
| Input Dimension     | 768 (Swin + LWM)          |
| Hidden Dimension    | 192                       |
| Number of Layers    | 2                         |
| Bidirectional       | No                        |
| Activation Function | GELU                      |
| Output Layer        | Fully Connected           |
| Output Classes      | 2 (Blocked / Not Blocked) |

---

## Codebook Generation Parameters

| Parameter                   | Value                                      |
|-----------------------------|--------------------------------------------|
| Array Type                  | Uniform Planar Array (UPA)                 |
| Number of Antennas (X-axis) | 16                                         |
| Number of Antennas (Y-axis) | 1                                          |
| Number of Antennas (Z-axis) | 8                                          |
| Total Antenna Elements      | 128 (16 × 1 × 8)                           |
| Beam codebook Size          | 128                                        |
| Codebook Construction       | Kronecker Product of X and Z ULA Codebooks |
| Beamforming Architecture    | DFT-based Steering Vector Codebook         |

---

## Dataset Generation Parameters

| Parameter                          | Value               |
|------------------------------------|---------------------|
| Operating Frequency                | 28 GHz              |
| Antenna Spacing                    | 0.5 λ               |
| System Bandwidth                   | 0.2 GHz (200 MHz)   |
| OFDM Subcarriers                   | 512                 |
| OFDM Sampling Factor               | 1                   |
| Active Base Stations               | 2                   |
| Maximum Users per Scene            | 60                  |
| Number of Users used               | Closest 10          |
| Number of Scenes                   | 1000                |
| Maximum Paths                      | 1                   |
| Input Sequence length              | 8                   |
| Output Sequence length             | 3                   |
| Training, Validation & Test Split: | 80:10:10 (Temporal) | 
| Total Samples                      | 8000                |
| Class Balancing                    | Yes                 |

### Dataset Splits Before

| Split | LoS | NLoS |
| :--- | :--- | :--- |
| Train | 0.6874 | 0.3126 |
| Validation | 0.6604 | 0.3396 |
| Test | 0.6544 | 0.3456 |

---

### Dataset Splits After

| Split | LoS | NLoS |
| :--- | :--- | :--- |
| Train | 0.5312 | 0.4688 |
| Validation | 0.6604 | 0.3396 |
| Test | 0.6544 | 0.3456 |

---

## Implementation Parameters

### Swin

| Parameter         | Value          |
|-------------------|----------------|
| Pre-trained Model | Yes (ImageNet) |
| Learning Rate     | 1e-5           |
| Weight Decay      | 5e-4           |
| Freeze Epochs     | 10             |
| Batch Size        | 25             |
| Dropout           | 0.3            |
| Number of Epochs  | 1000           |

### LWM

| Parameter         | Value |
|-------------------|-------|
| Pre-trained Model | Yes   |
| Learning Rate     | 1e-5  |
| Weight Decay      | 5e-4  |
| Freeze Epochs     | 10    |
| Batch Size        | 512   |
| Dropout           | 0.3   |
| Number of Epochs  | 1000  |
### GRU

| Parameter              | Value                                       |
|------------------------|---------------------------------------------|
| Batch Size             | 256                                         |
| Learning Rate          | 5e-5                                        |
| Weight Decay           | 5e-3                                        |
| Dropout                | 0.25                                        |
| Optimizer              | AdamW                                       |
| LR Scheduler           | ReduceLROnPlateau (factor=0.5, patience=10) |
| Loss Function          | Focal Loss                                  |
| Backbone Freeze Epochs | 10                                          |
| Gradient Clip          | 1.0                                         |
| GPU                    | NVIDIA A100-SXM4-40GB                       |
| Number of Epochs       | 1000                                        |
