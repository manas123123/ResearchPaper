% ==============================================================================
% SECTION IV: PROPOSED METHOD
% Complete Section IV with all subsections (IV-A through IV-F)
% ==============================================================================

\section{Proposed Method}

This section presents the proposed multimodal framework for proactive blockage prediction in mmWave V2X networks. The framework integrates visual and wireless data streams through a carefully designed architecture that combines a Swin Transformer for visual feature extraction, a Large Wireless Model (LWM) for wireless representation learning, and a GRU-based temporal model for capturing blockage evolution dynamics.

% ==============================================================================
% SUBSECTION IV-A: OVERALL ARCHITECTURE OVERVIEW
% ==============================================================================

\subsection{Overall Architecture Overview}
\label{subsec:architecture}

\begin{figure}[htbp]
    \centering
    % [Figure placeholder: fig_1_architecture — to be inserted]
    \caption{Overall architecture of the proposed ViT-LoS-V2X framework showing the multimodal pipeline from visual and wireless inputs through temporal modeling to blockage prediction.}
    \label{fig:architecture}
\end{figure}

The proposed framework operates on a binary classification paradigm, where the model learns from historical observations to predict whether any blockage will occur in the next 3 timesteps. The prediction target is aggregated: a label of 1 indicates that at least one of the next 3 timesteps experiences NLoS (blockage), while a label of 0 indicates that all 3 future timesteps remain in LoS (unblocked). As illustrated in Figure~\ref{fig:architecture}, the architecture consists of three main components: (1) modality-specific encoders that extract meaningful representations from visual and wireless data streams, (2) a fusion layer that integrates multimodal features, and (3) a temporal model that captures blockage evolution dynamics across time.

The input to the framework comprises synchronized multimodal observations from the past $p=8$ timesteps, including RGB camera images and beamforming vectors for each user-base station pair. These observations are processed through parallel encoding branches to produce a single binary prediction for the aggregated future state:

\begin{itemize}
    \item \textbf{Visual Branch:} A pre-trained Swin Transformer extracts hierarchical visual features from each RGB image, producing a 768-dimensional feature vector that is projected to 512 dimensions for fusion.

    \item \textbf{Wireless Branch:} A Large Wireless Model (LWM) encoder learns representations from beamforming vectors, capturing spatial wireless characteristics and outputting a 256-dimensional feature vector.

    \item \textbf{Fusion:} The visual and wireless features are concatenated, forming a 768-dimensional fused representation that encapsulates both environmental context and wireless state information.

    \item \textbf{Temporal Modeling:} A two-layer GRU processes the sequence of fused features across the input window, learning temporal dependencies and blockage evolution patterns.

    \item \textbf{Classification:} A fully connected layer with sigmoid activation produces a binary prediction representing whether any blockage will occur in the next 3 future timesteps (1 = NLoS, 0 = all LoS).
\end{itemize}

Table~\ref{tab:model_params} summarizes the key architectural parameters of the proposed framework.

% --- Model Architecture Parameters Table ---
\begin{table}[h]
    \centering
    \caption{Model architecture parameters.}
    \label{tab:model_params}
    \begin{tabular}{|l|c|}
        \hline
        \textbf{Parameter} & \textbf{Value} \\
        \hline
        \multicolumn{2}{|c|}{\textbf{Input Specifications}} \\
        \hline
        Input sequence length & 8 timesteps \\
        Output prediction horizon & 3 timesteps \\
        Image input size & 224 × 224 × 3 \\
        Beamforming vector size & 128 (complex) \\
        \hline
        \multicolumn{2}{|c|}{\textbf{Swin Transformer (Visual Encoder)}} \\
        \hline
        Patch size & 4 × 4 \\
        Window size & 7 × 7 \\
        Number of stages & 4 \\
        Feature dimensions (per stage) & 96, 192, 384, 768 \\
        Backbone output dimension & 768 \\
        Projection output dimension & 512 \\
        Pre-training & ImageNet \\
        \hline
        \multicolumn{2}{|c|}{\textbf{Large Wireless Model (Wireless Encoder)}} \\
        \hline
        Model dimension ($d_{\text{model}}$) & 128 \\
        Number of layers & 12 \\
        Number of attention heads & 8 \\
        Element length & 32 \\
        Output dimension & 256 \\
        Pre-training & Wireless dataset \\
        \hline
        \multicolumn{2}{|c|}{\textbf{Feature Fusion}} \\
        \hline
        Visual feature dimension & 512 \\
        Wireless feature dimension & 256 \\
        Fused dimension & 768 \\
        Fusion method & Concatenation \\
        \hline
        \multicolumn{2}{|c|}{\textbf{GRU Temporal Model}} \\
        \hline
        Input dimension & 768 \\
        Hidden dimension & 192 \\
        Number of layers & 2 \\
        Bidirectional & No \\
        Dropout rate & 0.25 \\
        Activation function & GELU \\
        \hline
        \multicolumn{2}{|c|}{\textbf{Classification Head}} \\
        \hline
        Input dimension (GRU output) & 192 \\
        Output dimension & 1 (single binary prediction) \\
        Activation function & Sigmoid \\
        Number of output classes & 2 (LoS / NLoS) \\
        Prediction horizon & 3 timesteps (aggregated) \\
        \hline
    \end{tabular}
\end{table}

The training objective employs Focal Loss with label smoothing to handle class imbalance and improve generalization, with parameters $\gamma=3.0$ and smoothing factor $0.1$. The model is trained end-to-end using the AdamW optimizer with learning rate scheduling and gradient clipping for stable convergence.

% ==============================================================================
% SUBSECTION IV-B: SWIN TRANSFORMER FOR VISUAL FEATURE EXTRACTION
% ==============================================================================

\subsection{Swin Transformer for Visual Feature Extraction}
\label{subsec:swin}

\begin{figure}[htbp]
    \centering
    % [Figure placeholder: fig_2_swin_architecture — to be inserted]
    \caption{Swin Transformer architecture for visual feature extraction, showing the four-stage hierarchical structure with shifted window attention.}
    \label{fig:swin_architecture}
\end{figure}

The visual encoding component employs a Swin Transformer \cite{liu2021Swin} as the backbone feature extractor. Unlike conventional Vision Transformers (ViTs) that process images using global self-attention across all patches, the Swin Transformer introduces a hierarchical architecture with shifted window-based attention, enabling efficient local feature modeling while maintaining representational capacity.

The choice of Swin Transformer is motivated by: (1) hierarchical representation producing features at multiple scales, (2) linear complexity through window-based attention, (3) local-global modeling via shifted windowing, and (4) transfer learning from ImageNet pre-training.

Figure~\ref{fig:swin_architecture} illustrates the detailed architecture. The network processes input RGB images through four stages with increasing feature dimensions and decreasing spatial resolutions: Stage 1 (96-dim, 56×56), Stage 2 (192-dim, 28×28), Stage 3 (384-dim, 14×14), and Stage 4 (768-dim, 7×7). Each stage consists of multiple Swin Transformer blocks applying window-based self-attention with shifted window configurations.

The key innovation is the shifted window (Swin) attention mechanism, which alternates between regular and shifted window configurations:

\begin{align}
\textbf{z}_l &= \text{W-MSA}(\text{LN}(\textbf{x}_{l-1})) + \textbf{x}_{l-1} \quad \text{(regular window)} \\
\textbf{z}_l &= \text{SW-MSA}(\text{LN}(\textbf{x}_{l-1})) + \textbf{x}_{l-1} \quad \text{(shifted window)}
\end{align}

where $\text{W-MSA}$ denotes window-based multi-head self-attention, $\text{SW-MSA}$ denotes shifted window attention, and $\text{LN}$ is layer normalization. The shift operation enables connections between neighboring windows while maintaining computational efficiency.

The Swin Transformer is initialized with ImageNet-1K pre-trained weights. During training, the backbone is initially frozen for the first 10 epochs, after which all layers are fine-tuned with a learning rate of $1 \times 10^{-5}$. The output is a 512-dimensional feature vector encoding spatial and semantic information from the camera image.

% ==============================================================================
% SUBSECTION IV-C: LARGE WIRELESS MODEL FOR WIRELESS REPRESENTATION LEARNING
% ==============================================================================

\subsection{Large Wireless Model for Wireless Representation Learning}
\label{subsec:lwm}

\begin{figure}[htbp]
    \centering
    % [Figure placeholder: fig_3_lwm_architecture — to be inserted]
    \caption{Large Wireless Model (LWM) architecture for encoding beamforming vectors, showing the transformer encoder structure.}
    \label{fig:lwm_architecture}
\end{figure}

The wireless encoding component employs a Large Wireless Model (LWM) to learn representations from beamforming vectors. The LWM leverages large-scale pre-training on diverse wireless data to capture complex spatial patterns and channel characteristics relevant to blockage prediction.

The incorporation of LWM is motivated by: (1) implicit spatial encoding of beamforming vectors, (2) generalization across scenarios via pre-training, (3) channel state awareness capturing subtle variations, and (4) complementarity to vision for detecting blockages outside camera field of view.

Figure~\ref{fig:lwm_architecture} illustrates the LWM architecture, which follows a standard transformer encoder: (1) input processing converts complex beamforming vectors to real-valued representations, (2) input embedding projects to $d_{\text{model}} = 128$, (3) positional encoding encodes spatial relationships among grouped users, (4) transformer encoder with 12 layers of multi-head self-attention (8 heads) captures complex interactions, and (5) output aggregation pools features from multiple users, projecting to 256 dimensions.

The core multi-head self-attention mechanism enables the model to capture dependencies among different wireless features:

\begin{align}
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) &= \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V} \\
\mathbf{Q} &= \mathbf{X}\mathbf{W}_Q, \quad \mathbf{K} = \mathbf{X}\mathbf{W}_K, \quad \mathbf{V} = \mathbf{X}\mathbf{W}_V
\end{align}

where $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$ are learnable projection matrices, and $d_k = d_{\text{model}} / h$ is the dimension per attention head ($h = 8$).

Table~\ref{tab:lwm_hyperparams} summarizes the LWM hyperparameters.

\begin{table}[h]
    \centering
    \caption{Large Wireless Model hyperparameters.}
    \label{tab:lwm_hyperparams}
    \begin{tabular}{|l|c|}
        \hline
        \textbf{Parameter} & \textbf{Value} \\
        \hline
        Model dimension ($d_{\text{model}}$) & 128 \\
        Number of encoder layers & 12 \\
        Number of attention heads & 8 \\
        Feed-forward dimension & 512 ($4 \times d_{\text{model}}$) \\
        Element length & 32 \\
        Dropout rate & 0.3 \\
        Activation function & GELU \\
        Output dimension & 256 \\
        Pre-training & Large-scale wireless dataset \\
        \hline
    \end{tabular}
\end{table}

The LWM output is a 256-dimensional feature vector capturing spatial wireless patterns and channel state information, complementing visual features by providing information not visually apparent.

% ==============================================================================
% SUBSECTION IV-D: FEATURE FUSION STRATEGY
% ==============================================================================

\subsection{Feature Fusion Strategy}
\label{subsec:fusion}

\begin{figure}[htbp]
    \centering
    % [Figure placeholder: fig_4_fusion — to be inserted]
    \caption{Feature fusion strategy showing concatenation of visual (512-dim) and wireless (256-dim) features with normalization and regularization.}
    \label{fig:fusion}
\end{figure}

The integration of visual and wireless modalities employs \textbf{late fusion via concatenation}, where modality-specific features are projected to compatible dimensions before combination. Figure~\ref{fig:fusion} illustrates the fusion pipeline:

\begin{align}
\textbf{f}_{\text{visual}} &= \text{Proj}_{\text{visual}}(\textbf{h}_{\text{Swin}}) \in \mathbb{R}^{512} \\
\textbf{f}_{\text{wireless}} &= \text{Proj}_{\text{wireless}}(\textbf{h}_{\text{LWM}}) \in \mathbb{R}^{256} \\
\textbf{f}_{\text{fused}} &= \text{LayerNorm}([\textbf{f}_{\text{visual}}; \textbf{f}_{\text{wireless}}]) \in \mathbb{R}^{768}
\end{align}

where $[.;.]$ denotes concatenation, and $\text{LayerNorm}$ stabilizes training.

The concatenation-based strategy preserves modality-specific information, allows flexible dimension allocation, enables learnable cross-modality interaction via downstream GRU, and maintains computational efficiency. The asymmetric allocation (512 vs. 256) reflects the higher information density of visual features while maintaining sufficient capacity for wireless representations.

Table~\ref{tab:dim_evolution} shows the feature dimension evolution:

\begin{table}[h]
    \centering
    \caption{Feature dimension evolution through the fusion pipeline.}
    \label{tab:dim_evolution}
    \begin{tabular}{|l|c|}
        \hline
        \textbf{Stage} & \textbf{Feature Dimension} \\
        \hline
        Swin backbone output & 768 \\
        Visual projection & 768 → 512 \\
        LWM output & 128 \\
        Wireless projection & 128 → 256 \\
        After concatenation & 768 (512 + 256) \\
        After LayerNorm & 768 \\
        After dropout & 768 \\
        \hline
    \end{tabular}
\end{table}

The fusion module employs layer normalization and dropout (0.25) for regularization, preventing overfitting given the dataset size (8000 samples) and high dimensionality.

% ==============================================================================
% SUBSECTION IV-E: TEMPORAL MODELING WITH GRU
% ==============================================================================

\subsection{Temporal Modeling with GRU}
\label{subsec:gru}

\begin{figure}[htbp]
    \centering
    % [Figure placeholder: fig_5_gru_architecture — to be inserted]
    \caption{GRU-based temporal modeling architecture showing the two-layer stacked GRU processing the 8-timestep input sequence.}
    \label{fig:gru_architecture}
\end{figure}

Blockage prediction is inherently temporal, where future states depend on historical observations. The framework employs a Gated Recurrent Unit (GRU) network to capture temporal dependencies in the multimodal feature sequence.

Given the input sequence of $p=8$ timesteps with fused features $\{\textbf{x}_1, \textbf{x}_2, \ldots, \textbf{x}_p\}$ where each $\textbf{x}_t \in \mathbb{R}^{768}$, the goal is to predict whether any blockage will occur in the next $f=3$ future timesteps. The prediction target $y_t \in \{0,1\}$ is aggregated:

\begin{equation}
y_t = \max(y_{t+1}, y_{t+2}, y_{t+3})
\end{equation}

where $y_{t+k} \in \{0,1\}$ represents LoS (0) or NLoS (1) state at future timestep $t+k$.

The temporal model learns the mapping:
\begin{equation}
\hat{y}_t = \mathcal{G}(\textbf{X}_t; \boldsymbol{\theta}_{\text{GRU}})
\end{equation}

where $\textbf{X}_t = \{\textbf{x}_{t-p+1}, \ldots, \textbf{x}_t\}$ is the input window.

Figure~\ref{fig:gru_architecture} illustrates the GRU architecture with 2 stacked layers, each with hidden dimension 192, processing the 8-timestep sequence.

The GRU provides an optimal balance for this task: sufficient capacity to model temporal dependencies in the 8-timestep window, efficient training with limited data, and fast inference suitable for real-time deployment.

Table~\ref{tab:gru_hyperparams} summarizes the GRU hyperparameters:

\begin{table}[h]
    \centering
    \caption{GRU temporal model hyperparameters.}
    \label{tab:gru_hyperparams}
    \begin{tabular}{|l|c|}
        \hline
        \textbf{Parameter} & \textbf{Value} \\
        \hline
        Input dimension & 768 (fused feature dimension) \\
        Hidden dimension & 192 \\
        Number of layers & 2 \\
        Bidirectional & No \\
        Dropout rate & 0.25 \\
        Activation function & GELU (internal), Sigmoid (gates) \\
        Sequence length (input) & 8 timesteps \\
        Prediction horizon (output) & 3 timesteps \\
        \hline
    \end{tabular}
\end{table}

Training configuration: AdamW optimizer with learning rate $5 \times 10^{-5}$, ReduceLROnPlateau scheduler (factor=0.5, patience=10), gradient clipping (max norm 1.0), and weight decay $5 \times 10^{-3}$.

% ==============================================================================
% SUBSECTION IV-F: BINARY CLASSIFICATION HEAD
% ==============================================================================

\subsection{Binary Classification Head}
\label{subsec:classification}

\begin{figure}[htbp]
    \centering
    % [Figure placeholder: fig_6_classification_head — to be inserted]
    \caption{Binary classification head architecture showing the mapping from GRU temporal features to LoS/NLoS predictions.}
    \label{fig:classification_head}
\end{figure}

The final component maps temporal features from the GRU to LoS/NLoS predictions. Figure~\ref{fig:classification_head} illustrates the architecture: (1) input from final GRU hidden state (192-dim), (2) dropout regularization (0.25), (3) fully connected layer projecting to single logit, (4) sigmoid activation mapping to probability, and (5) threshold at 0.5 for binary decision.

The framework generates a single binary prediction:
\begin{equation}
\hat{y}_t = \text{sigmoid}(\textbf{W}_{\text{out}}\textbf{h}_t + \textbf{b}_{\text{out}})
\end{equation}

where $\textbf{h}_t$ is the final GRU hidden state, and $\hat{y}_t \in [0,1]$ is the predicted probability that any blockage occurs in the next 3 timesteps.

The framework employs Focal Loss with label smoothing to address class imbalance:

\begin{equation}
\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)
\end{equation}

where $p_t$ is the model's estimated probability for the true class, $\alpha_t$ is the class balancing factor (set to 1), and $\gamma = 3.0$ is the focusing parameter.

Label smoothing prevents overconfidence:
\begin{align}
y' &= y(1 - \epsilon) + \epsilon/2 \\
\text{Loss} &= -y' \log(p) - (1-y')\log(1-p)
\end{align}

where $\epsilon = 0.1$ is the smoothing factor.

Table~\ref{tab:classif_hyperparams} summarizes the classification head configuration:

\begin{table}[h]
    \centering
    \caption{Classification head hyperparameters.}
    \label{tab:classif_hyperparams}
    \begin{tabular}{|l|c|}
        \hline
        \textbf{Parameter} & \textbf{Value} \\
        \hline
        Input dimension & 192 (GRU hidden state) \\
        Output dimension & 1 (logit) \\
        Dropout rate & 0.25 \\
        Activation function & Sigmoid \\
        Decision threshold & 0.5 \\
        \hline
        \multicolumn{2}{|c|}{\textbf{Loss Function Parameters}} \\
        \hline
        Loss type & Focal Loss + Label Smoothing \\
        Focusing parameter ($\gamma$) & 3.0 \\
        Label smoothing ($\epsilon$) & 0.1 \\
        Class weighting ($\alpha$) & 1.0 (balanced) \\
        \hline
    \end{tabular}
\end{table}

Classification performance is evaluated using standard binary classification metrics:

\begin{align}
\text{Accuracy} &= \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}} \\
\text{Precision} &= \frac{\text{TP}}{\text{TP} + \text{FP}} \\
\text{Recall} &= \frac{\text{TP}}{\text{TP} + \text{FN}} \\
\text{F1-Score} &= 2 \cdot \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
\end{align}

The binary classification head completes the framework by mapping temporal features to LoS/NLoS predictions. The use of Focal Loss with label smoothing addresses class imbalance and overfitting, while the simple architecture prevents overparameterization. Combined with the visual encoder (Swin Transformer), wireless encoder (LWM), feature fusion, and temporal modeling (GRU), the classification head enables accurate and efficient proactive blockage prediction for mmWave V2X networks.
