\section{Proposed Method}

This section presents the proposed multimodal framework for proactive blockage prediction in mmWave V2X networks. The framework integrates visual and wireless data streams through a carefully designed architecture that combines a Swin Transformer for visual feature extraction, a Large Wireless Model (LWM) for wireless representation learning, and a GRU-based temporal model for capturing blockage evolution dynamics.

\subsection{Overall Architecture Overview}

\begin{figure}[htbp]
    \centering
    % [Figure placeholder: fig_1_architecture — to be inserted]
    \caption{Overall architecture of the proposed ViT-LoS-V2X framework showing the multimodal pipeline from visual and wireless inputs through temporal modeling to blockage prediction.}
    \label{fig:architecture}
\end{figure}

The proposed framework operates on a binary classification paradigm, where the model learns from historical observations to predict whether any blockage will occur in the next 3 timesteps. As illustrated in Figure~\ref{fig:architecture}, the architecture consists of three main components: (1) modality-specific encoders that extract meaningful representations from visual and wireless data streams, (2) a fusion layer that integrates multimodal features, and (3) a temporal model that captures blockage evolution dynamics across time.

The input to the framework comprises synchronized multimodal observations from the past $p=8$ timesteps, including RGB camera images and beamforming vectors for each user-base station pair. These observations are processed through parallel encoding branches:

\begin{itemize}
    \item \textbf{Visual Branch:} A pre-trained Swin Transformer extracts hierarchical visual features from each RGB image, producing a 768-dimensional feature vector that is projected to 512 dimensions for fusion.

    \item \textbf{Wireless Branch:} A Large Wireless Model (LWM) encoder learns representations from beamforming vectors, capturing spatial wireless characteristics and outputting a 256-dimensional feature vector.

    \item \textbf{Fusion:} The visual and wireless features are concatenated, forming a 768-dimensional fused representation that encapsulates both environmental context and wireless state information.

    \item \textbf{Temporal Modeling:} A two-layer GRU processes the sequence of fused features across the input window, learning temporal dependencies and blockage evolution patterns.

    \item \textbf{Classification:} A fully connected layer with sigmoid activation produces a binary prediction for the aggregated 3-timestep horizon.
\end{itemize}

This design enables the model to leverage complementary information from both modalities: the visual branch captures explicit environmental context (vehicles, infrastructure, obstacles), while the wireless branch encodes implicit spatial relationships through beamforming patterns. The temporal component further allows the framework to anticipate blockage evolution by learning from historical state transitions.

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
        Output prediction horizon & 3 timesteps (aggregated) \\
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
        \hline
    \end{tabular}
\end{table}

The training objective employs Focal Loss with label smoothing to handle class imbalance and improve generalization, with parameters $\gamma=3.0$ and smoothing factor $0.1$. The model is trained end-to-end using the AdamW optimizer with learning rate scheduling and gradient clipping for stable convergence.
