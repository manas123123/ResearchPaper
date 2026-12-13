\subsection{Swin Transformer for Visual Feature Extraction}
\label{subsec:swin}

The visual encoding component employs a Swin Transformer \cite{liu2021Swin} as the backbone feature extractor. Unlike conventional Vision Transformers (ViTs) that process images using global self-attention across all patches, the Swin Transformer introduces a hierarchical architecture with shifted window-based attention, enabling efficient local feature modeling while maintaining representational capacity.

\begin{figure}[htbp]
    \centering
    % [Figure placeholder: fig_2_swin_architecture — to be inserted]
    \caption{Swin Transformer architecture for visual feature extraction, showing the four-stage hierarchical structure with shifted window attention.}
    \label{fig:swin_architecture}
\end{figure}

The choice of Swin Transformer is motivated by: (1) hierarchical representation producing features at multiple scales, (2) linear complexity through window-based attention, (3) local-global modeling via shifted windowing, and (4) transfer learning from ImageNet pre-training.

Figure~\ref{fig:swin_architecture} illustrates the detailed architecture. The network processes input RGB images through four stages with increasing feature dimensions and decreasing spatial resolutions: Stage 1 (96-dim, 56×56), Stage 2 (192-dim, 28×28), Stage 3 (384-dim, 14×14), and Stage 4 (768-dim, 7×7). Each stage consists of multiple Swin Transformer blocks applying window-based self-attention with shifted window configurations.

The key innovation is the shifted window (Swin) attention mechanism, which alternates between regular and shifted window configurations:

\begin{align}
\textbf{z}_l &= \text{W-MSA}(\text{LN}(\textbf{x}_{l-1})) + \textbf{x}_{l-1} \quad \text{(regular window)} \\
\textbf{z}_l &= \text{SW-MSA}(\text{LN}(\textbf{x}_{l-1})) + \textbf{x}_{l-1} \quad \text{(shifted window)}
\end{align}

where $\text{W-MSA}$ denotes window-based multi-head self-attention, $\text{SW-MSA}$ denotes shifted window attention, and $\text{LN}$ is layer normalization.

The Swin Transformer is initialized with ImageNet-1K pre-trained weights. During training, the backbone is initially frozen for the first 10 epochs, after which all layers are fine-tuned with a learning rate of $1 \times 10^{-5}$. The output is a 512-dimensional feature vector encoding spatial and semantic information from the camera image.
