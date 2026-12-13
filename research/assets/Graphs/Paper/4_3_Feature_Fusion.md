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

The fusion module employs layer normalization and dropout (0.25) for regularization, preventing overfitting given the dataset size (8000 samples). The output is a 768-dimensional feature vector integrating complementary information from both modalities.
