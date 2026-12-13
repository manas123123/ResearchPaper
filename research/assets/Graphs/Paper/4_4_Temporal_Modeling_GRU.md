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
        Prediction horizon (output) & 3 timesteps (aggregated) \\
        \hline
    \end{tabular}
\end{table}

Training configuration: AdamW optimizer with learning rate $5 \times 10^{-5}$, ReduceLROnPlateau scheduler (factor=0.5, patience=10), gradient clipping (max norm 1.0), and weight decay $5 \times 10^{-3}$.
