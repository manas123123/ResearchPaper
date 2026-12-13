\subsection{Large Wireless Model for Wireless Representation Learning}
\label{subsec:lwm}

The wireless encoding component employs a Large Wireless Model (LWM) to learn representations from beamforming vectors. The LWM leverages large-scale pre-training on diverse wireless data to capture complex spatial patterns and channel characteristics relevant to blockage prediction.

\begin{figure}[htbp]
    \centering
    % [Figure placeholder: fig_3_lwm_architecture — to be inserted]
    \caption{Large Wireless Model (LWM) architecture for encoding beamforming vectors, showing the transformer encoder structure.}
    \label{fig:lwm_architecture}
\end{figure}

The incorporation of LWM is motivated by: (1) implicit spatial encoding of beamforming vectors, (2) generalization across scenarios via pre-training, (3) channel state awareness capturing subtle variations, and (4) complementarity to vision for detecting blockages outside camera field of view.

Figure~\ref{fig:lwm_architecture} illustrates the LWM architecture: (1) input processing converts complex beamforming vectors to real-valued representations, (2) input embedding projects to $d_{\text{model}} = 128$, (3) positional encoding encodes spatial relationships among grouped users, (4) transformer encoder with 12 layers of multi-head self-attention (8 heads) captures complex interactions, and (5) output aggregation pools features from multiple users, projecting to 256 dimensions.

The core multi-head self-attention mechanism enables the model to capture dependencies:

\begin{align}
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) &= \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V} \\
\mathbf{Q} &= \mathbf{X}\mathbf{W}_Q, \quad \mathbf{K} = \mathbf{X}\mathbf{W}_K, \quad \mathbf{V} = \mathbf{X}\mathbf{W}_V
\end{align}

where $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$ are learnable projection matrices, and $d_k = d_{\text{model}} / h$ is the dimension per attention head ($h = 8$).

The LWM operates on beamforming vectors from users grouped according to similar beam directions, providing spatial coherence and computational efficiency. The transformer's self-attention mechanism is well-suited for this grouped structure, as it can learn to attend to the most informative users within each group.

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

The LWM is initialized with pre-trained weights and fine-tuned for the blockage prediction task. The output is a 256-dimensional feature vector capturing spatial wireless patterns and channel state information, complementing visual features by providing information not visually apparent.
