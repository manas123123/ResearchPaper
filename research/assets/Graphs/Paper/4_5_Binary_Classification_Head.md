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

where $\textbf{h}_t$ is the final GRU hidden state, and $\hat{y}_t \in [0,1]$ is the predicted probability that any blockage occurs in the next 3 timesteps. The ground truth label is:
\begin{equation}
y_t = \max(y_{t+1}, y_{t+2}, y_{t+3})
\end{equation}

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
