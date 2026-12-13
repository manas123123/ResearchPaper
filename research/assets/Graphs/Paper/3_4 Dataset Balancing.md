\subsection{Dataset Balancing}

The dataset is split into training, validation, and testing sets using an 80:10:10 ratio. Before balancing, a noticeable class imbalance exists in the training set, with LoS samples comprising 68.74\% and NLoS samples only 31.26\%, as shown in Table~\ref{tab:before}.

% --- Table III: Class distribution BEFORE balancing ---
\begin{table}[h]
    \centering
    \caption{Class distribution before balancing.}
    \label{tab:before}
    \begin{tabular}{|c|c|c|}
        \hline
        \textbf{Split} & \textbf{LoS} & \textbf{NLoS} \\
        \hline
        Training   & 68.74\% & 31.26\% \\
        Validation & 66.04\% & 33.96\% \\
        Testing    & 65.44\% & 34.56\% \\
        \hline
    \end{tabular}
\end{table}

To address this imbalance, we employed \textbf{stratified random sampling}. Training data was categorized into four strata based on blockage severity (0--3 blocked time steps), then sampled at controlled proportions (50\%, 3\%, 3\%, and 44\%). As shown in Table~\ref{tab:after}, this yielded a near-balanced training set (51.12\% LoS, 48.89\% NLoS). Validation and testing sets remain unchanged for unbiased evaluation.

% --- Table IV: Class distribution AFTER balancing ---
\begin{table}[h]
    \centering
    \caption{Class distribution after balancing.}
    \label{tab:after}
    \begin{tabular}{|c|c|c|}
        \hline
        \textbf{Split} & \textbf{LoS} & \textbf{NLoS} \\
        \hline
        Training   & 51.12\% & 48.88\% \\
        Validation & 66.05\% & 33.95\% \\
        Testing    & 65.44\% & 34.56\% \\
        \hline
    \end{tabular}
\end{table}

This approach improves minority class learning while preserving diverse blockage patterns during training.
