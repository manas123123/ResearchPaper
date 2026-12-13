\subsection{Dataset Construction Pipeline}

The dataset construction process begins with the ASUDT1 scenario from the ViWi dataset, which provides synchronized RGB images and wireless channel realizations. For each scene, camera images and corresponding channel data are extracted and aligned for processing.

Beamforming is performed using predefined DFT-based codebooks constructed according to the antenna configuration of the base stations. The codebook follows a structured DFT formulation that provides approximately orthogonal beam directions and uniform spatial coverage. This enables efficient exploration of the angular domain for each user--base station pair. The specific codebook generation parameters are summarized in Table~\ref{tab:codebook}.

% --- Table I: Codebook Generation Parameters ---
\begin{table}[h]
    \centering
    \caption{Codebook generation parameters.}
    \label{tab:codebook}
    \begin{tabular}{|c|c|}
        \hline
        \textbf{Parameter} & \textbf{Value} \\
        \hline
        Array Type & Uniform Planar Array (UPA) \\
        X-axis antennas & 16 \\
        Y-axis antennas & 1 \\
        Z-axis antennas & 8 \\
        Total antennas & 128 (16 $\times$ 1 $\times$ 8) \\
        Codebook size & 128 \\
        Codebook design & Kronecker product of ULA codebooks \\
        Beamforming method & DFT-based steering vectors \\
        \hline
    \end{tabular}
\end{table}

Given a channel vector $\mathbf{h} \in \mathbb{C}^{M \times 1}$ and a beamforming vector $\mathbf{f}_n$, the received signal is expressed as
\begin{equation}
y = \mathbf{h}^{H}\mathbf{f}_n + n_x,
\end{equation}
with corresponding received power
\begin{equation}
P = |\mathbf{h}^{H}\mathbf{f}_n|^2.
\end{equation}
The optimal beam is selected as
\begin{equation}
\mathbf{f}_{\text{opt}} = \arg\max_{\mathbf{f}_n} |\mathbf{h}^{H}\mathbf{f}_n|^2.
\end{equation}

The resulting dataset contains synchronized visual inputs, beamforming representations, and blockage labels across all users and base stations. The key dataset generation parameters are summarized in Table~\ref{tab:dataset}.

% --- Table II: Dataset Generation Parameters ---
\begin{table}[h]
    \centering
    \caption{Dataset generation parameters.}
    \label{tab:dataset}
    \begin{tabular}{|c|c|}
        \hline
        \textbf{Parameter} & \textbf{Value} \\
        \hline
        Operating frequency & 28 GHz \\
        Antenna spacing & 0.5$\lambda$ \\
        Bandwidth & 200 MHz \\
        OFDM subcarriers & 512 \\
        Base stations & 2 \\
        Users per scene & 60 \\
        Selected users & Closest 10 \\
        Scenes & 1000 \\
        Sequence length (input) & 8 \\
        Prediction horizon (aggregated) & 3 timesteps \\
        Samples & 8000 \\
        Split ratio & 80:10:10 \\
        Class balancing & Yes \\
        \hline
    \end{tabular}
\end{table}
