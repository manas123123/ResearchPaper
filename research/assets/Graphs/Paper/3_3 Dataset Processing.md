\subsection{Dataset Processing}

Following construction, the dataset is further processed to generate learning samples for blockage prediction. This stage includes spatial grouping and temporal sequence modeling.

% --- Sub-step 1: Spatial grouping of users ---
\subsubsection{User Group Formation}

Users experiencing similar spatial directions relative to a base station are grouped based on beam angular characteristics. For each target user, users with nearby beam directions are clustered into a local spatial neighborhood. This allows the model to capture correlated blockage behavior among users sharing similar propagation environments.

Beam-angle information is used only for grouping, while beamforming vectors are retained as inputs to the Large Wireless Model (LWM).

% --- Sub-step 2: Sliding-window temporal sequences ---
\subsubsection{Temporal Sequence Construction}

To capture temporal dynamics, a sliding-window approach is used. For a given target user at time step $t$, the input sequence $\mathbf{X}_t$ consists of the previous $p$ time steps:

\begin{equation}
\mathbf{X}_t = \{x_{t-p+1}, x_{t-p+2}, \ldots, x_t\}
\end{equation}

where $p=8$ represents the input window length, and each $x_i$ contains the synchronized image and beamforming data at time $i$.

The prediction target $Y_t$ is a single binary label aggregated over the future $f=3$ time steps:

\begin{equation}
Y_t = \max(y_{t+1}, y_{t+2}, y_{t+3})
\end{equation}

where each $y_j \in \{0,1\}$ represents the blockage state (0=LoS, 1=NLoS) at future timestep $t+j$. The aggregation uses the maximum operation, so:
\begin{itemize}
    \item $Y_t = 1$ if ANY of the 3 future timesteps experiences NLoS (blockage)
    \item $Y_t = 0$ only if ALL 3 future timesteps remain in LoS (unblocked)
\end{itemize}

The model learns a mapping function $\mathcal{F}$:

\begin{equation}
\hat{Y}_t = \mathcal{F}(\mathbf{X}_t; \theta)
\end{equation}

where $\theta$ represents the trainable parameters of the neural network, and $\hat{Y}_t \in [0,1]$ is the predicted probability that ANY blockage occurs in the next 3 timesteps. This formulation enables the model to learn motion patterns, environmental changes, and blockage evolution over time, while simplifying the training objective to a single binary prediction.
